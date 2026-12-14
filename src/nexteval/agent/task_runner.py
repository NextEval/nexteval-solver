"""In-process task-agent runners for the ``nexteval.task-agent/2`` contract.

:class:`NativeToolRunner` drives a whole episode over a provider's native
tool-calling interface: one conversation, any interleaving of reads,
memory operations, and sampling actions, until the model finalizes, stops
calling tools, or a budget terminates the episode. It holds no capability
beyond what the gateway serves — it is written as if it stood on the far
side of a wire, consuming only the serializable task description and
serializable tool results.

Model access is deliberately constructor-free: the episode binds the
kernel-METERED handle via :meth:`NativeToolRunner.bind_model`, so a runner
can never smuggle in an unmetered client.

Conversation retention is a harness policy, not a solver rule: the
``compaction`` mapping is part of the runner's ``describe()`` and thereby
of every configuration fingerprint. Strategies:

- ``{"strategy": "none"}`` — keep everything (the context is the bound);
- ``{"strategy": "window", "max_messages": N}`` — keep the system prompt
  and the initial task message, then drop the oldest conversation *units*
  (an assistant turn together with its tool results, so tool_call/result
  pairs never split) until at most N messages remain.
"""
from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Mapping

from .contracts import (
    ModelBudgetExhausted,
    ModelCapabilityError,
    ModelRequest,
    TextModel,
    ToolSpec,
)
from .session_memory import digest_turns
from .recovery import is_transient_provider_error as _is_transient_provider_error
from .task_session import (
    IDLE_CORRECTION_TEXT,
    IDLE_REPLY_POLICY,
    IDLE_STOP,
    TASK_SESSION_CONTRACT,
    ExecutedCalls,
    IdleCorrectionPolicy,
)

RUNNER_CONTRACT = "nexteval.task-agent/2"

#: task-shared/1: neutral. It lists what exists and what it costs, documents
#: the autopilot (the agent's fallback) as one reference strategy, and
#: prescribes no plan.
_SYSTEM_PROMPT_SHARED_V1 = (
    "You are the strategist of a derivative-free optimization run. The goal "
    "is the lowest objective value reachable within a hard budget of "
    "objective evaluations. You never see the objective, its name, formula, "
    "or optimum, and you cannot call it. It is an arbitrary black box "
    "(possibly transformed, rotated, scaled or noisy): memory of named test "
    "functions does not apply; decide only from what the tools report.\n\n"
    "TOOLS. The campaigns (run_trust_region, run_line_search, run_poll_sweep, "
    "run_coordinate_search, newton_jump, run_geometry_rebuild, "
    "run_global_surrogate) each spend up to the evaluations you allow and "
    "follow their method's own rules for every point; their manuals give "
    "every parameter. execute_action takes a single catalog step. "
    "run_analysis runs your own Python on every evaluation so far and "
    "evaluates the candidates it returns. get_situation and the other reads "
    "report the state; they spend no evaluations. Choose, configure and "
    "combine these as the evidence suggests; none of them is required.\n\n"
    "AUTOPILOT. The kernel's autopilot is a fixed policy over the same tools "
    "with the same parameters; the task instructions describe it. It is one "
    "reference strategy that you may imitate, modify or ignore. If your "
    "session ends while budget remains without a finalize (an error, a "
    "timeout, or a reply without a tool call), the autopilot spends the rest "
    "from the current state. Your session ends 90 seconds before the "
    "wall-clock limit stated in the task.\n\n"
    "COST. Every reply is a model call that re-sends the whole conversation; "
    "how many calls to make is your choice.\n\n"
    "RULES. At most ONE evaluation-spending call per reply (a campaign, "
    "execute_action, or finalize): wait for its result before the next, "
    "since a second one in the same reply is refused and costs a model call. "
    "A structured error costs nothing and says what to fix; never resubmit a "
    "failed call unchanged. Keep rationale fields, analysis code and printed "
    "output short. The result is the ledger minimum, so further evaluations "
    "cannot make it worse; finalize ends the run."
)

#: Selectable prompt texts, so an experiment names the exact wording it ran.
_SYSTEM_PROMPTS = {
    "task-shared/1": _SYSTEM_PROMPT_SHARED_V1,
}
#: The prompt of the paper configuration (the autopilot is the agent's fallback).
DEFAULT_PROMPT_VERSION = "task-shared/1"


def build_task_messages(
    task: Mapping[str, Any], *, prompt_version: str | None = None,
) -> tuple[Mapping[str, Any], ...]:
    """Build the shared system and task/user messages for a whole solve.

    External harnesses use the system text as their system instruction and
    the second message as the task. User guidance is data in that task,
    never a replacement for system instructions or the gateway contract.
    Empty guidance leaves the previous prompt content unchanged.
    """
    if prompt_version is None:
        prompt_version = DEFAULT_PROMPT_VERSION
    if prompt_version not in _SYSTEM_PROMPTS:
        raise ValueError(f"Unknown prompt_version {prompt_version!r}")
    keys = (
        "schema", "contract", "instructions", "instructions_version",
        "observation_policy", "dimension",
        "x0", "f0", "initial_recovery", "budgets", "action_tools", "campaign_tools",
        "campaign_max_evals", "toolset", "memory_budget",
    )
    payload = {key: task[key] for key in keys if key in task}
    guidance = task.get("user_instructions")
    if guidance is not None and not isinstance(guidance, str):
        raise ValueError("user_instructions must be a string or None")
    if guidance:
        payload["user_instructions"] = guidance
    return (
        {"role": "system", "content": _SYSTEM_PROMPTS[prompt_version]},
        {"role": "user", "content": "## Task\n" + json.dumps(payload, ensure_ascii=False)},
    )


#: Default per-reply output limit of the built-in runner. A limit of 1024 was
#: hit in a few percent of replies of some models -- often in the middle of a
#: tool call -- while the same models' replies under other harnesses reached
#: about 2.4k tokens. 4096 covers that with margin; truncation recovery still
#: doubles from here. Provider limits may be lower, and third-party harnesses
#: use their own values; nothing here equalizes them.
DEFAULT_MAX_TOKENS = 4096
#: The default recovery ceiling is this multiple of ``max_tokens``.
RECOVERY_CEILING_FACTOR = 4

#: Sent, in the same session, after a truncated reply that carried no tool call.
TRUNCATION_CORRECTION_TEXT = (
    "The previous response was truncated before a tool call was available. "
    "Continue this session by issuing a complete tool call: read what you "
    "need, a sampling-action tool, or finalize."
)


def _unusable_call_payload(call: Any, kind: str, *, reply_truncated: bool) -> dict[str, Any]:
    """The tool result for a call that was not dispatched.

    It says what happened (nothing executed, nothing spent) and how to
    recover, and it never guesses the call's intent from its fragment.
    """

    if kind == "truncated" or (reply_truncated and kind == "provider_unparsed"):
        advice = ("Reissue it as one complete call, with less text before it so "
                  "the reply is not cut off again.")
    else:
        advice = "Reissue it with a complete JSON object of arguments."
    return {
        "ok": False,
        "error": (f"{call.arguments_error}. The call was not executed and nothing "
                  f"was spent. {advice}"),
        "tool": call.name,
        "argument_problem": kind,
    }


class NativeToolRunner:
    """Whole-episode agent over provider-native tool calling.

    ``max_turns`` bounds conversational replies, independently of gateway
    calls and metered model requests. Transport retries stay in the same
    turn. ``None`` disables this limit, not the kernel's model/FE limits.

    ``max_tokens`` is the per-reply output limit (default
    :data:`DEFAULT_MAX_TOKENS`). ``truncation_recovery`` bounds retries of
    consecutive truncated replies that carried no dispatchable tool call: no
    call at all, or only calls whose arguments the adapter marked unusable
    (cut off at the output limit, forwarded unparsed by the provider, or
    unreadable). Defaults: two retries, doubling the requested token limit up
    to ``4 * max_tokens``. Set ``max_retries`` to zero to disable retries, or set
    ``max_tokens`` to an explicit recovery ceiling. An unusable call is never
    dispatched: its tool result is a structured error saying nothing was
    executed or spent. A truncated reply that mixes complete calls with a
    cut-off call executes the complete calls once, answers the cut-off one
    with that error and raises the next reply's limit, without counting
    against the retry allowance. A nontruncated reply (including unknown
    truncation status) or a truncated reply whose calls were all complete
    resets both the retry allowance and the requested token limit. Recovery
    keeps the session purpose and provider reasoning configuration unchanged;
    the provider may apply its own effective token limit.
    """

    def __init__(
        self,
        *,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = 0.0,
        compaction: Mapping[str, Any] | None = None,
        prompt_version: str | None = None,
        retry: Mapping[str, Any] | None = None,
        truncation_recovery: Mapping[str, Any] | None = None,
        max_turns: int | None = 408,
    ) -> None:
        self._max_tokens = int(max_tokens)
        self._temperature = float(temperature)
        if max_turns is not None and (
            isinstance(max_turns, bool) or not isinstance(max_turns, int) or max_turns < 1
        ):
            raise ValueError("max_turns must be a positive integer or None")
        self._max_turns = max_turns
        compaction = dict(compaction or {"strategy": "digest", "max_messages": 80})
        strategy = compaction.get("strategy")
        if strategy not in ("none", "window", "digest"):
            raise ValueError(
                f"Unknown compaction strategy {strategy!r}; "
                "known: none, window, digest"
            )
        if strategy in ("window", "digest"):
            compaction["max_messages"] = int(compaction.get("max_messages", 80))
            if compaction["max_messages"] < 8:
                raise ValueError("compaction window must keep at least 8 messages")
        self._compaction = compaction
        if prompt_version is None:
            prompt_version = DEFAULT_PROMPT_VERSION
        if prompt_version not in _SYSTEM_PROMPTS:
            raise ValueError(
                f"Unknown prompt_version {prompt_version!r}; known: {sorted(_SYSTEM_PROMPTS)}"
            )
        self._prompt_version = prompt_version
        self._system_prompt = _SYSTEM_PROMPTS[prompt_version]
        # Bounded, fingerprinted retry of TRANSIENT provider failures only.
        # Every attempt goes through the kernel-metered handle, so each
        # retry is a separately metered, separately traced provider call
        # (the client's one-complete-one-POST contract is untouched).
        retry = dict(retry or {"max_attempts": 3, "backoff_s": 2.0})
        retry["max_attempts"] = int(retry.get("max_attempts", 3))
        retry["backoff_s"] = float(retry.get("backoff_s", 2.0))
        if retry["max_attempts"] < 1:
            raise ValueError("retry max_attempts must be >= 1")
        if retry["backoff_s"] < 0:
            raise ValueError("retry backoff_s must be >= 0")
        self._retry = retry
        recovery = dict(truncation_recovery or {})
        unknown = set(recovery) - {"max_retries", "max_tokens"}
        if unknown:
            raise ValueError(f"Unknown truncation_recovery options: {sorted(unknown)}")
        recovery.setdefault("max_retries", 2)
        # Two doublings above the per-reply limit by default.
        recovery.setdefault("max_tokens", RECOVERY_CEILING_FACTOR * self._max_tokens)
        for key, minimum in (("max_retries", 0), ("max_tokens", max(1, self._max_tokens))):
            value = recovery[key]
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"truncation_recovery {key} must be an integer >= {minimum}")
        self._truncation_recovery = recovery
        self._model: TextModel | None = None

    # ------------------------------------------------------------ contract
    def bind_model(self, model: TextModel | None) -> None:
        """Called by the episode with the kernel-metered model handle."""

        self._model = model

    def _describe_model(self) -> Mapping[str, Any]:
        """The bound client's own description, or empty if it has none.

        A broken ``describe()`` must not decide the episode: an exception
        here means the capability is unknown, which is the permissive case.
        """

        describe = getattr(self._model, "describe", None)
        if not callable(describe):
            return {}
        try:
            described = dict(describe())
        except Exception:
            return {}
        # The kernel wraps the provider client in a metered handle, whose
        # own description nests the client's under "inner".
        inner = described.get("inner")
        if isinstance(inner, Mapping) and "native_tool_calls" in inner:
            return dict(inner)
        return described

    def describe(self) -> dict[str, Any]:
        return {
            "class": type(self).__name__,
            "harness_id": "nexteval-native-tools",
            # 3: unusable (cut-off, provider-unparsed) tool calls are never
            # dispatched and a reply without a usable call enters recovery.
            "harness_version": "3",
            "contract": RUNNER_CONTRACT,
            "prompt_version": self._prompt_version,
            "prompt_sha256": hashlib.sha256(self._system_prompt.encode()).hexdigest(),
            "max_tokens": self._max_tokens,
            "max_turns": self._max_turns,
            "temperature": self._temperature,
            "compaction": dict(self._compaction),
            "retry": dict(self._retry),
            "truncation_recovery": {
                **self._truncation_recovery,
                "growth_factor": 2,
                "scope": "consecutive_truncated_replies_without_dispatchable_calls",
                "purpose": "session",
                "reset_on": "nontruncated_or_complete_calls",
                "partial_replies": "execute_complete_calls_and_raise_next_limit",
            },
            # Part of the configuration fingerprint: this harness declares model-turn
            # boundaries, activating one-sampling-action-per-turn/1.
            "turn_boundaries": "declared",
            # The same bounded idle-reply policy the external task harnesses
            # apply (nexteval.agent.task_session): one correction per idle
            # streak, then a runner stop that is never an agent finalize.
            "lifecycle_contract": TASK_SESSION_CONTRACT,
            "idle_reply_policy": IDLE_REPLY_POLICY,
            "idle_corrections": 1,
        }

    # ------------------------------------------------------------ episode
    def run(self, task: Mapping[str, Any], gateway: Any) -> dict[str, Any]:
        if self._model is None:
            raise RuntimeError(
                "NativeToolRunner has no model bound; pass model=... to "
                "minimize so the episode can bind its metered handle"
            )
        # Preflight, before the first metered call: this runner can only act
        # through native tool calls, so a client that declares it does not
        # map them would spend the model budget on prose. Only an EXPLICIT
        # False refuses -- a client that predates the field says nothing, and
        # silence is not a denial.
        described = self._describe_model()
        if described.get("native_tool_calls") is False:
            raise ModelCapabilityError(
                "the bound model declares native_tool_calls=False, and "
                "NativeToolRunner can only act through native tool calls. "
                "Use a client that maps them (AnthropicCompatClient, "
                "OpenAICompatClient). "
                f"Model: {described.get('provider', 'unknown')}"
            )
        specs = tuple(
            ToolSpec(
                name=tool["name"],
                description=tool["description"],
                input_schema=tool["input_schema"],
            )
            for tool in task.get("tools", ())
        )
        pinned = list(build_task_messages(task, prompt_version=self._prompt_version))
        units: list[list[Mapping[str, Any]]] = []
        model_calls = 0
        turns = 0
        tool_calls_made = 0
        malformed_tool_calls = 0
        unusable_by_kind: dict[str, int] = {}
        truncated_replies = 0
        compactions = 0
        idle = IdleCorrectionPolicy(corrections=1)
        executed = ExecutedCalls()
        consecutive_truncations = 0
        truncation_retries = 0
        # True while the next request exists to recover content a truncated
        # reply lost: a missing call, or a call cut off mid-arguments.
        recovery_pending = False
        request_max_tokens = self._max_tokens
        largest_max_tokens = request_max_tokens
        # Canonical hashes of the tool lists the client reports having sent.
        wire_tool_hashes: set[str] = set()
        stopped = "gateway terminated"
        stop: str | None = None
        runtime_error: str | None = None

        def unusable_result(call: Any, *, reply_truncated: bool) -> Mapping[str, Any]:
            nonlocal malformed_tool_calls
            malformed_tool_calls += 1
            kind = call.arguments_error_kind or "unreadable"
            unusable_by_kind[kind] = unusable_by_kind.get(kind, 0) + 1
            return {
                "role": "tool",
                "tool_call_id": call.id,
                "content": json.dumps(
                    _unusable_call_payload(call, kind, reply_truncated=reply_truncated),
                    ensure_ascii=False,
                ),
            }

        provider_retries = 0
        while not gateway.done:
            if self._max_turns is not None and turns >= self._max_turns:
                stop = "turn-limit"
                stopped = "runner max_turns reached"
                break
            messages = tuple(pinned) + tuple(
                turn for unit in units for turn in unit
            )
            request = ModelRequest(
                messages=messages,
                max_tokens=request_max_tokens,
                temperature=self._temperature,
                purpose="session",
                tools=specs,
                tool_choice="auto",
            )
            largest_max_tokens = max(largest_max_tokens, request_max_tokens)
            try:
                if recovery_pending:
                    # Transport retries below are counted separately. This
                    # counts attempted recovery requests, including a meter
                    # refusal before any provider traffic.
                    truncation_retries += 1
                response = None
                for attempt in range(1, self._retry["max_attempts"] + 1):
                    try:
                        # Every attempt is its own metered, traced call.
                        response = self._model.complete(request)
                        break
                    except Exception as exc:
                        if (
                            attempt >= self._retry["max_attempts"]
                            or not _is_transient_provider_error(exc)
                        ):
                            raise
                        provider_retries += 1
                        model_calls += 1  # the failed attempt still counts
                        time.sleep(self._retry["backoff_s"] * attempt)
                assert response is not None
            except ModelBudgetExhausted:
                # A refused model request is not an agent-authored finalize.
                # Return the partial report so the episode can classify the
                # stop without losing malformed-tool or request accounting.
                stop = "model-budget-exhausted"
                stopped = "model budget exhausted"
                break
            model_calls += 1
            turns += 1
            sent = (response.provider_meta or {}).get("tools_sent")
            if isinstance(sent, Mapping) and sent.get("canonical_sha256"):
                wire_tool_hashes.add(str(sent["canonical_sha256"]))
            unit: list[Mapping[str, Any]] = []
            assistant: dict[str, Any] = {"role": "assistant", "content": response.text}
            if response.tool_calls:
                assistant["tool_calls"] = [c.to_dict() for c in response.tool_calls]
            if response.raw_content:
                # Opaque pass-through. Some protocols (extended thinking)
                # require the provider's own signed blocks back verbatim in
                # the assistant turn that precedes tool results. The runner
                # never reads, parses or edits them -- it carries the handle
                # so the adapter can replay it. Transport, not a decision.
                assistant["raw_content"] = response.raw_content
            if response.text.strip() or response.tool_calls:
                unit.append(assistant)
            truncated = response.truncated is True
            truncated_replies += int(truncated)
            dispatchable = [c for c in response.tool_calls if c.arguments_error is None]
            if truncated and not dispatchable:
                # Nothing in this reply can run: output ended before a
                # complete call arrived. Unusable calls are answered with a
                # structured error -- never dispatched, never guessed -- and
                # the model is asked again with more room, a bounded number
                # of times, in the same session.
                idle.reset()
                if consecutive_truncations >= self._truncation_recovery["max_retries"]:
                    stop = "model-truncation-exhausted"
                    stopped = "model truncation recovery exhausted"
                    for call in response.tool_calls:
                        unusable_result(call, reply_truncated=True)
                    break
                consecutive_truncations += 1
                recovery_pending = True
                request_max_tokens = min(
                    2 * request_max_tokens, self._truncation_recovery["max_tokens"]
                )
                if not unit and "raw_content" in assistant:
                    unit.append(assistant)
                if response.tool_calls:
                    # Every tool_use needs its tool result; the correction
                    # travels in those results, so no second user turn is sent.
                    for call in response.tool_calls:
                        unit.append(unusable_result(call, reply_truncated=True))
                else:
                    unit.append({"role": "user", "content": TRUNCATION_CORRECTION_TEXT})
                units.append(unit)
                compactions += self._compact(units)
                continue
            consecutive_truncations = 0
            partial = truncated and len(dispatchable) < len(response.tool_calls)
            recovery_pending = partial
            if partial:
                # Complete calls run once, below; the cut-off call gets its
                # structured error and the next reply more room to reissue it.
                request_max_tokens = min(
                    2 * request_max_tokens, self._truncation_recovery["max_tokens"]
                )
            else:
                request_max_tokens = self._max_tokens
            if not response.tool_calls:
                # Shared idle-reply policy: one same-conversation correction
                # per idle streak, then a runner stop (never a finalize).
                if idle.turn_ended(progressed=False) == "stop":
                    stop = IDLE_STOP
                    stopped = "model stopped calling tools"
                    break
                idle.corrected()
                unit.append({"role": "user", "content": IDLE_CORRECTION_TEXT})
                units.append(unit)
                continue
            idle.reset()
            begin_turn = getattr(gateway, "begin_turn", None)
            if callable(begin_turn):
                # Everything below was decided in this one reply: the
                # environment holds later sampling actions to one per turn.
                begin_turn()
            for call in response.tool_calls:
                if call.arguments_error is not None:
                    # NOT dispatched. The adapter could not use this call's
                    # arguments, and an empty mapping is a valid call for a
                    # tool that defaults every parameter -- it would spend the
                    # objective budget on parameters the model never chose.
                    # The model gets a structured error and can reissue the
                    # call correctly on its next turn, at no evaluation cost.
                    unit.append(unusable_result(call, reply_truncated=truncated))
                    continue
                try:
                    payload_key = executed.payload_key(call.name, dict(call.arguments))
                    executed.check(call.id, payload_key)
                except (TypeError, ValueError) as exc:
                    stop = "harness-error"
                    runtime_error = str(exc)
                    stopped = "tool call identity conflict"
                    break
                if executed.executed(call.id):
                    result = executed.result(call.id, payload_key=payload_key)
                else:
                    result = gateway.call(call.name, dict(call.arguments))
                    executed.record(call.id, result, payload_key=payload_key)
                    tool_calls_made += 1
                unit.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )
                if result.get("terminated"):
                    stopped = "episode terminated during tool call"
                    break
            units.append(unit)
            compactions += self._compact(units)
            if stop is not None:
                break

        return {
            "contract": RUNNER_CONTRACT,
            "lifecycle_contract": TASK_SESSION_CONTRACT,
            "tool_schema_version": task.get("tool_schema_version"),
            "tool_schema_sha256": task.get("tool_schema_sha256"),
            "tool_names": [spec.name for spec in specs],
            "idle_replies": idle.idle_replies,
            "corrections_sent": idle.corrections_sent,
            "model_calls": model_calls,
            "turns": turns,
            "tool_calls_made": tool_calls_made,
            "replays_served": executed.replays_served,
            # Calls whose arguments the adapter could not use and which were
            # therefore NOT dispatched. Separate from tool_calls_made: they
            # cost no evaluation, and counting them as made would hide a
            # provider emitting unusable argument JSON or cut-off calls.
            "malformed_tool_calls": malformed_tool_calls,
            "unusable_tool_calls": dict(sorted(unusable_by_kind.items())),
            "truncated_replies": truncated_replies,
            "compactions": compactions,
            "provider_retries": provider_retries,
            "truncation_retries": truncation_retries,
            "max_tokens_initial": self._max_tokens,
            "max_tokens_largest_requested": largest_max_tokens,
            # Whether the tool lists the client put on the wire are, in
            # portable form, exactly the task's: None when it did not say.
            "tools_wire": {
                "canonical_sha256": sorted(wire_tool_hashes),
                "matches_task": (None if not wire_tool_hashes else
                                 wire_tool_hashes == {str(task.get("tool_schema_sha256"))}),
            },
            "stopped": stopped,
            **({"runtime_error": runtime_error} if runtime_error is not None else {}),
            **({"stop": stop} if stop is not None else {}),
        }

    def _compact(self, units: list[list[Mapping[str, Any]]]) -> int:
        strategy = self._compaction.get("strategy")
        if strategy not in ("window", "digest"):
            return 0
        limit = int(self._compaction["max_messages"])
        dropped: list[list[Mapping[str, Any]]] = []
        while units and sum(len(unit) for unit in units) + 2 > limit:
            dropped.append(units.pop(0))
        if not dropped or strategy == "window":
            return len(dropped)

        # "digest": the dropped units are replaced by one unit that keeps
        # every (eval_id, value, source_tool) they mentioned. Dropping them
        # outright loses evaluations the agent already paid for, so it can
        # re-propose a point it no longer remembers.
        digest = digest_turns(dropped)
        if not digest:
            return len(dropped)
        # The digest itself takes room, so making it fit may require dropping
        # more units -- and each one must be folded INTO the digest before it
        # goes. Trimming retained units without re-digesting them was losing
        # exactly the evaluations this strategy exists to keep.
        while units and len(digest) + sum(len(u) for u in units) + 2 > limit:
            dropped.append(units.pop(0))
            digest = digest_turns(dropped)
        units.insert(0, digest)
        return len(dropped)
