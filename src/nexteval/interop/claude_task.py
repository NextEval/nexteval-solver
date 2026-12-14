"""One Claude Code SDK session connected to the protected task gateway.

The optional SDK is imported only when used. No objective, problem identity,
benchmark code, shell, filesystem tools or hidden evaluator data is exported.

Isolation class: ``trusted-external-harness``. The Claude Code CLI is a
same-UID host process spawned by the SDK's subprocess transport, which hands
it this process's complete environment plus the ``env`` overrides built
here. NextEval restricts what the *model* can call (only the NextEval MCP
tools; built-in tools disabled; ambient settings ignored); it does not
sandbox the operating system. See ``docs/agent-configuration.md`` and
``docs/interop-threat-model.md`` for the residual trust.

Lifecycle: the runner speaks the shared ``nexteval.task-session/1`` contract
(``nexteval.agent.task_session``): one session per solve, bounded
same-session idle correction, turn boundaries declared once per reply id,
no blind replay of an executed call, one solve-wide wall deadline.
"""
from __future__ import annotations

import asyncio
import collections
import copy
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import tempfile
import typing
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit

from nexteval.agent.task_runner import (
    DEFAULT_PROMPT_VERSION,
    RUNNER_CONTRACT,
    build_task_messages,
)
from nexteval.agent.task_session import (
    IDLE_CORRECTION_TEXT,
    IDLE_REPLY_POLICY,
    IDLE_STOP,
    TASK_SESSION_CONTRACT,
    ExecutedCalls,
    IdleCorrectionPolicy,
    TurnBoundaries,
    session_deadline_s,
    session_report,
)
from nexteval.agent.tool_export import (
    CLAUDE_MCP_PREFIX,
    PORTABLE_TOOLS_VERSION,
    check_tool_registration,
    portable_tool_specs,
    tool_projection_receipt,
    tool_schema_fingerprint,
)
from nexteval.interop.runtime_compat import claude_runtime, validate_runtime_pins
from nexteval.serialization import jsonable_copy
from nexteval.trace.sanitize import is_credential_env_name, redact_credentials

HARNESS_ID = "claude-code-agent-sdk-mcp"
#: Version of the runner's observable behaviour: the shared task-session
#: contract (bounded same-session correction, turn boundaries gated by
#: tool-use id, no replay of an executed call, a deadline derived from the
#: remaining global budget), admissions bound to payloads, unique-reply
#: counting, capped continuation turns, and runtime preflight with explicit
#: CLI resolution and version receipts.
HARNESS_VERSION = "nexteval/4"
#: Effort levels this runner forwards. Preflight checks them against the
#: installed SDK's own ``EffortLevel`` literal rather than assuming support.
EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")
#: Bound on waiting for an SDK event the CLI has necessarily already emitted
#: (the registration receipt; the assistant message a tool call belongs to).
EVENT_WAIT_S = 5.0
#: Claude Code's supported control for extra request-body fields. Measured
#: against loopback APIs with CLI 2.1.278, 2.1.280 and 2.1.281: for a model id
#: the CLI does not recognise as Claude (e.g. a DeepSeek model behind an
#: Anthropic-compatible route), ``--thinking disabled`` sends NO ``thinking``
#: field -- and such routes then apply their own default, which may be
#: thinking ON -- and ``--max-thinking-tokens N`` sends ``{"type":
#: "adaptive"}`` without the budget. A ``thinking`` object in this variable is
#: sent verbatim on every Messages request, so the runner uses it to transmit
#: an explicit disabled/enabled request exactly as asked.
THINKING_BODY_ENV = "CLAUDE_CODE_EXTRA_BODY"
#: Ambient (inherited, not explicitly mapped) credential values shorter than
#: this are not substring-redacted: real secrets are longer, and replacing a
#: short value corrupts ordinary words in the diagnostic.
MIN_AMBIENT_SECRET_LENGTH = 8


def _is_thinking_block(block: Any) -> bool:
    """A reasoning block in an assistant message; counted, never read."""

    if getattr(block, "type", None) in ("thinking", "redacted_thinking"):
        return True
    return type(block).__name__ in ("ThinkingBlock", "RedactedThinkingBlock")


def _import_sdk() -> Any:
    try:
        import claude_agent_sdk
    except ImportError as exc:
        raise ImportError("Install nexteval[claude-code] to use ClaudeCodeTaskRunner") from exc
    return claude_agent_sdk


def _sdk_version() -> str | None:
    try:
        return importlib.metadata.version("claude-agent-sdk")
    except importlib.metadata.PackageNotFoundError:
        return None


def _literal_strings(annotation: Any) -> list[str]:
    found: list[str] = []
    for arg in typing.get_args(annotation):
        if isinstance(arg, str):
            found.append(arg)
        else:
            found.extend(_literal_strings(arg))
    return found


def _sdk_effort_levels(sdk: Any) -> tuple[str, ...] | None:
    """Effort values the installed SDK declares, read from its own types.

    ``None`` means the installed SDK does not expose the information in a
    form this code recognises; the value is then unverifiable, not verified.
    """
    try:
        types_module = importlib.import_module(sdk.__name__ + ".types")
        alias = getattr(types_module, "EffortLevel", None)
        if alias is not None:
            levels = _literal_strings(alias)
            if levels:
                return tuple(levels)
        hints = typing.get_type_hints(sdk.ClaudeAgentOptions)
        levels = _literal_strings(hints.get("effort"))
        return tuple(levels) or None
    except Exception:
        return None


class ClaudeCodeTaskRunner:
    """Run one complete optimization session through Claude Agent SDK/MCP.

    ``model`` selects the external harness's model, not a NextEval TextModel.
    Omit ``base_url`` and ``env_from`` to use the CLI's existing login or the
    ``ANTHROPIC_*`` variables already in this process's environment. For a
    compatible API, use ``base_url`` and environment-name indirection such as
    ``env_from={"ANTHROPIC_API_KEY": "MY_API_KEY"}``. Credential values never
    enter the task, the description or the result; exact values of mapped or
    credential-named environment variables are redacted from SDK diagnostics.
    ``thinking`` and ``effort`` are requests to the SDK; the SDK reports no
    effective value back, only the model ids that actually answered.

    The runner sends the task once and keeps the SDK session open. When the
    model ends a turn without a tool call while the task is still open (a
    text-only reply), it sends ``IDLE_CORRECTION_TEXT`` in the same session,
    up to ``idle_corrections`` times per idle streak (a streak is reset by
    a turn that made a gateway call). A further idle reply stops the run
    with ``stop="model-no-tool-progress"``, which the kernel records as a
    harness error, never as an agent ``finalize``. Error results from the
    SDK are never corrected away. ``max_turns`` is passed to the CLI per
    query and also bounds the total assistant turns before a correction is
    sent. ``preflight`` (called by the kernel before the initial evaluation)
    refuses a missing SDK, an unsupported effort level, a missing
    ``env_from`` source variable, an unusable ``cli_path`` and a running
    asyncio event loop.

    This synchronous runner cannot be called inside an active asyncio loop;
    run the entire ``minimize`` call via ``await asyncio.to_thread(...)``.
    Objective calls execute serially. The session deadline is the smaller of
    ``timeout_s`` and what remains of the solve's ``wall_time_limit_s`` when
    the task is handed over; it cancels the SDK but cannot preempt a blocking
    Python objective. Process-level isolation is required for hard timeouts
    on slow/untrusted objectives.
    ``runtime_versions={"sdk": "0.2.158", "cli": "2.1.280"}`` enforces exact
    versions before evaluation. The default CLI is the installed SDK's bundled
    executable; both versions and their known-profile match are recorded.
    """

    #: Tells ``minimize`` that the harness owns its model and authentication:
    #: ``model=`` and in-process model call/token limits are rejected, and the
    #: kernel binds no metered model handle (``model_request_count`` is None).
    uses_external_model = True

    def __init__(self, *, model: str | None = None, base_url: str | None = None,
                 env_from: Mapping[str, str] | None = None, effort: str | None = None,
                 thinking: Mapping | None = None, max_turns: int | None = 408,
                 timeout_s: float | None = None, prompt_version: str | None = None,
                 cli_path: str | None = None, idle_corrections: int = 1,
                 runtime_versions: Mapping[str, str] | None = None,
                 session_persistence: bool = False):
        if model is not None and (not isinstance(model, str) or not model.strip()):
            raise ValueError("model must be a nonempty string or None")
        if base_url is not None:
            parsed = urlsplit(base_url)
            if (parsed.scheme not in ("http", "https") or not parsed.netloc
                    or parsed.username or parsed.password or parsed.query or parsed.fragment):
                raise ValueError(
                    "base_url must be an HTTP(S) URL without credentials/query/fragment")
        if effort not in (None, *EFFORT_LEVELS):
            raise ValueError(f"Unsupported effort; known: {list(EFFORT_LEVELS)}")
        if max_turns is not None and (
            isinstance(max_turns, bool) or not isinstance(max_turns, int) or max_turns < 1
        ):
            raise ValueError("max_turns must be a positive integer or None")
        if timeout_s is not None and (
            isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float))
            or not math.isfinite(timeout_s) or timeout_s <= 0
        ):
            raise ValueError("timeout_s must be finite and positive or None")
        IdleCorrectionPolicy(idle_corrections)  # validates the bound
        if env_from is not None and not isinstance(env_from, Mapping):
            raise ValueError("env_from must map child environment names to source names")
        for target, source in (env_from or {}).items():
            if not all(isinstance(v, str) and v.isidentifier() and v.isascii()
                       for v in (target, source)):
                raise ValueError("env_from takes environment variable names, not secret values")
        if thinking is not None:
            if not isinstance(thinking, Mapping):
                raise ValueError("thinking must be an SDK thinking configuration")
            kind = thinking.get("type")
            if kind not in ("enabled", "disabled", "adaptive"):
                raise ValueError("thinking.type must be enabled, disabled, or adaptive")
            if set(thinking) - {"type", "budget_tokens"}:
                raise ValueError("Unknown thinking configuration fields")
            budget = thinking.get("budget_tokens")
            if kind == "enabled":
                if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
                    raise ValueError("enabled thinking requires a positive budget_tokens")
            elif budget is not None:
                raise ValueError("budget_tokens applies only to enabled thinking")
        if cli_path is not None and (not isinstance(cli_path, str) or not cli_path):
            raise ValueError("cli_path must be a nonempty path or None")
        if type(session_persistence) is not bool:
            raise ValueError("session_persistence must be True or False")
        if prompt_version is None:
            prompt_version = DEFAULT_PROMPT_VERSION
        build_task_messages({}, prompt_version=prompt_version)
        self.model, self.base_url = model, base_url
        self.env_from = dict(env_from or {})
        self.effort, self.thinking = effort, copy.deepcopy(thinking)
        self.max_turns, self.timeout_s = max_turns, timeout_s
        self.prompt_version, self.cli_path = prompt_version, cli_path
        self.idle_corrections = idle_corrections
        self.session_persistence = session_persistence
        self.runtime_versions = validate_runtime_pins(runtime_versions, components=("sdk", "cli"))
        self._runtime_compatibility = None
        self._resolved_cli_path = None

    # ------------------------------------------------------------ contract
    def describe(self) -> dict[str, Any]:
        system = build_task_messages({}, prompt_version=self.prompt_version)[0]["content"]
        try:
            levels = _sdk_effort_levels(_import_sdk())
        except ImportError:
            levels = None
        return {
            "class": type(self).__name__,
            "harness_id": HARNESS_ID, "harness_version": HARNESS_VERSION,
            "contract": RUNNER_CONTRACT,
            "lifecycle_contract": TASK_SESSION_CONTRACT,
            "sdk_version": _sdk_version(),
            "sdk_effort_levels": list(levels) if levels is not None else None,
            "cli_path": self.cli_path,
            "runtime_versions": dict(self.runtime_versions),
            "runtime_compatibility": self._runtime_compatibility,
            "model_requested": self.model,
            "provider_base_url": self.base_url, "env_from": dict(self.env_from),
            "prompt_version": self.prompt_version,
            "prompt_sha256": hashlib.sha256(system.encode()).hexdigest(),
            "tool_schema_version": PORTABLE_TOOLS_VERSION,
            "effort_requested": self.effort, "thinking_requested": copy.deepcopy(self.thinking),
            # What the runner instructs the CLI to put on the wire, and how.
            # Observation (thinking blocks returned) is reported per run.
            "thinking_wire_control": self._thinking_wire_control(),
            "thinking_transport": self._thinking_transport(),
            "max_turns": self.max_turns, "timeout_s": self.timeout_s,
            "session_persistence": self.session_persistence,
            "idle_corrections": self.idle_corrections,
            "idle_reply_policy": IDLE_REPLY_POLICY,
            "idle_correction_sha256": hashlib.sha256(IDLE_CORRECTION_TEXT.encode()).hexdigest(),
            "metering_class": "external-sdk-reported", "turn_boundaries": "declared",
            "turn_boundary_gate": "pre-tool-use-hook/tool_use_id",
            "replay_guard": "recorded-result-by-tool_use_id",
            "isolation_class": "trusted-external-harness",
            "os_sandbox": False,
            "child_environment": "inherits-parent-environment-plus-env_from",
            "home": "mapped" if "HOME" in self.env_from else "inherited",
            "preflight": ["event-loop", "sdk-import", "effort-level", "cli-path",
                          "env_from-sources", "runtime-versions"],
            "session_deadline": "min(timeout_s, task budgets.wall_time_remaining_s)",
        }

    def preflight(self, settings: Mapping[str, Any] | None = None) -> None:
        """Refuse an unusable configuration before the first objective call.

        Raises ``RuntimeError`` inside a running asyncio loop, ``ImportError``
        without the optional SDK and ``ValueError`` for an effort level the
        installed SDK does not declare, a ``cli_path`` that is not an
        executable file, or an ``env_from`` source variable that is not set
        (named by variable name only). ``settings`` is the kernel's read-only
        configuration view; this runner places no restriction on user
        guidance, so it is not inspected.
        """
        self._check_event_loop()
        sdk = _import_sdk()
        levels = _sdk_effort_levels(sdk)
        if self.effort is not None and levels is not None and self.effort not in levels:
            raise ValueError(
                f"effort {self.effort!r} is not accepted by claude-agent-sdk "
                f"{_sdk_version()}; accepted: {list(levels)}"
            )
        if self.cli_path is not None and not (
            os.path.isfile(self.cli_path) and os.access(self.cli_path, os.X_OK)
        ):
            raise ValueError("cli_path does not name an executable file")
        self._resolved_cli_path, self._runtime_compatibility = claude_runtime(
            sdk, self.cli_path, {**os.environ, **self._child_env()},
            _sdk_version(), self.runtime_versions)

    def run(self, task: Mapping[str, Any], gateway: Any) -> dict[str, Any]:
        self._check_event_loop()
        remaining = session_deadline_s(task, self.timeout_s)
        if self._runtime_compatibility is None and (remaining is None or remaining > 0):
            self.preflight()
        return asyncio.run(self._run(task, gateway))

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _check_event_loop() -> None:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        raise RuntimeError(
            "Use await asyncio.to_thread(minimize, ...) inside an asyncio application")

    def _thinking_wire_control(self) -> dict[str, Any] | None:
        """The Messages ``thinking`` object this runner makes the CLI send.

        ``disabled`` and ``enabled`` are transmitted explicitly through
        :data:`THINKING_BODY_ENV` because the CLI's own flags do not transmit
        them for every model id. ``adaptive`` is left to the CLI, which sends
        it itself; ``None`` means the CLI's own default applies.
        """

        if not self.thinking:
            return None
        kind = self.thinking.get("type")
        if kind == "disabled":
            return {"type": "disabled"}
        if kind == "enabled":
            return {"type": "enabled", "budget_tokens": int(self.thinking["budget_tokens"])}
        return None

    def _thinking_transport(self) -> str:
        if self._thinking_wire_control() is not None:
            return f"cli-flag+{THINKING_BODY_ENV}"
        return "cli-flag" if self.thinking else "cli-default"

    def _apply_thinking_body(self, env: dict[str, str]) -> None:
        """Make the extra body agree with an explicit ``thinking`` request.

        The CLI sends a ``thinking`` object found in :data:`THINKING_BODY_ENV`
        verbatim and it overrides the CLI's own flag, so an extra body that the
        child would see -- mapped through ``env_from`` or inherited from this
        process -- must never silently replace what was explicitly requested.
        With any explicit request (``disabled``, ``enabled`` or ``adaptive``)
        an existing body must be a JSON object whose ``thinking``, if present,
        agrees with the request; otherwise preflight refuses (naming types
        only, never the body's other contents). ``disabled`` and ``enabled``
        are then written into the body, keeping its other fields; for
        ``adaptive`` the CLI's own flag transmits it and a consistent body is
        passed through unchanged. Without an explicit request nothing is
        checked or added: the CLI's defaults and the ambient body apply.
        """

        if not self.thinking:
            return
        requested = str(self.thinking.get("type"))
        mapped = THINKING_BODY_ENV in self.env_from
        origin = "the env_from-mapped" if mapped else "the inherited"
        raw = env.get(THINKING_BODY_ENV) if mapped else os.environ.get(THINKING_BODY_ENV)
        body: Any = {}
        if raw:
            try:
                body = json.loads(raw)
            except ValueError:
                body = None
            if not isinstance(body, dict):
                raise ValueError(
                    f"{origin} {THINKING_BODY_ENV} is not a JSON object, so it cannot be "
                    f"checked against the requested thinking type {requested!r}")
        control = self._thinking_wire_control()
        if "thinking" in body:
            existing = body["thinking"]
            existing_type = existing.get("type") if isinstance(existing, dict) else None
            agrees = (existing == control) if control is not None else (
                existing_type == requested)
            if not agrees:
                raise ValueError(
                    f"{origin} {THINKING_BODY_ENV} sets a thinking control (type "
                    f"{existing_type!r}) that contradicts the requested type {requested!r}; "
                    "it would override the request on the wire")
        if control is not None:
            env[THINKING_BODY_ENV] = json.dumps({**body, "thinking": control}, sort_keys=True)

    def _child_env(self) -> dict[str, str]:
        """The ``env`` overrides handed to the SDK (which merges them over
        this process's environment). Missing sources are named, never read."""
        missing = sorted(source for source in self.env_from.values() if source not in os.environ)
        if missing:
            raise ValueError(f"env_from source environment variable(s) not set: {missing}")
        env = {target: os.environ[source] for target, source in self.env_from.items()}
        self._apply_thinking_body(env)
        if self.base_url is not None:
            env["ANTHROPIC_BASE_URL"] = self.base_url
        # Explicit options take precedence over inherited model aliases.
        if self.model:
            for key in ("ANTHROPIC_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL",
                        "ANTHROPIC_DEFAULT_SONNET_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL"):
                env[key] = self.model
        env.update(CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1", ENABLE_TOOL_SEARCH="false")
        return env

    def _credential_values(self, env: Mapping[str, str]) -> set[str]:
        """Exact values to strip from SDK diagnostics.

        Explicitly mapped secrets (a credential-named target or source) are
        protected whatever their length. Ambient credential-named variables,
        which the CLI inherits, are protected when they are long enough that
        replacing them cannot corrupt ordinary words. Names are classified
        by whole tokens (``is_credential_env_name``), so a setting such as
        ``TOKENIZERS_PARALLELISM=false`` is never treated as a secret.
        """
        values: set[str] = set()
        for target, source in self.env_from.items():
            value = env.get(target)
            if value and (is_credential_env_name(target) or is_credential_env_name(source)):
                values.add(value)
        for key, value in os.environ.items():
            if (value and len(value) >= MIN_AMBIENT_SECRET_LENGTH
                    and is_credential_env_name(key)):
                values.add(value)
        return values

    # ------------------------------------------------------------ session
    async def _run(self, task: Mapping[str, Any], gateway: Any) -> dict[str, Any]:
        sdk = _import_sdk()
        AssistantMessage, ClaudeAgentOptions = sdk.AssistantMessage, sdk.ClaudeAgentOptions
        ClaudeSDKClient, HookMatcher = sdk.ClaudeSDKClient, sdk.HookMatcher
        ResultMessage, SdkMcpTool = sdk.ResultMessage, sdk.SdkMcpTool
        SystemMessage, create_sdk_mcp_server = sdk.SystemMessage, sdk.create_sdk_mcp_server

        specs = portable_tool_specs(task["tools"])
        expected = ["mcp__nexteval__" + spec.name for spec in specs]
        messages = build_task_messages(task, prompt_version=self.prompt_version)
        env = self._child_env()
        credential_values = self._credential_values(env)

        def sanitized_error(detail: Any) -> str:
            text = str(detail)
            for value in sorted(credential_values, key=len, reverse=True):
                text = text.replace(value, "[REDACTED]")
            return redact_credentials(text)[:1000]

        timeout = session_deadline_s(task, self.timeout_s)
        report = session_report(
            harness_id=HARNESS_ID, harness_version=HARNESS_VERSION, contract=RUNNER_CONTRACT,
            task=task, tool_schema_sha256=tool_schema_fingerprint([s.to_dict() for s in specs]),
            session_timeout_s=timeout,
        )
        report.update({
            "tool_schema_version": PORTABLE_TOOLS_VERSION, "sdk_version": _sdk_version(),
            "runtime_compatibility": self._runtime_compatibility,
            "cli_version": None, "session_id": None, "tool_registration": None,
            "assistant_messages": 0,
            # Requested, instructed-on-the-wire, and observed are three facts.
            # The runner cannot see the wire itself; it counts the reasoning
            # blocks the model returned (content never read or exported).
            "thinking_requested": copy.deepcopy(self.thinking),
            "thinking_wire_control": self._thinking_wire_control(),
            "thinking_transport": self._thinking_transport(),
            "thinking_blocks_observed": 0,
            # What the SDK is handed for its MCP server. Upstream transmission
            # by the CLI is not observed here; the loopback wire tests check it.
            "tool_projection": tool_projection_receipt("claude-mcp", [
                {"name": CLAUDE_MCP_PREFIX + spec.name, "description": spec.description,
                 "input_schema": dict(spec.input_schema)} for spec in specs]),
        })
        if timeout is not None and timeout <= 0:
            # Nothing is left of the one global wall budget: no session, no
            # model request. The kernel returns the recorded incumbent.
            report["stop"] = "wall-timeout"
            return report

        registration_ready = asyncio.Event()
        boundaries = TurnBoundaries(gateway)
        executed = ExecutedCalls()
        idle = IdleCorrectionPolicy(self.idle_corrections)
        tool_use_turn: dict[str, str] = {}
        tool_use_payloads: dict[str, str] = {}
        tool_use_seen: dict[str, asyncio.Event] = {}
        admissions: collections.deque[tuple[str, str]] = collections.deque()
        dispatch_lock = asyncio.Lock()
        client_box: dict[str, Any] = {}
        fatal: dict[str, str] = {}
        turn_limit_reached = asyncio.Event()
        assistant_reply_ids: set[str] = set()

        def deny(reason: str) -> dict[str, Any]:
            fatal.setdefault("error", reason)
            return {"continue_": False, "stopReason": "NextEval tool attribution failed.",
                    "hookSpecificOutput": {"hookEventName": "PreToolUse",
                                           "permissionDecision": "deny",
                                           "permissionDecisionReason": reason}}

        async def before_tool(input_data: Any, tool_use_id: Any, _context: Any) -> dict[str, Any]:
            if fatal:
                return deny(fatal["error"])
            if turn_limit_reached.is_set():
                return {"continue_": False, "stopReason": "NextEval model-turn limit reached."}
            # Turn-boundary gate keyed by tool-use id. The CLI writes the
            # assistant message before it asks to run that message's tools,
            # but the SDK handles the two on different tasks, so the order in
            # which THIS code observes them is scheduler-dependent. Waiting
            # for the message that owns the id makes the boundary exact
            # regardless of scheduling; not finding it is a denial.
            if not tool_use_id and isinstance(input_data, Mapping):
                tool_use_id = input_data.get("tool_use_id")
            if not tool_use_id:
                report["gate_errors"] += 1
                return deny("NextEval needs a tool_use_id to attribute this call to a model turn")
            event = tool_use_seen.setdefault(str(tool_use_id), asyncio.Event())
            try:
                await asyncio.wait_for(event.wait(), timeout=EVENT_WAIT_S)
            except asyncio.TimeoutError:
                report["gate_errors"] += 1
                return deny("NextEval did not observe the assistant message this call belongs to")
            if not isinstance(input_data, Mapping):
                report["gate_errors"] += 1
                return deny("NextEval needs the tool name and arguments for admission")
            payload_key = executed.payload_key(input_data.get("tool_name"), input_data.get("tool_input"))
            if tool_use_payloads[str(tool_use_id)] != payload_key:
                report["gate_errors"] += 1
                return deny("Tool admission differs from its assistant message")
            admissions.append((str(tool_use_id), payload_key))
            return {}

        def handler_for(name: str):
            async def handler(arguments: Mapping[str, Any]) -> dict[str, Any]:
                if fatal:
                    raise RuntimeError(fatal["error"])
                await asyncio.wait_for(registration_ready.wait(), timeout=EVENT_WAIT_S)
                if not report["tool_registration"]:
                    raise RuntimeError("No valid tool registration receipt")
                payload_key = executed.payload_key("mcp__nexteval__" + name, arguments)
                matching = [entry for entry in admissions if entry[1] == payload_key]
                if not matching or len({entry[0] for entry in matching}) != 1:
                    # Fail closed: a call the PreToolUse gate never admitted
                    # has no attributable turn. Nothing is dispatched, the
                    # session is interrupted, and the run ends as a harness
                    # error rather than silently using per-call semantics.
                    report["gate_errors"] += 1
                    fatal.setdefault("error", (
                        "tool call has no unambiguous matching PreToolUse admission; "
                        "NextEval refuses to guess its call id"))
                    client = client_box.get("client")
                    if client is not None:
                        try:
                            await asyncio.wait_for(client.interrupt(), timeout=EVENT_WAIT_S)
                        except Exception:
                            pass
                    raise RuntimeError(fatal["error"])
                call_id, _ = matching[0]
                admissions.remove(matching[0])
                async with dispatch_lock:
                    if executed.executed(call_id):
                        # A redelivered call id (lost response, resumed
                        # session) is served from the record; its evaluations
                        # were spent once and are in the ledger.
                        result = executed.result(call_id, payload_key=payload_key)
                        report["replays_served"] = executed.replays_served
                    else:
                        boundaries.declare(tool_use_turn[call_id])
                        report["turns_declared"] = boundaries.declared
                        report["gateway_calls"] += 1
                        result = gateway.call(name, arguments)
                        executed.record(call_id, result, payload_key=payload_key)
                return {"content": [{"type": "text", "text": json.dumps(result)}]}
            return handler

        async def after_tool(_input: Any, _id: Any, _context: Any) -> dict[str, Any]:
            if gateway.done:
                return {"continue_": False,
                        "stopReason": "NextEval task terminated; return the incumbent."}
            owner = tool_use_turn.get(str(_id))
            if (self.max_turns is not None and report["assistant_messages"] >= self.max_turns
                    and owner is not None and all(
                        executed.executed(cid) for cid, turn in tool_use_turn.items() if turn == owner)):
                turn_limit_reached.set()
                return {"continue_": False, "stopReason": "NextEval model-turn limit reached."}
            return {}

        sdk_tools = [SdkMcpTool(name=s.name, description=s.description,
                               input_schema=dict(s.input_schema), handler=handler_for(s.name))
                     for s in specs]

        async def consume(client: Any) -> Any:
            """Consume one query's messages; return its ResultMessage."""
            result = None
            async for message in client.receive_response():
                if isinstance(message, SystemMessage) and message.subtype == "init":
                    actual = message.data.get("tools")
                    if not isinstance(actual, list) or not all(isinstance(n, str) for n in actual):
                        raise RuntimeError("Claude init did not report registered tool names")
                    report["cli_version"] = message.data.get("claude_code_version")
                    if (self._runtime_compatibility is not None and report["cli_version"]
                            != self._runtime_compatibility["observed"]["cli"]):
                        raise RuntimeError("Claude init version differs from preflight receipt")
                    report["session_id"] = message.data.get("session_id")
                    report["tool_registration"] = check_tool_registration(
                        expected, actual, runtime={"sdk_version": report["sdk_version"],
                                                   "cli_version": report["cli_version"]})
                    registration_ready.set()
                elif isinstance(message, AssistantMessage):
                    # The SDK may deliver multiple content blocks as separate
                    # AssistantMessages with the SAME upstream message id.
                    reply_id = getattr(message, "message_id", None)
                    if reply_id is None or str(reply_id) not in assistant_reply_ids:
                        report["assistant_messages"] += 1
                        if reply_id is not None:
                            assistant_reply_ids.add(str(reply_id))
                    if message.model not in report["actual_models"]:
                        report["actual_models"].append(message.model)
                    thinking = sum(1 for block in message.content if _is_thinking_block(block))
                    if thinking:
                        report["thinking_blocks_observed"] += thinking
                        if (self.thinking or {}).get("type") == "disabled" and not fatal:
                            # Fail closed: a run that asked for no reasoning
                            # must not continue under an unrequested mode.
                            fatal["error"] = (
                                "thinking was requested disabled but the model returned "
                                f"{thinking} thinking block(s)")
                            try:
                                await asyncio.wait_for(client.interrupt(), timeout=EVENT_WAIT_S)
                            except Exception:
                                pass
                    blocks = [block for block in message.content if hasattr(block, "name")]
                    if self.max_turns is not None and report["assistant_messages"] > self.max_turns:
                        turn_limit_reached.set()
                        await asyncio.wait_for(client.interrupt(), timeout=EVENT_WAIT_S)
                        continue
                    if blocks:
                        turn_id = message.message_id
                        if not turn_id:
                            raise RuntimeError("Claude tool message is missing message_id")
                        for block in blocks:
                            block_id = getattr(block, "id", None)
                            if not block_id:
                                raise RuntimeError("Claude tool_use block is missing its id")
                            payload_key = executed.payload_key(block.name, getattr(block, "input", None))
                            if (str(block_id) in tool_use_payloads
                                    and tool_use_payloads[str(block_id)] != payload_key):
                                raise RuntimeError("A repeated Claude tool_use id changed its arguments")
                            tool_use_payloads[str(block_id)] = payload_key
                            tool_use_turn[str(block_id)] = str(turn_id)
                            tool_use_seen.setdefault(str(block_id), asyncio.Event()).set()
                elif isinstance(message, ResultMessage):
                    result = message
                    report["sdk_result_subtype"] = message.subtype
                    report["sdk_terminal_reason"] = getattr(message, "terminal_reason", None)
                    report["sdk_num_turns"] = getattr(message, "num_turns", None)
                    report["api_error_status"] = getattr(message, "api_error_status", None)
                    if message.is_error and getattr(message, "result", None):
                        report["sdk_error"] = sanitized_error(message.result)
                    report["usage"] = jsonable_copy(message.usage)
            return result

        async def session(working: str) -> None:
            options = ClaudeAgentOptions(
                model=self.model, fallback_model=None, system_prompt=messages[0]["content"],
                tools=[], allowed_tools=expected, strict_mcp_config=True,
                mcp_servers={"nexteval": create_sdk_mcp_server("nexteval", tools=sdk_tools)},
                setting_sources=[], cwd=working, env=env,
                cli_path=self._resolved_cli_path or self.cli_path,
                max_turns=self.max_turns, effort=self.effort, thinking=self.thinking,
                extra_args={} if self.session_persistence else {"no-session-persistence": None},
                hooks={"PreToolUse": [HookMatcher(hooks=[before_tool])],
                       "PostToolUse": [HookMatcher(hooks=[after_tool])]},
            )
            async with ClaudeSDKClient(options=options) as client:
                client_box["client"] = client
                prompt = messages[1]["content"]
                while True:
                    calls_before = report["gateway_calls"]
                    report["queries"] += 1
                    await client.query(prompt)
                    result = await consume(client)
                    if not report["tool_registration"]:
                        raise RuntimeError(
                            "Claude session ended without a tool registration receipt")
                    if result is None:
                        raise RuntimeError("Claude session ended without a result message")
                    if fatal:
                        report["stop"] = "harness-error"
                        report["sdk_error"] = sanitized_error(fatal["error"])
                        return
                    if result.is_error:
                        # A genuine SDK/provider error is never corrected away,
                        # even when the task had already finished.
                        report["stop"] = "harness-error"
                        return
                    if gateway.done:
                        report["stop"] = "completed"
                        return
                    if turn_limit_reached.is_set():
                        report["stop"] = "turn-limit"
                        return
                    # A normal result while the task is open: the model ended
                    # its turn without finalize. Correct in the same session,
                    # a bounded number of times per idle streak.
                    decision = idle.turn_ended(progressed=report["gateway_calls"] > calls_before)
                    report["idle_replies"] = idle.idle_replies
                    if decision == "stop":
                        report["stop"] = IDLE_STOP
                        return
                    if (self.max_turns is not None
                            and report["assistant_messages"] >= self.max_turns):
                        report["stop"] = "turn-limit"
                        return
                    idle.corrected()
                    report["corrections_sent"] = idle.corrections_sent
                    prompt = IDLE_CORRECTION_TEXT

        async def guarded_session(working: str) -> None:
            try:
                await session(working)
            except Exception as exc:
                # An SDK/transport TimeoutError is not expiry of the solver's
                # outer deadline. Cancellation from wait_for still propagates.
                report["stop"] = "harness-error"
                report["sdk_error"] = sanitized_error(f"{type(exc).__name__}: {exc}")

        try:
            with tempfile.TemporaryDirectory(prefix="nexteval-claude-") as working:
                await asyncio.wait_for(guarded_session(working), timeout=timeout)
        except asyncio.TimeoutError:
            report["stop"] = "wall-timeout"
        except Exception as exc:
            # Keep partial registration/usage evidence and redact exact
            # credential values even when the SDK raises before a result.
            report["stop"] = "harness-error"
            report["sdk_error"] = sanitized_error(f"{type(exc).__name__}: {exc}")
        return report
