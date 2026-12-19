"""Task-agent episode: one long-lived runner, one trusted environment.

A single ``AgentRunner.run`` invocation spans the complete solve: the
runner drives the
:class:`DFOTaskEnvironment` through a tool gateway for as many reads,
analyses, memory operations, and sampling actions as it likes until it
finalizes or a hard limit fires.

What does NOT change is ownership. The environment exclusively holds the
objective, the ordered evaluation ledger, budgets, validation, RNG,
diagnostics, the trace, and termination. The runner receives only:

- a serializable task description (dimension, start point, budgets, frozen
  tool schemas generated from the catalog, contract version) — never the
  Python objective handle, a benchmark identity, an optimum, verifier
  data, credentials, or any mutable internal object;
- a gateway whose every call is counted, read-character-metered, wall-clock checked,
  and dispatched by the environment.

Sampling actions execute *inside* the environment: validation against the
generated catalog schema, evaluation through the same
:func:`~nexteval.engine.solver.apply_resolved_decision` mechanics (ledger
append, trust-region ratio, radius transition, decision memory, trace
events), and a truthful result returned to the same
ongoing conversation. There is no record/log tool: recording is mechanical
and outside the agent's power to invoke, skip, or forge.

Task stops preserve the running minimum over the ledger: objective
evaluations (status 1), tool-call turns (3), invalid evaluations (4),
ftarget (0), wall time (8), agent ``finalize`` or clean runner return (7),
and runner failure (9). A method's ``rhoend`` stop does not end this task.
Read-result quota exhaustion never terminates the task: further reads fail
structurally while acting stays possible. Nothing is evaluated
after a task ends; a runner failure returns the recorded incumbent with a
non-success classification.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import replace
from typing import Any, Callable, Mapping, Protocol, runtime_checkable
from uuid import uuid4

import numpy as np

from nexteval.agent.action_schema import (
    check_declared_arguments,
    normalize_parameters,
    validate_action,
)
from nexteval.agent.tool_export import (
    PORTABLE_TOOLS_VERSION, portable_tool_specs, tool_schema_fingerprint,
)
from nexteval.agent.contracts import ModelToolCall, TextModel, unknown_id_message
from nexteval.agent.memory import AgentMemoryStore
from nexteval.agent.policy import Action
from nexteval.agent.session import DecisionSession, SessionBudget
from nexteval.agent.task_tools import (
    EXECUTE_ACTION,
    PREVIEW_MODEL,
    TASK_CONTRACT_VERSION,
    TASK_TOOLS,
    action_tool_specs,
    campaign_tool_specs,
    proposal_id_for,
    observation_information,
    task_instructions,
    task_instructions_version,
    task_read_request_for,
    task_tool_specs,
)
from nexteval.catalog.spec import ToolManual, resolve_parameters_from_manual
from nexteval.catalog.store import BoundedManualStore
from nexteval.knowledge import BoundedKnowledgeStore, KnowledgeCatalog
from nexteval.numerics.model import parameter_count
from nexteval.numerics.structure import newton_step
from nexteval.numerics.trust_region import trust_region_step
from nexteval.options import SolverOptions
from nexteval.result import DFOResult
from nexteval.tools import ToolRegistry, toolset_registry
from nexteval.trace import TraceWriter
from nexteval.trace.diagnostics import DiagnosticLog
from nexteval.trace.writer import TRACE_ARTIFACT_KIND
from nexteval.trace.sanitize import (
    argument_shapes,
    credential_key_paths,
    redact_credentials,
    redact_metadata,
    without_credential_keys,
)

from .budget import BudgetLedger
from .decisions import DecisionMemory
from .history import OptimizationHistory
from .initialization import initialize_objective, run_preflight
from .metering import MeteredTextModel, PolicyModelHandle
from .method_book import MethodBook
from .methods import (
    EXTREME_DEVIATION_FACTOR,
    MethodContext,
    MethodError,
    MethodStop,
    NewtonJumpMethod,
    TrustRegionMethod,
    _robust_deviation_scale,
    build_method,
    curvature_model,
)
from .objective import ObjectiveInvoker
from .radius import resolve_radius_policy
from .readiness import readiness_of
from .solver import (
    STATUS_MESSAGES,
    DecisionCounters,
    ResolvedDecision,
    TrustRegionState,
    _best_or_none,
    _build_snapshot,
    _build_summary,
    _describe_policy,
    _fold_batch_size,
    _jsonable_history,
    _validate_batch,
    apply_resolved_decision,
)
from .state import OptimizationState
from .transaction import EvaluationTransaction


@runtime_checkable
class AgentRunner(Protocol):
    """The versioned harness contract (``nexteval.task-agent/2``).

    ``run`` receives the serializable task description and the gateway,
    drives the episode, and returns a serializable report. ``describe``
    must disclose everything that shapes behavior — harness id/version,
    model identity, prompt hash, compaction/memory policy, limits — and
    never credentials; configuration fingerprints hash it.

    A runner-owned session deadline must stop/join its workers and return
    ``{"stop": "wall-timeout", ...}``. This is an adapter report, not a
    model-authored ``finalize`` call. When the kernel has not already ended
    the episode it returns the ledger incumbent with status 8, without
    further evaluations; a provider or harness failure reported as
    ``{"stop": "provider-error"}`` / ``"harness-error"`` becomes status 9
    the same way. If the kernel had already ended the episode (the last
    action spent the budget), that reason is preserved and the report is
    recorded beside it: the run is then not a clean completion, but its
    status still says what stopped the evaluations. An individual provider
    request timeout is an error, not this deadline.
    """

    def run(self, task: Mapping[str, Any], gateway: "ToolGateway") -> Mapping[str, Any]:
        ...

    def describe(self) -> Mapping[str, Any]:
        ...


class ToolGateway:
    """The runner's only handle on the environment: serializable in, out."""

    def __init__(self, environment: "DFOTaskEnvironment") -> None:
        self._environment = environment

    def call(self, name: str, arguments: Mapping[str, Any] | None = None) -> dict[str, Any]:
        return self._environment.call_tool(str(name), dict(arguments or {}))

    def begin_turn(self) -> None:
        """Mark a model-turn boundary (see the environment's one-action-per-
        turn contract). Optional: a runner that never calls this keeps
        per-call semantics."""

        self._environment.begin_model_turn()

    @property
    def done(self) -> bool:
        return self._environment.status is not None

    @property
    def status(self) -> int | None:
        return self._environment.status



def evaluations_used(gateway: ToolGateway) -> int:
    """Objective evaluations recorded so far in ``gateway``'s episode.

    Kernel-side (the nexteval.toolset/1 fallback uses it); not part of the gateway's
    surface, and it charges no read.
    """

    return int(gateway._environment._state.budget.nfev)


#: Stop labels a runner may report that the kernel reads as a clean end.
#: Matched on the normalized word (lower case; ``_`` and blanks folded to
#: ``-``). Anything else the kernel recognises is a timeout or an error;
#: anything it does not recognise stays ``unknown`` rather than being
#: rounded to either.
_CLEAN_RUNNER_STOPS = frozenset({
    "completed", "complete", "finished", "finalized", "finalize", "done",
    "clean", "agent-stop", "agent-stopped", "agent-finalized",
})
_TIMEOUT_STOP_MARKERS = ("timeout", "timed-out", "deadline", "time-limit")
_ERROR_STOP_MARKERS = ("error", "fail", "crash", "abort", "cancel", "interrupt",
                       "exception", "disconnect", "broken")


def classify_runner_stop(report: Any) -> dict[str, Any]:
    """What a runner's return value says about how the session ended.

    ``kind`` is one of ``none`` (nothing reported), ``clean``, ``timeout``,
    ``error``, ``unknown`` (a label the kernel does not recognise) or
    ``malformed`` (not a string). The label is read from ``stop``, or from
    the older ``stopped`` key the packaged native runner writes.

    Only ``timeout`` and ``error`` may set an episode status, and only when
    the kernel has not already ended the episode itself; an ``unknown`` label
    is recorded as unknown and never rounded to a clean finish or a failure.
    """

    if not isinstance(report, Mapping):
        return {"reported": None, "kind": "none"}
    value = report.get("stop", report.get("stopped"))
    if value is None:
        return {"reported": None, "kind": "none"}
    if not isinstance(value, str):
        return {"reported": f"<{type(value).__name__}>", "kind": "malformed"}
    word = value.strip().lower().replace("_", "-").replace(" ", "-")
    if word in _CLEAN_RUNNER_STOPS:
        kind = "clean"
    elif word in {"model-budget-exhausted", "model-truncation-exhausted",
                  "model-no-tool-progress", "turn-limit"}:
        kind = "error"
    elif any(marker in word for marker in _TIMEOUT_STOP_MARKERS) and word.startswith(
        ("provider-", "upstream-", "request-", "transport-")
    ):
        kind = "error"
    elif any(marker in word for marker in _TIMEOUT_STOP_MARKERS):
        kind = "timeout"
    elif any(marker in word for marker in _ERROR_STOP_MARKERS):
        kind = "error"
    else:
        kind = "unknown"
    return {"reported": value[:200], "kind": kind}


def _manifest_options(options: SolverOptions) -> dict[str, Any]:
    """Options as manifest data, with no route for a secret to reach disk.

    A live model object becomes its ``describe()``, which every client writes
    to exclude its token. A model SPEC is a nested mapping and must be
    redacted rather than copied: credential-named fields are removed at every
    depth and the removed paths recorded, so the redaction is visible.

    Second layer by design -- ``harness._build_model`` refuses such a spec
    outright -- because this must hold however the spec was built. Non-secret
    extension values are kept: they are behaviour-bearing provenance, and
    dropping them would make two different configurations look identical.
    """

    payload = options.to_dict()
    model = payload.get("model")
    if model is not None and not isinstance(model, (str, Mapping)):
        describe = getattr(model, "describe", None)
        payload["model"] = dict(describe()) if callable(describe) else type(model).__name__
    elif isinstance(model, Mapping):
        removed = credential_key_paths(model)
        payload["model"] = without_credential_keys(model)
        if removed:
            payload["model_spec_redacted_keys"] = sorted(removed)
    for key in ("runner_options",):
        if payload.get(key) is not None:
            payload[key] = without_credential_keys(dict(payload[key]))
    payload["option_schema"] = "nexteval.options/2"
    payload["explicit_fields"] = sorted(options._explicit_fields)
    payload["requested_option_names"] = list(options._requested_names)
    return payload


def _continuation_receipt(method: Any) -> dict[str, Any]:
    """Trace-only note on how a campaign used its family's saved state.

    Kept out of the agent-visible campaign result: it is an audit record of
    the numerical path, not an observation.
    """

    mode = getattr(method, "resume_mode", None)
    if mode is None:
        return {}
    return {"continuation_receipt": {
        "mode": str(mode),
        "reason": str(getattr(method, "resume_reason", "")),
        "paused_by": getattr(method, "ended_by", None),
    }}


def _analysis_only(name: str, arguments: Mapping[str, Any]) -> bool:
    """``run_analysis`` with ``max_evaluations=0``: it evaluates nothing, so,
    like a read, it is not the one sampling action of a model turn."""

    value = arguments.get("max_evaluations") if isinstance(arguments, Mapping) else None
    return name == "run_analysis" and not isinstance(value, bool) and value == 0


class DFOTaskEnvironment:
    """Stateful DFO task environment; sole custodian of the objective."""

    def __init__(
        self,
        fun: Callable[..., float],
        x0: np.ndarray,
        args: tuple[Any, ...] = (),
        *,
        options: SolverOptions,
        registry: ToolRegistry | None = None,
        text_model: TextModel | None = None,
        toolset_source: str = "default",
    ) -> None:
        self._run_id = uuid4().hex
        self._x0 = np.asarray(x0, dtype=float).copy()
        self._options = options
        self._registry = (registry or toolset_registry()).with_analysis_helpers(
            options.analysis_helpers)
        self._schemas = self._registry.parameter_schemas()
        self._toolset_source = toolset_source
        #: Kernel method campaigns this toolset offers (engine/methods.py),
        #: their manuals and generated schemas.
        self._campaign_manuals = dict(self._registry.campaign_manuals())
        self._campaign_schemas = {
            name: manual.json_schema() for name, manual in self._campaign_manuals.items()
        }
        #: Declared schemas of the gateway's control, read and memory tools
        #: (finalize, get_state, get_situation, the session reads and memory
        #: tools). Sampling, preview and campaign tools validate on their own
        #: paths; checking these here keeps a cut-off ``finalize`` carrying
        #: only a gateway's ``raw_arguments`` wrapper from ending the task.
        self._declared_schemas = {
            manual.tool_id: dict(manual.input_schema)
            for manual in TASK_TOOLS
            if manual.tool_id not in ("execute_action", "preview_model")
        }
        self._book = MethodBook()
        #: Bumped by every resolution restart, so a running campaign can
        #: tell that the state it was planning against no longer exists.
        self._restart_epoch = 0
        self._campaign_log: list[dict[str, Any]] = []

        history = OptimizationHistory()
        budget = BudgetLedger(options.maxfev)
        radius = options.initial_radius(self._x0)
        if options.rhoend > radius:
            raise ValueError("rhoend must not exceed the initial radius")
        self._state = OptimizationState(
            run_id=self._run_id,
            dimension=len(self._x0),
            history=history,
            budget=budget,
            radius=radius,
            initial_radius=radius,
        )
        self._radius_policy = resolve_radius_policy(
            options.radius_policy, toolset_source
        )
        self._trust_region = TrustRegionState()
        self._counters = DecisionCounters()
        self._decision_memory = DecisionMemory()
        self._agent_memory = AgentMemoryStore(options.memory_budget())
        self._knowledge_catalog = KnowledgeCatalog()
        self._knowledge = BoundedKnowledgeStore(self._knowledge_catalog)
        tool_catalog = self._registry.catalog()
        # Episode-scale manual budget: the per-decision store caps exist to
        # bound one prompt; an episode reads across its whole life.
        self._manuals = (
            BoundedManualStore(tool_catalog, max_reads=64, max_chars=48_000,
                               style=ToolManual.DEFAULT_CARD_STYLE)
            if tool_catalog is not None
            else None
        )
        self._catalog = tool_catalog

        trace_config = options.resolved_trace()
        from pathlib import Path

        self._trace = TraceWriter(
            Path(options.run_dir), self._run_id, config=trace_config
        )
        self._meter: MeteredTextModel | None = None
        if text_model is not None:
            self._meter = MeteredTextModel(
                text_model,
                max_calls=options.model_call_limit,
                max_tokens=options.model_token_limit,
                on_event=self._trace.event,
                prompt_capture=self._trace.config.prompts,
                prompt_deny_tokens=self._trace.config.prompt_deny_tokens,
            )

        # Non-evidential. Holds no writer and cannot reach the trace; see
        # nexteval/trace/diagnostics.py for why the two axes are separate.
        self._log = DiagnosticLog(options.resolved_log_level(), prefix="task-agent")
        self._log.info(
            "episode start",
            dimension=len(self._x0),
            maxfev=options.maxfev,
            toolset=toolset_source,
        )
        # The observation declaration is resolved ONCE here and is the single
        # source for the evaluation cache, the task instructions every runner
        # receives, and the manifest/summary records. Raises on an invalid
        # combination (objective_noise="present" with cache_evaluations=True)
        # before any objective evaluation.
        self._evaluation_cache = options.resolved_evaluation_cache()
        self._observation = observation_information(
            options.objective_noise, self._evaluation_cache)
        analysis = "run_analysis" in self._registry.campaign_names
        #: The resolved ``analysis_helpers`` setting, recorded in the manifest,
        #: the task description and the summary; None when the toolset offers
        #: no run_analysis, which is then left out of all three.
        self._analysis_helpers = bool(options.analysis_helpers) if analysis else None
        self._instructions = task_instructions(
            options.objective_noise, self._evaluation_cache,
            analysis_helpers=bool(options.analysis_helpers))
        self._instructions_version = task_instructions_version(
            analysis_helpers=bool(options.analysis_helpers))
        self._invoker = ObjectiveInvoker(fun, args, len(self._x0))
        self._transaction = EvaluationTransaction(
            self._invoker,
            budget,
            history,
            self._trace.event,
            cache_evaluations=self._evaluation_cache,
            cache_invalid_evaluations=options.cache_invalid_evaluations,
        )

        self.status: int | None = None
        self._finalize_reason: str | None = None
        self._restarts_used = 0
        self._tool_calls = 0
        self._controller_actions = 0
        #: Raw contract failures by the model, independent of coercion mode:
        #: every sampling action whose arguments AS RECEIVED did not satisfy
        #: the schema, whether later repaired (lossless coercion) or rejected. This is
        #: the number the schema-reliability gate is scored on.
        self._raw_schema_issues = 0
        #: One-sampling-action-per-model-turn contract (active only once a
        #: runner declares turn boundaries via ``begin_model_turn``): extra
        #: sampling actions inside the same turn are deferred with a
        #: structured notice, because they were decided before the first
        #: action's outcome — and its state transition — existed.
        self._turn_protocol = False
        self._turn_action_executed = False
        self._deferred_actions = 0
        # Calls that arrived after the task had ended: served (read-only,
        # within the allowance) or refused. Kept apart from tool_calls_used,
        # which counts calls admitted while the task was open.
        self._post_termination_calls = 0
        self._post_termination_rejected = 0
        #: get_state result bytes; session-served reads are metered by the
        #: episode session's own char accounting (one meter per byte, never
        #: two meters over the same cap).
        self._state_read_bytes = 0
        self._started = time.monotonic()
        self._snapshot = None
        self._session = self._build_session()
        self._emitted_session_records = 0

        import platform

        import nexteval  # Lazy: avoids a circular import at package-load time.
        from nexteval.trace.writer import TRACE_SCHEMA

        self._trace.write_manifest(
            {
                "run_id": self._run_id,
                "trace_schema": TRACE_SCHEMA,
                "execution": "task-agent",
                "contract": TASK_CONTRACT_VERSION,
                "task_instructions_version": self._instructions_version,
                # The text actually delivered this run, not a static default.
                "task_instructions_sha256": hashlib.sha256(
                    self._instructions.encode()
                ).hexdigest(),
                **self._analysis_helpers_record(),
                "observation_policy": self._observation_policy_record(),
                "package_version": getattr(nexteval, "__version__", "unknown"),
                "numpy_version": np.__version__,
                "python_version": platform.python_version(),
                "platform": platform.platform(),
                "dimension": len(self._x0),
                "x0": self._x0,
                "seed": options.seed,
                "options": {**_manifest_options(options), "trace": trace_config.to_dict()},
                "trace_config": trace_config.to_dict(),
                # Provenance only. Diagnostics are not evidence: this value
                # never changes an event, a record, or the summary.
                "log_level": options.resolved_log_level(),
                "model": dict(self._meter.describe()) if self._meter is not None else None,
                "toolset": {
                    **self._registry.describe(),
                    "source": toolset_source,
                },
                "radius_policy": self._radius_policy.describe(),
                "catalog_fingerprint": (
                    self._catalog.fingerprint() if self._catalog is not None else None
                ),
                "knowledge_cards": list(self._knowledge_catalog.ids()),
            }
        )

    # ------------------------------------------------------------ session
    def _build_session(self) -> DecisionSession:
        environment = self

        class _LiveHistory:
            """Read-only view proxy that always serves the CURRENT ledger."""

            def recent(self, k: int):
                return environment._current_snapshot().history.recent(k)

        return DecisionSession(
            observe=lambda name: self._current_snapshot().diagnostics.get(name),
            observation_tools=(),  # replaced per call; see _serve_read
            manuals=self._manuals,
            knowledge=self._knowledge,
            history_view=_LiveHistory(),
            budget=SessionBudget(
                max_reads=self._options.task_max_tool_calls,
                max_chars=self._options.read_result_limit(),
            ),
            source="task-agent",
            memory=self._agent_memory,
        )

    def _current_snapshot(self):
        if self._snapshot is None:
            self._snapshot = _build_snapshot(
                self._state,
                self._registry,
                self._trust_region.to_dict(self._radius_policy),
                self._decision_memory.view(),
                self._book.view(),
                evaluation_cache=self._evaluation_cache,
            )
        return self._snapshot

    def _invalidate_snapshot(self) -> None:
        self._snapshot = None

    # ------------------------------------------------------------ lifecycle
    def initialize(self) -> None:
        deadline = (None if self._options.wall_time_limit_s is None
                    else self._started + self._options.wall_time_limit_s)
        self.status = initialize_objective(
            self._x0, state=self._state, transaction=self._transaction,
            options=self._options, emit=self._trace.event, deadline=deadline,
        )
        self._invalidate_snapshot()

    def decisions_settled(self) -> int:
        """How many decisions the AGENT settled this episode.

        Read by the finalize path to tell a runner that chose to stop from a
        runner that never started.
        Only the count is exposed; nothing here lets a caller influence it.
        """

        return self._counters.decisions

    def task_description(self) -> dict[str, Any]:
        """Serializable, identity-free, capability-free. What a harness on
        the far side of a wire would receive."""

        surface = self._options.task_action_surface
        action_tools = {}
        for name in self._registry.proposal_names:
            if surface == "generic":
                manual = self._registry.manuals().get(name)
                action_tools[name] = {
                    "summary": manual.summary if manual is not None else "",
                    "max_batch": self._registry.max_batch(name),
                    "schema": dict(self._schemas[name]),
                }
            else:
                # Everything else (summary, cost, preconditions, schema)
                # travels ON the native tool spec; repeating it here would
                # duplicate pinned prompt tokens without adding capability.
                action_tools[name] = {"native_tool": "act_" + name}
        tools = [
            spec.to_dict()
            for spec in task_tool_specs()
            if surface == "generic" or spec.name != EXECUTE_ACTION.tool_id
        ]
        if surface == "per_tool":
            tools.extend(spec.to_dict() for spec in action_tool_specs(self._registry))
        # Campaign tools are always provider-native: their schemas are the
        # catalog's campaign manuals, generated, never hand-written here.
        campaign_specs = campaign_tool_specs(self._registry)
        tools.extend(spec.to_dict() for spec in campaign_specs)
        campaign_tools = {
            spec.name: {
                "summary": self._campaign_manuals[spec.name].summary,
                "cost": self._campaign_manuals[spec.name].budget_cost,
            }
            for spec in campaign_specs
        }
        tools = [spec.to_dict() for spec in portable_tool_specs(tools)]
        description = {
            "schema": "nexteval.dfo-task/1",
            "contract": TASK_CONTRACT_VERSION,
            "instructions": self._instructions,
            "instructions_version": self._instructions_version,
            "instructions_sha256": hashlib.sha256(self._instructions.encode()).hexdigest(),
            **self._analysis_helpers_record(),
            # Machine-readable twin of the OBSERVATIONS paragraph of the
            # instructions: the user's declaration and the resolved cache.
            "observation_policy": {
                "objective_noise": self._observation["objective_noise"],
                "evaluation_cache": self._observation["evaluation_cache"],
                "statement_version": self._observation["statement_version"],
            },
            "dimension": int(self._state.dimension),
            "x0": self._x0.tolist(),
            "f0": self._observed_f0(),
            "budgets": {
                "maxfev": int(self._options.maxfev),
                "remaining_objective_evaluations": int(self._state.budget.remaining),
                "max_tool_calls": int(self._options.task_max_tool_calls),
                "max_read_result_bytes": int(self._options.read_result_limit()),
                "wall_time_limit_s": self._options.wall_time_limit_s,
                # What is left of the ONE global wall budget when the task is
                # handed over. The initial evaluation has already consumed
                # part of it; a runner deadline must be derived from this,
                # never from a fresh copy of the limit.
                "wall_time_remaining_s": self._wall_time_remaining(),
                "model_call_limit": self._options.model_call_limit,
                "model_token_limit": self._options.model_token_limit,
            },
            "tools": tools,
            "tool_schema_version": PORTABLE_TOOLS_VERSION,
            "tool_schema_sha256": tool_schema_fingerprint(tools),
            "action_tools": action_tools,
            "campaign_tools": campaign_tools,
            "campaign_max_evals": self._options.max_evals_per_method_call,
            "action_surface": surface,
            # Versioned multi-action semantics. In-process runners declare a
            # model-turn boundary with gateway.begin_turn(); a wire/RPC
            # harness MUST forward the same boundary as a distinguished
            # begin_turn message before dispatching a reply's tool calls.
            # A harness that never declares boundaries gets per-call
            # semantics — recorded per episode as turn_protocol_active.
            "turn_protocol": {
                "version": "one-sampling-action-per-turn/1",
                "rule": (
                    "at most one sampling action executes per declared "
                    "model turn; further sampling actions in the same turn "
                    "are deferred unspent with a structured notice; reads "
                    "are unrestricted"
                ),
                "activation": "runner-declared via gateway.begin_turn",
            },
            "toolset": self._toolset_source,
            "catalog": {
                "fingerprint": (
                    self._catalog.fingerprint() if self._catalog is not None else None
                ),
            },
            "memory_budget": self._agent_memory.budget.to_dict(),
        }
        if self._options.user_instructions:
            description["user_instructions"] = self._options.user_instructions
        if self._state.history.records and not self._state.history.records[0].valid:
            finite = self._state.history.valid_records()
            if finite:
                anchor = finite[0]
                # x0/f0 remain the requested start and its actual observation.
                # Do not label the recovered value as though it came from x0.
                description["initial_recovery"] = {
                    "recovered": True,
                    "x": anchor.x.tolist(),
                    "value": float(anchor.value),
                    "eval_id": anchor.eval_id,
                    "additional_evaluations": anchor.eval_id - 1,
                }
        # DETACH, not merely check. The schema copies above are shallow, so
        # nested `properties` would stay shared with the mapping the
        # validator enforces, and editing the received task would change what
        # the environment accepts. The round trip subsumes the old
        # serializability check and shares nothing at any depth. Once per
        # episode, not per decision.
        return json.loads(json.dumps(description))

    def _observed_f0(self) -> float | None:
        for record in self._state.history.records:
            return float(record.value) if record.valid else None
        return None

    def _wall_time_remaining(self) -> float | None:
        limit = self._options.wall_time_limit_s
        if limit is None:
            return None
        return max(0.0, float(limit) - (time.monotonic() - self._started))

    def wall_deadline_passed(self) -> bool:
        """Whether the global wall budget is already spent (cooperative check)."""
        limit = self._options.wall_time_limit_s
        return limit is not None and time.monotonic() - self._started >= limit

    def model_handle(self):
        """The metered text-model handle for in-process runners, or None."""

        return PolicyModelHandle(self._meter) if self._meter is not None else None

    # ------------------------------------------------------------ gateway
    def begin_model_turn(self) -> None:
        """A runner declares: everything until the next call of this method
        was decided in ONE model reply. Activates the one-sampling-action-
        per-turn contract; reads stay unrestricted."""

        self._turn_protocol = True
        self._turn_action_executed = False

    def _deferred_action_payload(self) -> dict[str, Any]:
        self._deferred_actions += 1
        return {
            "ok": False,
            "deferred": True,
            "error": (
                "one sampling action per model turn: an earlier action in "
                "this reply already executed and changed the state this "
                "one was planned against. Re-decide with its result; "
                "nothing was spent"
            ),
        }

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if self.status is not None:
            return self._after_termination(name, arguments)
        self._tool_calls += 1
        index = self._tool_calls
        if index > self._options.task_max_tool_calls:
            self.status = 3
            return self._terminal_payload()
        if (
            self._options.wall_time_limit_s is not None
            and time.monotonic() - self._started > self._options.wall_time_limit_s
        ):
            self.status = 8
            return self._terminal_payload()

        proposal_id = (
            proposal_id_for(name, self._registry.proposal_names)
            if self._options.task_action_surface == "per_tool"
            else None
        )
        is_campaign = name in self._campaign_manuals
        raw_arguments = arguments
        arguments, schema_error = self._check_declared(name, arguments)
        if schema_error is not None:
            result = self._declared_schema_rejection(name, schema_error, raw_arguments)
        elif name == "get_state":
            result = self._charge_read_bytes({"ok": True, "data": self._compact_state()})
        elif name == "get_situation":
            result = self._charge_read_bytes({"ok": True, "data": self._situation()})
        elif name == "preview_model":
            try:
                preview = self._preview_model(arguments)
            except np.linalg.LinAlgError:
                preview = {"ok": False, "rejection_category": "precondition",
                           "error": "Model preview is numerically unavailable"}
            result = self._charge_read_bytes(preview)
        elif (is_campaign and self._turn_protocol and self._turn_action_executed
              and not _analysis_only(name, arguments)):
            result = self._deferred_action_payload()
        elif is_campaign:
            result = self._run_campaign(name, arguments)
        elif name == "execute_action":
            if self._turn_protocol and self._turn_action_executed:
                result = self._deferred_action_payload()
            else:
                result = self._execute_action(arguments)
        elif proposal_id is not None and self._turn_protocol and self._turn_action_executed:
            result = self._deferred_action_payload()
        elif proposal_id is not None:
            # Native per-tool surface: act_<tool>(params..., purpose,
            # rationale) is exactly execute_action with the wrapper fields
            # lifted to the top level. Same validation, same transaction.
            parameters = {
                key: value
                for key, value in arguments.items()
                if key not in ("purpose", "rationale")
            }
            result = self._execute_action(
                {
                    "tool": proposal_id,
                    "parameters": parameters,
                    "purpose": arguments.get("purpose", ""),
                    "rationale": arguments.get("rationale", ""),
                }
            )
        elif name == "finalize":
            self.status = 7
            self._finalize_reason = str(arguments.get("reason", ""))
            result = {
                "ok": True,
                "terminated": True,
                "status": 7,
                "f_best": self._best_value(),
            }
        else:
            result = self._serve_read(name, arguments)

        if (name == "execute_action" or proposal_id is not None or is_campaign) and result.get("ok"):
            self._controller_actions += 1

        # Trusted output boundary: every payload the gateway hands a runner
        # is plain JSON (nested proxies/tuples/numpy converted); an
        # unserializable object is an internal bug surfaced as a structured
        # error — never a silent Python repr.
        from nexteval.serialization import jsonable

        try:
            result = jsonable(result, strict=True)
        except TypeError as exc:
            result = {"ok": False, "error": f"internal serialization error: {exc}"}
        self._trace.event(
            "tool_call",
            {
                "index": index,
                "decision_id": self._state.decision_id,
                "tool": name,
                "ok": bool(result.get("ok", False)),
                "terminated": bool(result.get("terminated", False)),
                "read_bytes_total": self._read_bytes,
                "argument_shapes": argument_shapes(raw_arguments),
                # WHY a call failed, not just that it did. Without this the
                # trace could say an action was rejected but not whether the
                # cause was a provider serialization bug or the kernel
                # correctly refusing an impossible request -- two findings
                # with nothing in common. Credential-redacted; the validator's
                # wording names parameters, never their values.
                **({"error": redact_credentials(str(result.get("error", ""))),
                    "rejection_category": result.get("rejection_category")
                    or ("budget" if result.get("terminated") else "execution")}
                   if not result.get("ok", False) else {}),
            },
        )
        return result

    def _readiness(self, snapshot) -> dict[str, Any]:
        return readiness_of(snapshot)

    def _observation_policy_record(self) -> dict[str, Any]:
        """Requested and effective observation settings plus the statement id."""

        return {
            **self._options.observation_policy(),
            "statement_version": self._observation["statement_version"],
            "statement_sha256": self._observation["statement_sha256"],
        }

    def _analysis_helpers_record(self) -> dict[str, Any]:
        """``{"analysis_helpers": bool}`` under a toolset offering run_analysis,
        else empty, so a toolset without it records nothing about helpers."""

        if self._analysis_helpers is None:
            return {}
        return {"analysis_helpers": self._analysis_helpers}

    def _check_declared(
        self, name: str, arguments: Any
    ) -> tuple[dict[str, Any], str | None]:
        """Validate a control/read/memory call against its declared schema.

        Other tools pass through unchanged (they validate on their own
        paths). The same coercion setting as every other gateway
        tool applies, and a repair or a rejection is counted as a raw schema
        issue. Nothing here spends evaluations or changes the episode.
        """

        declared = self._declared_schemas.get(name)
        if declared is None:
            return arguments, None
        checked, notes, error = check_declared_arguments(
            arguments, declared, coerce=self._options.param_coercion == "lossless"
        )
        if notes or error is not None:
            self._raw_schema_issues += 1
        return checked, error

    def _declared_schema_rejection(
        self, name: str, error: str, arguments: Any, *, after_termination: bool = False
    ) -> dict[str, Any]:
        consequence = (
            "Nothing changed; the task had already ended."
            if after_termination else
            "Nothing was executed or spent and the task continues; reissue the "
            "call with only its declared parameters."
        )
        return {
            "ok": False,
            "rejection_category": "schema",
            "error": f"Invalid parameters for {name}: {error}. {consequence}",
            "tool": name,
            "schema": dict(self._declared_schemas[name]),
            "received_shapes": argument_shapes(arguments if isinstance(arguments, Mapping) else {}),
        }

    def _terminal_payload(self) -> dict[str, Any]:
        # Categorised as "budget": a ceiling ended the episode, which is not
        # a defect in the call that happened to arrive last.
        assert self.status is not None
        return {
            "ok": False,
            "terminated": True,
            "status": self.status,
            "error": STATUS_MESSAGES[self.status],
            "f_best": self._best_value(),
        }

    #: Tools the kernel still serves once a hard limit or a finalize has
    #: ended the task. Every one is read-only: none reaches the objective,
    #: the ledger, the method book or the radius. Memory writes, previews and
    #: every sampling tool are refused.
    POST_TERMINATION_READS = (
        "get_state", "get_situation", "read_history", "read_diagnostic",
        "read_manual", "read_memory",
    )
    #: How many post-termination calls are answered in full and traced. A
    #: runner that keeps calling a finished gateway -- a client that never
    #: noticed the terminal result, a retry loop in a harness -- would
    #: otherwise grow the trace and the read-byte spend without bound.
    #: Beyond the allowance every call is refused with the terminal payload
    #: and only counted.
    POST_TERMINATION_CALL_ALLOWANCE = 8

    def _after_termination(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Bounded, read-only service after the task has ended.

        A hard termination (budget, wall time, tool-call cap, invalid limit)
        or a finalize blocks every further evaluation; it does not have to
        blind the agent. Final state and history stay readable within the
        allowance, and ``finalize`` is idempotent: it is accepted again and
        changes nothing -- not the status, not the recorded reason, not the
        counters, not the incumbent. Nothing here spends budget or mutates
        method state, and nothing here re-enters the termination logic.
        """

        assert self.status is not None
        from nexteval.serialization import jsonable

        self._post_termination_calls += 1
        within = self._post_termination_calls <= self.POST_TERMINATION_CALL_ALLOWANCE
        result: dict[str, Any]
        schema_error: str | None = None
        if name == "finalize" or (name in self.POST_TERMINATION_READS and within):
            # The same declared-schema check as before termination: a
            # malformed finalize is refused, never read as the handshake.
            raw_arguments = arguments
            arguments, schema_error = self._check_declared(name, arguments)
        if schema_error is not None:
            result = {
                **self._declared_schema_rejection(
                    name, schema_error, raw_arguments, after_termination=True),
                "terminated": True,
                "status": self.status,
            }
        elif name == "finalize":
            result = {
                "ok": True,
                "terminated": True,
                "already_terminated": True,
                "status": self.status,
                "termination": STATUS_MESSAGES[self.status],
                "f_best": self._best_value(),
                "note": "the task had already ended; nothing changed and nothing was spent",
            }
        elif name in self.POST_TERMINATION_READS and within:
            try:
                if name == "get_state":
                    result = self._charge_read_bytes(
                        {"ok": True, "data": self._compact_state()})
                elif name == "get_situation":
                    result = self._charge_read_bytes(
                        {"ok": True, "data": self._situation()})
                else:
                    result = dict(self._serve_read(name, arguments))
            except Exception as exc:  # e.g. no finite incumbent to describe
                result = {"ok": False, "error": f"read unavailable after termination: {exc}"}
            result["terminated"] = True
            result["status"] = self.status
        else:
            self._post_termination_rejected += 1
            result = {
                **self._terminal_payload(),
                "rejection_category": "terminated",
                "error": (
                    f"episode terminated: {STATUS_MESSAGES[self.status]}"
                    + ("" if name in self.POST_TERMINATION_READS or name == "finalize"
                       else "; only read-only tools and an idempotent finalize are "
                            "served after termination")
                    + ("" if within else
                       f"; the post-termination allowance of "
                       f"{self.POST_TERMINATION_CALL_ALLOWANCE} calls is spent")
                ),
            }
        try:
            result = jsonable(result, strict=True)
        except TypeError as exc:
            result = {"ok": False, "error": f"internal serialization error: {exc}"}
        if within:
            self._trace.event(
                "tool_call",
                {
                    "index": None,
                    "decision_id": self._state.decision_id,
                    "tool": name,
                    "ok": bool(result.get("ok", False)),
                    "terminated": True,
                    "after_termination": self._post_termination_calls,
                    "read_bytes_total": self._read_bytes,
                    "argument_shapes": argument_shapes(arguments),
                    **({"error": redact_credentials(str(result.get("error", ""))),
                        "rejection_category": result.get("rejection_category") or "terminated"}
                       if not result.get("ok", False) else {}),
                },
            )
        return result

    def _best_value(self) -> float | None:
        _, value = _best_or_none(self._state.history)
        return value

    def _compact_state(self) -> dict[str, Any]:
        snapshot = self._current_snapshot()
        return {
            "dimension": snapshot.dimension,
            "evaluations_used": snapshot.nfev,
            "evaluation_ceiling": snapshot.maxfev,
            "remaining_objective_evaluations": snapshot.remaining,
            "f_best": snapshot.f_best,
            "x_best": np.asarray(snapshot.x_best, dtype=float).tolist(),
            "search_scale": snapshot.radius,
            "at_resolution_floor": bool(snapshot.radius <= self._options.rhoend),
            "actions_executed": self._state.decision_id,
            **({"readiness": self._readiness(snapshot)}
               if self._options.include_tool_readiness else {}),
            "tool_calls_used": self._tool_calls,
            "read_bytes_used": self._read_bytes,
            "limits": {
                "max_tool_calls": self._options.task_max_tool_calls,
                "max_read_result_bytes": self._options.read_result_limit(),
                "wall_time_limit_s": self._options.wall_time_limit_s,
            },
        }

    @property
    def _read_bytes(self) -> int:
        # The wire name says bytes; these are serialized characters, not UTF-8 bytes.
        return self._session.chars_used + self._state_read_bytes

    def _charge_read_bytes(self, result: dict[str, Any]) -> dict[str, Any]:
        from nexteval.serialization import jsonable

        # Plain JSON before metering: frozen proxies, tuples and numpy
        # scalars inside a diagnostic payload are converted before measuring
        # serialized characters. The old wire fields retain their byte names.
        result = jsonable(result)
        size = len(json.dumps(result, ensure_ascii=False))
        limit = self._options.read_result_limit()
        if self._read_bytes + size > limit:
            return {
                "ok": False,
                "error": (
                    f"read-result byte budget exhausted "
                    f"({self._read_bytes}/{limit}); "
                    "acting (execute_action/finalize) remains available"
                ),
            }
        self._state_read_bytes += size
        return result

    def _serve_read(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        snapshot = self._current_snapshot()
        # The session's observation-tool list follows the live snapshot.
        self._session.set_observation_tools(snapshot.diagnostic_names())
        self._session.begin_turn(self._tool_calls)
        self._session.begin_decision(self._state.decision_id + 1)
        request = task_read_request_for(
            ModelToolCall(id=str(self._tool_calls), name=name, arguments=arguments)
        )
        # An unrecognised name reaches here as an "unknown_tool:" request (or
        # None) and gets one actionable answer.
        unknown_kind = (isinstance(request, dict)
                        and str(request.get("kind", "")).startswith("unknown_tool:"))
        if request is None or unknown_kind:
            # The name is neither a gateway tool nor a session read. Serving
            # an empty request here would answer "unknown read kind ''" --
            # charged, but saying nothing about what was actually wrong.
            self._session.begin_turn(self._tool_calls)
            known = [manual.tool_id for manual in TASK_TOOLS] + list(self._campaign_manuals)
            return {
                "ok": False,
                "rejection_category": "unknown_tool",
                "error": unknown_id_message("tool", name, known),
                "known_tools": known,
            }
        # The session meters these results itself (attempts + chars); its
        # char budget IS the episode read-byte budget for session reads.
        result = dict(self._session.serve(request))
        self._emit_new_session_records()
        return result

    def _emit_new_session_records(self) -> None:
        records = self._session.log
        for record in records[self._emitted_session_records:]:
            self._trace.event(
                "tool_read",
                {"decision_id": self._state.decision_id, **record.to_dict()},
            )
        self._emitted_session_records = len(records)

    # ------------------------------------------------------------ actions
    #: Why a tool call was refused. Emitted at the site that KNOWS the cause
    #: rather than inferred later from the message, because the message is
    #: prose and a downstream regex over it is a guess. A schema failure is a
    #: provider or agent contract bug; a precondition failure is the kernel
    #: correctly refusing an impossible request; they are different findings
    #: and a trace that cannot tell them apart is not diagnostic.
    REJECTION_CATEGORIES = (
        "schema",        # arguments did not satisfy the tool's schema
        "precondition",  # tool cannot run in this state (e.g. no local model)
        "budget",        # a ceiling was reached
        "unknown_tool",  # the name is not a tool on this surface
        "execution",     # the tool ran and failed
    )

    def _invalid_action_payload(
        self,
        arguments: Mapping[str, Any],
        error: str,
        coercions: tuple[str, ...],
        category: str = "schema",
    ) -> dict[str, Any]:
        """Structured rejection with enough context to self-repair.

        A bare error string invites schema ping-pong (repeated invalid calls
        with the same type mistake), so the
        rejection carries the named tool's exact schema and a known-good
        example. Nothing is spent and nothing mutates.
        """

        payload: dict[str, Any] = {"ok": False, "error": error}
        payload["rejection_category"] = category
        if coercions:
            # Never hidden: a repaired call is still a provider contract
            # failure, and the agent is told what was changed on its behalf.
            payload["coercions_applied"] = list(coercions)
        tool = arguments.get("tool") if isinstance(arguments, Mapping) else None
        if isinstance(tool, str) and tool in self._schemas:
            payload["schema"] = dict(self._schemas[tool])
            manual = self._registry.manuals().get(tool)
            example = None
            good = tuple(getattr(manual, "good_examples", ()) or ())
            defaults = getattr(manual, "defaults", None)
            if good:
                example = dict(good[0].parameters)
            elif callable(defaults):
                example = defaults()
            if example is not None:
                payload["valid_example"] = example
            preconditions = tuple(getattr(manual, "preconditions", ()) or ())
            if preconditions:
                payload["preconditions"] = list(preconditions)
        else:
            payload["known_tools"] = list(self._registry.proposal_names)
        return payload

    def _execute_action(
        self, arguments: dict[str, Any], *, source: str = "task-agent"
    ) -> dict[str, Any]:
        coercions: tuple[str, ...] = ()
        try:
            action = Action.from_mapping(arguments)
            schema = self._schemas.get(action.tool)
            if self._options.param_coercion == "lossless" and schema is not None:
                normalized, coercions = normalize_parameters(
                    action.parameters, schema
                )
                if coercions:
                    action = Action(
                        tool=action.tool,
                        parameters=normalized,
                        rationale=action.rationale,
                        batch_size=action.batch_size,
                        purpose=action.purpose,
                    )
            action = _fold_batch_size(action, self._registry)
            validation = validate_action(
                action, self._registry.proposal_names, self._schemas
            )
            if not validation.valid:
                raise ValueError(validation.error or "invalid action")
        except ValueError as error:
            self._counters.invalid_actions += 1
            self._raw_schema_issues += 1
            return self._invalid_action_payload(
                arguments, str(error), coercions, category="schema")
        if coercions:
            # Repaired, hence executable — but the arguments as received
            # violated the contract, and the reliability gate counts that.
            self._raw_schema_issues += 1

        self._state.decision_id += 1
        self._state.agent_calls += 1
        snapshot_before = self._current_snapshot()
        rng = np.random.default_rng(
            np.random.SeedSequence(
                entropy=self._options.seed, spawn_key=(self._state.decision_id, 4)
            )
        )
        try:
            batch = self._registry.propose_batch(
                action.tool, snapshot_before, action.parameters, rng
            )
            points = _validate_batch(
                batch.candidates,
                self._state,
                self._options,
                self._registry.max_batch(action.tool),
            )
        except Exception as exc:
            self._counters.invalid_actions += 1
            self._state.decision_id -= 1
            self._state.agent_calls -= 1
            # A tool that refuses because the STATE is wrong (no fitted model,
            # geometry not yet informative) is a precondition, not a schema
            # failure. ValueError from propose_batch is how tools signal that.
            category = "precondition" if isinstance(exc, ValueError) else "execution"
            return self._invalid_action_payload(
                {"tool": action.tool}, f"{type(exc).__name__}: {exc}", coercions,
                category=category,
            )

        resolved = ResolvedDecision(
            decided_by=source,
            fallback_kind=None,
            action=action,
            points=points,
            annotations=dict(batch.annotations),
            errors=(),
            resolved_parameters=self._registry.resolve_parameters(
                action.tool, action.parameters
            ),
        )
        applied = self._apply_resolved(resolved, snapshot_before, source=source,
                                       coercions=coercions, remeasure_nonfinite=True)

        # Tool annotations are PREFLIGHT statements (they cannot know about
        # budget truncation or invalid values); the kernel's realized
        # poll_sweep summary below is the recorded truth, so the internal
        # sweep plumbing and any preflight spanning claim never reach the
        # agent as fact.
        annotations = {
            key: value
            for key, value in batch.annotations.items()
            if key not in ("sweep", "positive_spanning")
        }
        result = {
            "ok": True,
            "evaluations": [dict(record) for record in applied.evaluations],
            "annotations": annotations,
            "improved": applied.improved,
            "ratio": applied.ratio,
            "f_best": self._best_value(),
            "remaining_objective_evaluations": int(self._state.budget.remaining),
            "search_scale": {
                "old": applied.radius_update.old,
                "new": applied.radius_update.new,
                "reason": applied.radius_update.reason,
            },
            "truncated_from": (
                applied.requested if applied.evaluated < applied.requested else None
            ),
        }
        if applied.scale_progress is not None:
            # Accumulated kernel-owned scale state after this decision.
            # Reported so a long run at one scale is observable; the
            # kernel neither recommends nor constrains what to do about it.
            result["scale_progress"] = dict(applied.scale_progress)
        if applied.realized_step is not None:
            # Kernel-realized PHYSICAL account of the move: length
            # parameters multiply the current radius, and that radius
            # moves with success and failure, so the same multiplier is
            # not the same physical step twice.
            result["realized_step"] = dict(applied.realized_step)
        if coercions:
            # Truthful mirror of the trace record: the agent sees exactly
            # which of its raw arguments the gateway repaired.
            result["coercions_applied"] = list(coercions)
        if applied.poll_sweep is not None:
            # Kernel-computed REALIZED sweep state: valid coverage,
            # completion, and whether a positive-spanning no-descent claim
            # is actually justified.
            result["poll_sweep"] = dict(applied.poll_sweep)

        status = self._natural_status(applied.ftarget_hit)
        if status is not None:
            self.status = status
            result["terminated"] = True
            result["status"] = status
            result["termination"] = STATUS_MESSAGES[status]
        return result

    def _apply_resolved(
        self,
        resolved: ResolvedDecision,
        snapshot_before: Any,
        *,
        source: str,
        coercions: tuple[str, ...] = (),
        remeasure_nonfinite: bool = False,
    ) -> Any:
        """The single settle path for agent actions AND campaign steps.

        Single-step actions re-measure a fresh non-finite value once
        (``remeasure_nonfinite``); campaign steps do not, because each method
        handles its own invalid values (the trust region re-measures them on
        the same evidence rule).
        """

        self._counters.record_source(source)
        self._trace.event(
            "decision",
            {
                "decision_id": self._state.decision_id,
                "decided_by": source,
                "action": resolved.action.to_dict(),
                "errors": [],
                "coercions": list(coercions),
                "annotations": dict(resolved.annotations),
                "batch_requested": len(resolved.points),
                "execution": "task-agent",
                "tool_call_index": self._tool_calls,
                "campaign": dict(resolved.campaign) if resolved.campaign else None,
            },
        )
        self._turn_action_executed = True
        applied = apply_resolved_decision(
            state=self._state,
            snapshot=snapshot_before,
            resolved=resolved,
            transaction=self._transaction,
            budget=self._state.budget,
            counters=self._counters,
            trust_region=self._trust_region,
            radius_policy=self._radius_policy,
            decision_memory=self._decision_memory,
            trace=self._trace,
            options=self._options,
            deadline=(
                None if self._options.wall_time_limit_s is None
                else self._started + float(self._options.wall_time_limit_s)
            ),
            remeasure_nonfinite=remeasure_nonfinite,
        )
        self._invalidate_snapshot()
        return applied

    # ------------------------------------------------------------ campaigns
    def _campaign_error(self, kind: str, error: str, *, category: str,
                        coercions: tuple[str, ...] = (), received: Any = None) -> dict[str, Any]:
        manual = self._campaign_manuals[kind]
        payload: dict[str, Any] = {"ok": False, "error": error, "rejection_category": category,
                                   "campaign": kind, "schema": dict(self._campaign_schemas[kind])}
        if coercions:
            payload["coercions_applied"] = list(coercions)
        if received is not None:
            payload["received_shapes"] = argument_shapes(received)
        if manual.good_examples:
            payload["valid_example"] = dict(manual.good_examples[0].parameters)
        if manual.preconditions:
            payload["preconditions"] = list(manual.preconditions)
        self._counters.invalid_actions += 1
        if category == "schema":
            self._raw_schema_issues += 1
        return payload

    def _campaign_cap(self, kind: str, params: Mapping[str, Any]) -> int:
        n = self._state.dimension
        requested = params.get("max_evaluations")
        if requested is None:
            requested = {
                "run_poll_sweep": 4 * n,
                "run_coordinate_search": 2 * n,
                "run_geometry_rebuild": parameter_count("quadratic", n),
                "newton_jump": 1,
            }.get(kind, 20)
        cap = int(requested)
        if self._options.max_evals_per_method_call is not None:
            cap = min(cap, int(self._options.max_evals_per_method_call))
        return max(0, min(cap, int(self._state.budget.remaining)))

    def _run_campaign(self, kind: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        """Run a bounded method and save its observed continuation state.

        Deadline stops retain that state; resolution restarts explicitly
        discard the interrupted method's pending continuation below.
        """
        raw = {k: v for k, v in dict(arguments).items() if k not in ("purpose", "rationale")}
        schema = self._campaign_schemas[kind]
        coercions: tuple[str, ...] = ()
        parameters = raw
        if self._options.param_coercion == "lossless":
            parameters, coercions = normalize_parameters(raw, schema)
        from nexteval.agent.action_schema import validate_parameters

        error = validate_parameters(parameters, schema)
        if error is not None:
            return self._campaign_error(kind, f"Invalid parameters for {kind}: {error}",
                                        category="schema", coercions=coercions, received=raw)
        if coercions:
            self._raw_schema_issues += 1
        manual = self._campaign_manuals[kind]
        resolved_params = resolve_parameters_from_manual(manual, parameters)
        for key in ("direction_vector",):
            if key in parameters:
                resolved_params[key] = list(parameters[key])
        campaign_id = self._book.campaigns + 1
        context = MethodContext(
            dimension=int(self._state.dimension),
            rhoend=float(self._options.rhoend),
            initial_radius=float(self._state.initial_radius),
            max_step_multiplier=float(self._options.max_step_multiplier),
            rng=np.random.default_rng(
                np.random.SeedSequence(entropy=self._options.seed, spawn_key=(campaign_id, 6))
            ),
            analysis_helpers=bool(self._options.analysis_helpers),
            analysis_block_scipy=bool(self._options.analysis_block_scipy),
        )
        snapshot = self._current_snapshot()
        if self._state.radius <= self._options.rhoend:
            # Validate startup against a proposed scale without committing it:
            # missing model/direction preconditions must leave state untouched.
            snapshot = _build_snapshot(
                replace(self._state, radius=float(self._state.initial_radius)),
                self._registry, self._trust_region.to_dict(self._radius_policy),
                self._decision_memory.view(), self._book.view(),
                evaluation_cache=self._evaluation_cache,
            )
        try:
            method = build_method(kind, resolved_params, context)
            method.start(snapshot, self._book)
        except MethodError as exc:
            return self._campaign_error(kind, str(exc), category="precondition",
                                        coercions=coercions)
        except Exception as exc:  # a kernel method bug is an execution error
            return self._campaign_error(kind, f"{type(exc).__name__}: {exc}",
                                        category="execution", coercions=coercions)
        # An exact continuation keeps the paused campaign's own scale: the
        # unsplit campaign would not have left the floor in mid-run.
        escaped_scale = (False if getattr(method, "exact_resume", False) or method.holds_scale
                         else self._escape_radius_floor(campaign_id))
        self._book.next_campaign_id()
        cap = self._campaign_cap(kind, resolved_params)
        rationale = str(arguments.get("rationale", "") or "")
        purpose = str(arguments.get("purpose", "") or "")
        f_before = self._best_value()
        spent = 0
        stop: MethodStop | None = None
        index = 0
        rejected: str | None = None
        idle = 0  # consecutive steps that spent no fresh evaluation (cache hits)
        while spent < cap and self.status is None:
            if (self._options.wall_time_limit_s is not None
                    and time.monotonic() - self._started >= self._options.wall_time_limit_s):
                self.status = 8
                stop = MethodStop("wall_time_limit", {})
                break
            if idle >= 3:
                # A method re-proposing cached points cannot progress; ending
                # the campaign here is what keeps a loop from spending the
                # tool-call and wall-clock budgets on nothing.
                stop = MethodStop("no_progress", {"idle_steps": idle})
                break
            snapshot = self._current_snapshot()
            try:
                step = method.next(snapshot)
            except Exception as exc:
                stop = MethodStop("method_error", {"error": f"{type(exc).__name__}: {exc}"})
                break
            if isinstance(step, MethodStop):
                stop = step
                break
            # Only the method knows whether its own working scale is spent.
            # The shared reference may be at rhoend while an explicit length
            # or the family's saved radius still defines a useful next step.
            try:
                points = _validate_batch(tuple(step.points), self._state, self._options, 1)
            except Exception as exc:
                rejected = f"{type(exc).__name__}: {exc}"
                stop = MethodStop("kernel_rejected_point", {"error": rejected})
                break
            if (self._options.wall_time_limit_s is not None
                    and time.monotonic() - self._started >= self._options.wall_time_limit_s):
                self.status = 8
                stop = MethodStop("wall_time_limit", {})
                break
            index += 1
            self._state.decision_id += 1
            self._state.agent_calls += 1
            action = Action(
                tool=kind,
                parameters={**resolved_params, "step": step.label},
                rationale=rationale,
                purpose=purpose,
            )
            resolved = ResolvedDecision(
                decided_by="task-agent",
                fallback_kind=None,
                action=action,
                points=points,
                annotations=dict(step.note),
                errors=(),
                resolved_parameters=dict(resolved_params),
                kernel_prediction=step.predicted_reduction,
                kernel_model_certified=bool(step.model_certified),
                radius_rule=step.radius_rule,
                campaign={"id": campaign_id, "kind": kind, "step": index, "label": step.label},
            )
            applied = self._apply_resolved(resolved, snapshot, source="task-agent",
                                           coercions=coercions if index == 1 else ())
            fresh = len(applied.produced_eval_ids)
            spent += fresh
            idle = idle + 1 if fresh == 0 else 0
            method.observe(step, applied, self._current_snapshot())
            epoch_before = self._restart_epoch
            status = self._natural_status(applied.ftarget_hit)
            restarted = self._restart_epoch != epoch_before
            if status is not None:
                self.status = status
                break
            if restarted:
                # The resolution this method was working at has been
                # abandoned; planning another step from its state would
                # spend evaluations at a resolution the run just left.
                stop = MethodStop("rhoend_restart",
                                  {"restart_index": self._restarts_used})
                break
        if stop is None:
            stop = MethodStop("evaluation_cap" if spent >= cap else "episode_terminated",
                              {"cap": cap})
        # A pause (the cap) can be continued exactly; any other end cannot.
        method.ended_by = stop.reason
        if stop is not None and stop.reason == "rhoend_restart":
            # The restart already dropped the trust region's entry.
            # Finishing against a scratch book keeps the ACTIVE method
            # from writing its state back: for the trust region that state
            # IS the abandoned resolution, and for any other family this
            # campaign's new state is discarded while whatever that family
            # had recorded earlier is left as it was. Widening that to
            # other families would need its own evidence.
            summary = method.finish(MethodBook(), self._current_snapshot())
        else:
            summary = method.finish(self._book, self._current_snapshot())
        f_after = self._best_value()
        steps = list(method.steps)
        if len(steps) > 60:
            steps = steps[:20] + [{"label": "elided", "count": len(steps) - 40}] + steps[-40:]
        record = {
            "campaign_id": campaign_id,
            "kind": kind,
            "parameters": dict(resolved_params),
            "evaluations": int(spent),
            "cap": int(cap),
            "f_best_before": f_before,
            "f_best_after": f_after,
            "improvement": (None if f_before is None or f_after is None
                            else float(f_before - f_after)),
            "stop_reason": stop.reason,
            "stop_note": dict(stop.note),
            "summary": summary,
        }
        self._campaign_log.append(record)
        self._trace.event("campaign", {**record, "steps": [dict(item) for item in method.steps],
                                        "decision_id": self._state.decision_id,
                                        **_continuation_receipt(method)})
        family = build_method.__globals__["METHODS"][kind].family
        result = {
            "ok": True,
            **record,
            "steps": steps,
            "continuation": (self._book.view().get(family) or None),
            "remaining_objective_evaluations": int(self._state.budget.remaining),
            "search_scale": float(self._state.radius),
            # Reported on every campaign, whatever its stop reason: a campaign
            # can leave the scale at the floor while ending for its cap.
            "at_resolution_floor": bool(self._state.radius <= self._options.rhoend),
        }
        if escaped_scale:
            result["scale_reference_escaped"] = {
                "from": "resolution_floor",
                "to": float(self._state.initial_radius),
                "note": "the kernel scale was at rhoend when this campaign started; "
                        "its scale reference was the initial radius",
            }
        if coercions:
            result["coercions_applied"] = list(coercions)
        if self.status is not None:
            result["terminated"] = True
            result["status"] = self.status
            result["termination"] = STATUS_MESSAGES[self.status]
        return result

    def _escape_radius_floor(self, campaign_id: int) -> bool:
        """Give a campaign that starts at the kernel radius floor a usable scale.

        Every method derives its working scale from the kernel radius unless
        its family saved its own (a method-book entry, which is left exactly
        as it is). At ``rhoend`` that reference carries no information -- it
        is the scale the LAST method exhausted -- so a newly chosen method
        would begin with a collapsed step and stop at once, having learned
        nothing. The reference becomes the initial radius, the same one a
        resolution restart uses; the change is traced as a transition, spends
        nothing, and only happens because the agent started a campaign. The
        agent's own scale parameters (``length``, ``radius_factor``,
        ``initial_step``) still multiply it.
        """

        if self._state.radius > self._options.rhoend:
            return False
        previous = float(self._state.radius)
        self._state.radius = float(self._state.initial_radius)
        self._trace.event(
            "transition",
            {
                "decision_id": self._state.decision_id,
                "radius": {
                    "old": previous,
                    "new": float(self._state.radius),
                    "reason": "radius_floor_escape",
                    "geometry_move": False,
                    "ratio": None,
                },
                "campaign": {"id": campaign_id},
                "remaining_evaluations": self._state.budget.remaining,
            },
        )
        self._invalidate_snapshot()
        return True

    # ------------------------------------------------------------ strategist reads
    def _progress_block(self, snapshot) -> dict[str, Any]:
        values = [float(view.value) for view in snapshot.history.valid(unique=False)]
        best_series: list[float] = []
        best = float("inf")
        last_improvement = 0
        improvements = 0
        for index, value in enumerate(values):
            if value < best:
                best = value
                last_improvement = index
                improvements += 1
            best_series.append(best)
        count = len(best_series)

        def gain(k: int) -> dict[str, Any] | None:
            if count <= k:
                return None
            earlier, now = best_series[-1 - k], best_series[-1]
            return {"absolute": float(earlier - now),
                    "relative": float((earlier - now) / max(abs(now), 1e-300))}

        window = 10
        if count > window:
            indices = np.linspace(0, count - 1, window).round().astype(int)
            trajectory = [float(best_series[i]) for i in indices]
        else:
            trajectory = [float(v) for v in best_series]
        return {
            "valid_evaluations": count,
            "improvements": improvements,
            "evaluations_since_improvement": max(0, count - 1 - last_improvement),
            "gain_last_10": gain(10),
            "gain_last_25": gain(25),
            "best_trajectory": trajectory,
        }

    def _readiness_block(self, snapshot) -> dict[str, Any]:
        out: dict[str, Any] = {}
        n = snapshot.dimension
        try:
            model, source = curvature_model(snapshot, self._book)
        except np.linalg.LinAlgError:
            model, source = None, {"reason": "curvature analysis is numerically unavailable"}
        previous_jump = self._book.get("newton") or {}
        repeated_jump = (
            not previous_jump.get("improved", True)
            and previous_jump.get("from_eval_id") == int(snapshot.history.best().eval_id)
            and previous_jump.get("sample_count") == snapshot.numerics.distinct_count()
        )
        for kind in self._campaign_manuals:
            if kind == "newton_jump":
                if model is None:
                    out[kind] = {"ok": False, "reason": source.get("reason")}
                elif repeated_jump:
                    out[kind] = {"ok": False,
                                 "reason": "a jump from this incumbent already failed with the "
                                           "same sample; add information first"}
                else:
                    try:
                        positive = bool(newton_step(model.gradient, model.hessian)["positive_definite"])
                    except np.linalg.LinAlgError:
                        out[kind] = {"ok": False, "reason": "Newton analysis is numerically unavailable"}
                        continue
                    consistent = source.get("consistent")
                    out[kind] = {"ok": positive,
                                 "reason": None if positive else "quadratic model is not positive definite",
                                 "model_source": source.get("source"),
                                 "consistent": consistent,
                                 "note": (
                                     "the whole sample is consistent with this quadratic: the jump "
                                     "is expected to land near its predicted value"
                                     if consistent else
                                     "the sample is NOT consistent with one quadratic: a jump is a "
                                     "one-evaluation gamble on an extrapolation"
                                 ) if positive else None}
            elif kind == "run_line_search":
                out[kind] = {"ok": model is not None or True,
                             "valley_axis_and_model_descent": model is not None,
                             "reason": None if model is not None else source.get("reason"),
                             "last_successful_step": bool(snapshot.history.valid(unique=False)) and any(
                                 True for _ in [0]) and self._has_improving_step(snapshot)}
            else:
                out[kind] = {"ok": True}
        try:
            micro = readiness_of(snapshot)
        except Exception:  # pragma: no cover - defensive
            micro = {}
        out["execute_action"] = micro
        out["dimension"] = n
        return out

    def _has_improving_step(self, snapshot) -> bool:
        best = float("inf")
        seen = 0
        for view in snapshot.history.records():
            if not view.valid:
                continue
            if float(view.value) < best:
                best = float(view.value)
                seen += 1
        return seen >= 2

    def _situation(self) -> dict[str, Any]:
        snapshot = self._current_snapshot()
        n = snapshot.dimension
        best = snapshot.history.best()
        distinct = snapshot.numerics.distinct_count()
        model_block: dict[str, Any] = {
            "distinct_points": int(distinct),
            "points_needed": {"linear": n + 1, "mfn_quadratic": n + 1,
                              "quadratic": parameter_count("quadratic", n)},
        }
        p_quadratic = parameter_count("quadratic", n)
        missing = max(0, p_quadratic + 1 - int(distinct))
        # The whole-sample quadratic test (`structure`) needs p+1 distinct
        # points. Whether the budget can still reach that count is a fact
        # about the ledger, reported so the strategist need not compute it.
        model_block["quadratic_check"] = {
            "points_needed": p_quadratic + 1,
            "distinct_points": int(distinct),
            "missing_points": missing,
            "reachable_within_budget": bool(missing <= int(snapshot.remaining)),
        }
        try:
            mfn, source = curvature_model(snapshot, self._book, prefer="mfn_quadratic")
            if mfn is not None:
                hessian = 0.5 * mfn.hessian + 0.5 * mfn.hessian.T
                eigenvalues = np.linalg.eigvalsh(hessian)
                if not np.all(np.isfinite(eigenvalues)):
                    raise np.linalg.LinAlgError("nonfinite model spectrum")
        except np.linalg.LinAlgError:
            mfn, source = None, {"reason": "MFN analysis is numerically unavailable"}
        if mfn is not None:
            model_block["mfn_quadratic"] = {
                "usable": True, "sample_count": source.get("sample_count"),
                "carried_hessian": source.get("carried_hessian"),
                "condition": source.get("condition"),
                "gradient_norm": float(np.linalg.norm(mfn.gradient)),
                "hessian_eigenvalue_min": float(eigenvalues[0]),
                "hessian_eigenvalue_max": float(eigenvalues[-1]),
                "positive_definite": bool(eigenvalues[0] > 0.0),
            }
            if eigenvalues[0] > 0.0:
                try:
                    step = -np.linalg.solve(hessian, mfn.gradient)
                    model_block["mfn_quadratic"].update({
                        "anisotropy": float(eigenvalues[-1] / eigenvalues[0]),
                        "newton_distance_over_radius": float(
                            np.linalg.norm(step) / max(float(snapshot.radius), 1e-300)),
                        "newton_predicted_value": float(mfn.value(np.asarray(snapshot.x_best) + step)),
                    })
                except np.linalg.LinAlgError:
                    model_block["mfn_quadratic"]["newton_analysis"] = "numerically unavailable"
        else:
            model_block["mfn_quadratic"] = {"usable": False, "reason": source.get("reason")}
        if "structure" in snapshot.diagnostic_names():
            try:
                model_block["structure"] = dict(snapshot.diagnostics.get("structure"))
            except np.linalg.LinAlgError:
                model_block["structure"] = {"available": False,
                                            "reason": "structure analysis is numerically unavailable"}
        # Value landscape: how the sampled values spread around the best one.
        # A max/median deviation ratio beyond the extreme threshold is the
        # observable signature of a barrier or wall inside the sampled region
        # (values a quadratic cannot reconcile); the trust-region campaign
        # then guards its geometry placements and evicts the extreme points,
        # and reports both in its summary. Facts about the ledger only.
        sample_values = np.asarray(
            [float(view.value) for view in snapshot.history.valid(unique=True)], dtype=float)
        spread = _robust_deviation_scale(sample_values)
        if spread > 0.0:
            deviations = sample_values - float(np.min(sample_values))
            model_block["value_landscape"] = {
                "median_deviation_from_best": float(spread),
                "max_over_median_deviation": float(np.max(deviations) / spread),
                "extreme_threshold": EXTREME_DEVIATION_FACTOR,
                "extreme_points": int(np.sum(deviations > EXTREME_DEVIATION_FACTOR * spread)),
            }
        recent = [
            {"decision_id": r.get("decision_id"), "tool": r.get("tool"),
             "ratio": r.get("ratio"), "improved": r.get("improved")}
            for r in (self._decision_memory.view().get("recent") or [])
            if r.get("ratio") is not None
        ][-6:]
        model_block["recent_ratios"] = recent
        campaigns = []
        for c in self._campaign_log[-8:]:
            item = {k: c.get(k) for k in ("campaign_id", "kind", "evaluations", "f_best_before",
                                          "f_best_after", "improvement", "stop_reason")}
            # The compact decision history: what was asked, what came of it.
            params = c.get("parameters") or {}
            item["parameters"] = {k: params[k] for k in ("max_evaluations", "continuation",
                                                          "direction", "basis", "length",
                                                          "radius_factor", "radius_reference",
                                                          "npt", "model") if k in params}
            summary = c.get("summary") or {}
            for key in ("phase", "rho_reductions", "jumps", "improvements", "best_step"):
                if key in summary:
                    item[key] = summary[key]
            for key in ("guarded_placements", "extreme_evictions", "invalid_evaluations"):
                if summary.get(key):
                    item[key] = summary[key]
            campaigns.append(item)
        return {
            "budget": {
                "used": int(snapshot.nfev), "ceiling": int(snapshot.maxfev),
                "remaining": int(snapshot.remaining),
                "fraction_used": float(snapshot.nfev / snapshot.maxfev) if snapshot.maxfev else 0.0,
                "campaign_max_evals": self._options.max_evals_per_method_call,
                "invalid_calls_so_far": int(self._counters.invalid_actions),
                # Objective calls that returned a non-finite value. They spend
                # budget, count toward the run's invalid-evaluation limit, and
                # mark a region the objective cannot be sampled in; campaigns
                # back their placements off such regions on their own.
                "invalid_objective_evaluations": int(self._state.invalid_evaluations),
            },
            "incumbent": {
                "f_best": float(best.value), "eval_id": int(best.eval_id),
                "x_best": (np.asarray(snapshot.x_best, dtype=float).tolist() if n <= 12 else None),
            },
            "progress": self._progress_block(snapshot),
            "scale": {
                "radius": float(snapshot.radius), "initial_radius": float(snapshot.initial_radius),
                "rhoend": float(self._options.rhoend),
                # A floor is where the last method stopped, not where the task
                # ends: the strategist decides what runs next.
                "at_resolution_floor": bool(snapshot.radius <= self._options.rhoend),
                "method_book": dict(self._book.view()),
            },
            "model": model_block,
            "campaigns": campaigns,
            "readiness": self._readiness_block(snapshot),
        }

    def _preview_model(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        schema = dict(PREVIEW_MODEL.input_schema)
        raw = dict(arguments)
        parameters, coercions = normalize_parameters(raw, schema) if (
            self._options.param_coercion == "lossless") else (raw, ())
        from nexteval.agent.action_schema import validate_parameters

        error = validate_parameters(parameters, schema)
        if error is not None:
            return {"ok": False, "rejection_category": "schema",
                    "error": f"Invalid parameters for preview_model: {error}",
                    "schema": schema, "received_shapes": argument_shapes(raw)}
        snapshot = self._current_snapshot()
        n = snapshot.dimension
        model_class = str(parameters.get("model", "auto"))
        fraction = float(parameters.get("radius_fraction", 1.0))
        offset = parameters.get("query_offset")
        if offset is not None and len(offset) != n:
            return {"ok": False, "rejection_category": "schema",
                    "error": f"query_offset must have {n} components, got {len(offset)}"}
        payload: dict[str, Any] = {"ok": True, "model_requested": model_class,
                                   "radius": float(snapshot.radius)}
        if model_class == "mfn_quadratic":
            method = TrustRegionMethod({"continuation": "auto"}, MethodContext(
                dimension=n, rhoend=float(self._options.rhoend),
                initial_radius=float(self._state.initial_radius),
                max_step_multiplier=float(self._options.max_step_multiplier),
                rng=np.random.default_rng(0)))
            try:
                method.start(snapshot, self._book)
                preview = method.preview(snapshot)
            except MethodError as exc:
                return {"ok": False, "rejection_category": "precondition", "error": str(exc)}
            payload["trust_region_campaign_preview"] = preview
            model = method._last_model
            payload["model"] = None if model is None else {
                "class": "mfn_quadratic", "points_used": len(method.y_ids),
                "usable": model is not None, "delta": preview.get("delta"),
                "rho": preview.get("rho"), **(model.to_dict() if model is not None else {})}
        else:
            fit = snapshot.model_fit(model_class, sample="minimal")
            report = fit.to_dict()
            model = fit.model if fit.usable else None
            payload["model"] = {"class": report.get("model_class"), "usable": bool(fit.usable),
                                "points_used": fit.points_used, "condition": report.get("condition"),
                                "determined": report.get("determined"),
                                "loo_rmse": report.get("loo_rmse"),
                                "geometry_adequate": bool(fit.certified)}
            if model is not None:
                payload["model"].update({k: v for k, v in model.to_dict().items()
                                         if k != "model_class"})
                delta = fraction * float(snapshot.radius)
                step = trust_region_step(model.gradient, model.hessian, delta)
                payload["trust_region_step"] = {
                    "point": (np.asarray(snapshot.x_best) + step).tolist() if n <= 12 else None,
                    "step_norm": float(np.linalg.norm(step)),
                    "predicted_reduction": float(model.predicted_reduction(step)),
                    "cap": delta,
                }
        if model_class in {"auto", "quadratic", "mfn_quadratic"}:
            # Use the action's own preparation, including sample selection,
            # regularisation, guard clipping and repeat-failure refusal.
            # Recreate the next campaign's stream without advancing its id
            # or sharing mutable RNG state with an executing method.
            jump = NewtonJumpMethod({"model": model_class, "max_evaluations": 1}, MethodContext(
                dimension=n, rhoend=float(self._options.rhoend),
                initial_radius=float(self._state.initial_radius),
                max_step_multiplier=float(self._options.max_step_multiplier),
                rng=np.random.default_rng(np.random.SeedSequence(
                    entropy=self._options.seed, spawn_key=(self._book.campaigns + 1, 6)))))
            try:
                jump.start(snapshot, self._book)
                payload["newton"] = {
                    "available": True, "positive_definite": True,
                    "model_requested": model_class, "model_source": dict(jump.source),
                    "point": (np.asarray(snapshot.x_best) + jump.step).tolist() if n <= 12 else None,
                    "distance_over_radius": float(np.linalg.norm(jump.step) / max(snapshot.radius, 1e-300)),
                    "predicted_value": jump.predicted,
                    "regularised": jump.regularised, "clipped_to_step_guard": jump.clipped,
                    "note": "preview of newton_jump; its model source can differ from the trust-region fit above",
                }
            except MethodError as exc:
                payload["newton"] = {"available": False, "reason": str(exc)}
        if model is not None:
            if offset is not None:
                point = np.asarray(snapshot.x_best, dtype=float) + np.asarray(offset, dtype=float)
                payload["query"] = {"offset": [float(v) for v in offset],
                                    "predicted_value": float(model.value(point))}
        if coercions:
            payload["coercions_applied"] = list(coercions)
        payload["note"] = "a prediction, not a record: nothing was evaluated"
        return payload

    def _natural_status(self, ftarget_hit: bool) -> int | None:
        """The kernel's hard terminations, checked after every settled decision.

        Target reached (0), evaluation budget spent (1) and the invalid-
        evaluation limit (4) end the task. The kernel radius reaching
        ``rhoend`` does NOT: in task-agent mode a resolution floor is
        METHOD-local -- each campaign reports its own method stop and
        the task stays open for the strategist to read the state, change
        method or scale, resume, or finalize. A floor is a fact about the
        last method at its scale, not a certificate about the objective,
        least of all a noisy one.

        ``rhoend_restarts`` remains an explicit opt-in: while restarts are
        available the kernel resets the scale itself.
        Once they are spent, the floor is handed to the agent rather than
        ending the run.
        """

        if ftarget_hit:
            return 0
        if self._state.budget.exhausted:
            return 1
        if self._state.radius <= self._options.rhoend:
            if (
                self._restarts_used < self._options.rhoend_restarts
                and not self._state.budget.exhausted
            ):
                self._restarts_used += 1
                # A restart invalidates whatever the ACTIVE method holds:
                # its delta, rho and interpolation set describe the
                # resolution the run has just abandoned. Campaigns watch
                # this counter and end when it moves.
                self._restart_epoch += 1
                # The trust region's saved entry IS the abandoned
                # resolution (delta, rho, interpolation set), so it goes
                # with it — including when a non-campaign action provoked
                # the restart, where no campaign loop would notice. Other
                # families keep their entries: a measured step scale or
                # poll length stays meaningful across a radius reset,
                # while a resolution does not.
                self._book.forget("trust_region")
                previous = self._state.radius
                self._state.radius = self._state.initial_radius
                self._trust_region = TrustRegionState()
                self._trace.event(
                    "transition",
                    {
                        "decision_id": self._state.decision_id,
                        "radius": {
                            "old": previous,
                            "new": self._state.radius,
                            "reason": "rhoend_restart",
                            "geometry_move": False,
                            "ratio": None,
                        },
                        "restart_index": self._restarts_used,
                        "remaining_evaluations": self._state.budget.remaining,
                    },
                )
                self._invalidate_snapshot()
                return None
            # Restarts exhausted (or never enabled): method-local, see above.
            # Falling through also lets the invalid-evaluation limit be seen,
            # which a status-2 return here would mask.
        if self._state.invalid_evaluations >= self._options.invalid_limit():
            return 4
        return None

    # ------------------------------------------------------------ conclusion
    #: The only terminations that can carry a comparable measurement. Defined
    #: as an ALLOW-list, not as "everything except 11": that test would call a
    #: wall-time kill (8) or a runner/provider error (9) comparable whenever it
    #: happened to land after the last evaluation. The
    #: budget being spent says nothing about whether the episode ended cleanly.
    #:
    #:   0 target reached, 1 evaluation budget spent, 2 rhoend,
    #:   3 decision ceiling, 5 callback stop, 7 agent finalized
    COMPARABLE_STATUSES = frozenset({0, 1, 2, 3, 5, 7})

    #: A finalize is "degraded" when this share of the agent's action attempts
    #: were rejected by the schema. Set from an observed failure: an episode
    #: with 50 invalid actions against 13 evaluations finalized with
    #: success=True, and its own finalize_reason said every sampling action
    #: was being rejected. Half is deliberately not a hair trigger -- a run
    #: that fails half its attempts is not a run whose result means anything.
    DEGRADED_INVALID_SHARE = 0.5

    def _classify_finalize(self, status: int) -> tuple[int, str]:
        """How the episode ended, beyond whether it succeeded.

        `success` alone could not answer the question an experiment asks. An
        agent that finalizes early has reached a legitimate stopping condition
        -- maxfev is an upper bound -- so it stays a success, and the missing
        information is reported as `completion_quality` /
        `comparable_under_budget` instead of by redefining the verdict.

        One case is genuinely not a legitimate stop: an episode whose action
        attempts were mostly rejected did not choose to end, it was unable to
        continue. That becomes status 11 and is not a success.

        The other case is an episode in which no decision was ever settled.
        ``run_task_episode`` fails that closed as status 12 when a runner
        RETURNS without finalizing; a runner that CALLS finalize on the
        model's behalf reached here as status 7, and so as a success. Every
        such finalize is a protocol failure rather than a choice, so the
        discriminator the status-12 guard already uses -- was a decision ever
        settled -- applies wherever the finalize came from.

        Drawn at conclude() so the in-episode status stays 7.
        """

        if status == 7 and self.decisions_settled() == 0:
            status = 12

        attempts = self._state.agent_calls + self._counters.invalid_actions
        degraded = (
            attempts > 0
            and self._counters.invalid_actions / attempts >= self.DEGRADED_INVALID_SHARE
        )
        spent_budget = self._state.budget.nfev >= self._options.maxfev

        # Degraded overrides everything, on any status: an episode that could
        # not get its tool calls accepted did not choose how it ended.
        if degraded:
            return (11 if status == 7 else status), "degraded_protocol"
        if spent_budget:
            return status, "complete"
        # An early stop is LEGITIMATE -- maxfev is an upper bound. It is simply
        # not comparable with a run that spent the budget, which is what
        # `comparable_under_budget` records.
        return status, "early_stop"

    def conclude(
        self,
        *,
        runner: AgentRunner | None = None,
        runner_report: Mapping[str, Any] | None = None,
        runner_error: str | None = None,
        return_history: bool | None = None,
    ) -> DFOResult:
        # Custom harness diagnostics cross the same persistence boundary as
        # provider errors; sanitize copies without mutating the runner report.
        runner_report = redact_metadata(runner_report)
        runner_error = redact_credentials(runner_error) if runner_error is not None else None
        final_status = -2 if self.status is None else self.status
        final_status, finalize_class = self._classify_finalize(final_status)
        summary = _build_summary(
            state=self._state,
            status=final_status,
            counters=self._counters,
            meter=self._meter,
            callback_error=None,
            rhoend_restarts_used=self._restarts_used,
            external=None,
            agent_memory=self._agent_memory,
        )
        summary["execution"] = "task-agent"
        summary["observation_policy"] = self._observation_policy_record()
        summary["artifact_kind"] = TRACE_ARTIFACT_KIND
        summary["option_schema"] = "nexteval.options/2"
        summary["gateway_call_count"] = self._tool_calls + self._post_termination_calls
        summary["controller_action_count"] = self._controller_actions
        summary["method_step_count"] = self._state.decision_id
        summary["model_request_count"] = (
            self._meter.accounting.calls if self._meter is not None else None
        )
        summary["reference_scale"] = self._state.radius
        summary["contract"] = TASK_CONTRACT_VERSION
        summary["tool_calls_used"] = self._tool_calls
        summary["raw_schema_issue_count"] = self._raw_schema_issues
        summary["deferred_action_count"] = self._deferred_actions
        summary["turn_protocol_active"] = self._turn_protocol
        # Which action surface the episode ran on. Unrecorded until now, so
        # 83 archived cells cannot say whether they used the generic
        # execute_action tool or the per_tool surface -- and a comparison of
        # the two could not be attributed after the fact.
        summary["action_surface"] = self._options.task_action_surface
        summary["tool_surface"] = self._options.task_tool_surface
        summary.update(self._analysis_helpers_record())
        # The knowledge pack actually offered this run. Without it a reader
        # cannot tell an unused catalogue from an empty one.
        summary["knowledge_catalog"] = self._knowledge_catalog.describe()
        summary["param_coercion"] = self._options.param_coercion
        summary["read_bytes_used"] = self._read_bytes
        summary["read_result_chars_used"] = self._read_bytes
        summary["read_result_chars_limit"] = self._options.read_result_limit()
        summary["finalize_reason"] = self._finalize_reason
        summary["runner"] = redact_metadata(_describe_policy(runner)) if runner is not None else None
        summary["runner_report"] = (
            dict(runner_report) if runner_report is not None else None
        )
        summary["runner_error"] = runner_error
        # How the runner SAID it ended, classified, beside how the kernel saw
        # it end. The two are different facts: a kernel status of 1 with a
        # runner stop of "wall-timeout" is a spent budget whose session did
        # not close cleanly, and both halves are needed to read it.
        runner_stop = classify_runner_stop(runner_report)
        summary["runner_stop"] = runner_stop
        summary["post_termination_calls"] = int(self._post_termination_calls)
        summary["post_termination_rejected"] = int(self._post_termination_rejected)
        summary["completion_quality"] = finalize_class
        # Card exposure: whether the style under test was actually DELIVERED.
        # A style is a treatment only if the cards reach the model.
        manuals = getattr(self, "_manuals", None)
        summary["card_exposure"] = (manuals.exposure()
                                    if hasattr(manuals, "exposure") else None)
        summary["evaluations_remaining"] = max(
            0, self._options.maxfev - self._state.budget.nfev
        )
        #: The field an equal-budget comparison must gate on. A legitimate
        #: early stop is still not comparable with a run that spent the whole
        #: budget, and neither is a degraded one.
        # Provider transport errors, not rejected actions: a few repaired or
        # refused actions in an otherwise complete run do not make it
        # incomparable, and requiring zero would disqualify almost every real
        # episode. Wholesale protocol breakdown is already caught by
        # completion_quality == "degraded_protocol". A transport error the
        # runner RETRIED and recovered from (the same request re-sent, the
        # model never saw a partial answer) is not a decision the episode
        # took differently: only unrecovered errors block comparability.
        # A throttled provider (HTTP 429) can otherwise mark a large share of
        # otherwise complete runs incomparable.
        provider_errors = int(self._meter.accounting.errors) if self._meter is not None else 0
        provider_retries = int((runner_report or {}).get("provider_retries", 0) or 0)
        recovered = min(provider_errors, provider_retries)
        summary["provider_errors"] = provider_errors
        summary["provider_errors_recovered_by_retry"] = recovered
        summary["provider_errors_unrecovered"] = provider_errors - recovered
        summary["comparable_under_budget"] = bool(
            finalize_class == "complete"
            and final_status in self.COMPARABLE_STATUSES
            and runner_error is None
            and provider_errors - recovered == 0
            # A session that reported a timeout, an error, or something the
            # kernel could not even read did not end cleanly, whatever the
            # kernel's own status says; an unrecognised label is left alone.
            and runner_stop["kind"] in ("none", "clean", "unknown")
        )
        summary["campaigns"] = [dict(c) for c in self._campaign_log]
        summary["method_book"] = dict(self._book.view())
        self._trace.event(
            "termination",
            {
                "status": final_status,
                "message": STATUS_MESSAGES[final_status],
                "nfev": self._state.budget.nfev,
                "ledger_length": len(self._state.history),
            },
        )
        self._trace.event("summary", summary)
        self._trace.finish(summary)
        self._log.info(
            "episode end",
            status=final_status,
            nfev=self._state.budget.nfev,
            ledger_length=len(self._state.history),
        )

        best_x, best_value = _best_or_none(self._state.history)
        result = DFOResult(
            x=best_x if best_x is not None else self._x0.copy(),
            fun=best_value,
            nfev=self._state.budget.nfev,
            nit=self._state.decision_id,
            success=summary["success"],
            # Surfaced on the result, not only in summary.json: a caller
            # deciding whether two runs are comparable should not have to read
            # a file to find out.
            completion_quality=summary["completion_quality"],
            comparable_under_budget=summary["comparable_under_budget"],
            evaluations_remaining=summary["evaluations_remaining"],
            status=final_status,
            message=STATUS_MESSAGES[final_status],
            run_id=self._run_id,
            trace_path=(
                str(self._trace.path.resolve()) if self._trace.path else None
            ),
            agent_calls=self._state.agent_calls,
            tool_calls=self._state.decision_id,
            gateway_call_count=summary["gateway_call_count"],
            controller_action_count=summary["controller_action_count"],
            method_step_count=summary["method_step_count"],
            model_request_count=summary["model_request_count"],
            read_result_chars_used=self._read_bytes,
            reference_scale=self._state.radius,
            final_radius=self._state.radius,
            termination_reason=STATUS_MESSAGES[final_status],
            ledger_length=len(self._state.history),
            decisions_by_source=dict(self._counters.by_source),
            fallback_count=self._counters.fallbacks,
            invalid_action_count=self._counters.invalid_actions,
            raw_schema_issue_count=self._raw_schema_issues,
            deferred_action_count=self._deferred_actions,
            runner_error=runner_error,
            runner_report=dict(runner_report) if runner_report is not None else None,
            cache_hits=self._counters.cache_hits,
            model=self._meter.accounting.to_dict() if self._meter is not None else None,
            external=None,
            # Requested and effective observation settings, on the result
            # itself: whether repeats were re-measured decides how a history
            # can be read.
            observation_policy=dict(summary["observation_policy"]),
        )
        wants_history = (
            self._options.return_evaluation_history if return_history is None else return_history
        )
        if wants_history:
            result.history = _jsonable_history(self._state.history)
        return result


def run_task_episode(
    fun: Callable[..., float],
    x0: np.ndarray,
    args: tuple[Any, ...] = (),
    *,
    runner: AgentRunner,
    options: SolverOptions,
    registry: ToolRegistry | None = None,
    text_model: TextModel | None = None,
    toolset_source: str = "default",
) -> DFOResult:
    """One runner invocation spans the complete solve. See module docstring."""

    # Configuration checks come first. A runner that cannot run must refuse
    # before the environment exists, so no trace is opened and the initial
    # objective evaluation is never spent on an unusable configuration.
    run_preflight(runner, options=options, dimension=len(x0))
    environment = DFOTaskEnvironment(
        fun,
        x0,
        args,
        options=options,
        registry=registry,
        text_model=text_model,
        toolset_source=toolset_source,
    )
    gateway = ToolGateway(environment)
    runner_report: Mapping[str, Any] | None = None
    runner_error: str | None = None
    concluded = False
    try:
        environment.initialize()
        if environment.status is None and environment._state.budget.exhausted:
            # Initialization itself consumed the entire objective evaluation
            # budget (e.g., maxfev=1); conclude with status 1 without entering
            # the runner with zero remaining evaluations.
            environment.status = 1
        if environment.status is None and environment.wall_deadline_passed():
            # The initial evaluation (which cannot be preempted) consumed the
            # whole wall budget. There is ONE global deadline: the runner is
            # not granted a fresh one, no session is opened and no model
            # request is made. The recorded incumbent is returned as a
            # wall-time stop, exactly as a later cooperative check would.
            environment.status = 8
        if environment.status is None:
            bind = getattr(runner, "bind_model", None)
            if callable(bind):
                bind(environment.model_handle())
            try:
                returned = runner.run(environment.task_description(), gateway)
                if returned is not None and not isinstance(returned, Mapping):
                    raise TypeError("runner report must be a mapping or None")
                runner_report = returned
            except Exception as exc:  # completed trace events survive (status 9)
                runner_error = f"{type(exc).__name__}: {exc}"
                if environment.status is None:
                    environment.status = 9
            stop = classify_runner_stop(runner_report)
            if environment.status is None:
                # The kernel has not ended the episode: the runner's report
                # decides. A cancelled or failed external session is not the
                # agent choosing to finish, so it must never be read as a
                # finalize. Every recorded value is kept; nothing is
                # evaluated further.
                if stop["kind"] == "timeout":
                    environment.status = 8
                elif stop["kind"] == "error":
                    environment.status = 9
                    runner_error = f"runner reported stop={stop['reported']!r}"
                elif (
                    options.wall_time_limit_s is not None
                    and time.monotonic() - environment._started >= options.wall_time_limit_s
                ):
                    # A runner can return after the deadline without making
                    # another gateway call, where the normal time check lives.
                    environment.status = 8
            elif stop["kind"] == "error":
                # The kernel had already ended the episode (typically the
                # budget was spent by the last action) and the session then
                # failed on its way out. The kernel's reason is what actually
                # stopped evaluations and is preserved -- exactly as the
                # exception path below preserves it -- while the failure is
                # recorded so the run is not read as a clean completion.
                runner_error = f"runner reported stop={stop['reported']!r} after the episode had ended"
            if environment.status is None:
                # The runner returned without finalizing: a Terminal-Bench-style
                # agent exiting IS the end of the episode -- PROVIDED it ran one.
                #
                # A runner that returns having settled no decision at all never
                # made that choice. Reporting it as status 7 ("Agent finalized
                # the episode") with success=True turned an empty exchange log
                # into a successful measurement: zero agent calls, zero
                # decisions, nfev=1 from the initial evaluation the kernel does
                # itself. Status 12 is not in the success set, so an episode
                # where nothing happened fails closed.
                #
                # Deliberately narrow. An agent that acted and then finalized
                # early is still status 7 and still a success: maxfev is an
                # upper bound and an early stop is legitimate. The
                # discriminator is whether a decision was ever settled, not how
                # many, and not whether the budget was spent.
                environment.status = (
                    7 if environment.decisions_settled() else 12
                )
        # No deterministic tail after a failure or a timeout, whichever path
        # reported it: the ledger stays exactly what the agent produced.
        result = environment.conclude(
            runner=runner,
            runner_report=runner_report,
            runner_error=runner_error,
        )
        concluded = True
        return result
    finally:
        if not concluded:
            # A BaseException escaped -- KeyboardInterrupt/SystemExit from the
            # objective are the realistic cases, and `except Exception` above
            # deliberately does not catch them. The trace must still close
            # with a termination and a summary; otherwise an interrupted
            # task-agent run leaves manifest + events with NO summary, which
            # reads as a crashed harness rather than an interrupted run and is
            # unusable as evidence.
            #
            # An interrupted run acquires no new evaluations on its way out. `status` is still
            # None, so conclude() records -2, "Run interrupted before
            # completion".
            try:
                environment.conclude(
                    runner=runner,
                    runner_report=runner_report,
                    runner_error=runner_error,
                )
            except Exception:
                # Never mask the original interrupt with a teardown failure.
                pass
