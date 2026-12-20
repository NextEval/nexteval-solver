from __future__ import annotations

import warnings
from dataclasses import MISSING, dataclass, fields
from pathlib import Path
from typing import Any, ClassVar, Mapping

import numpy as np

from nexteval.trace.config import TraceConfig
from nexteval.trace.diagnostics import coerce_level

#: What the user has declared about observation noise (``objective_noise``).
OBJECTIVE_NOISE_VALUES = ("unknown", "none", "present")


#: The initial trust-region radius of ``rhobeg="auto"``: SciPy COBYQA's
#: default ``initial_tr_radius``.
TEXTBOOK_RHOBEG = 1.0


class ObjectiveNoiseWarning(UserWarning):
    """An explicit configuration that limits what the run can learn about noise."""


def resolve_evaluation_cache(
    objective_noise: Any, cache_evaluations: Any
) -> tuple[bool, str, bool]:
    """``(effective, source, expert_override)`` for the evaluation cache.

    ``cache_evaluations=None`` resolves automatically from the declaration:
    ``True`` for ``objective_noise="none"``, ``False`` for ``"present"`` and
    ``"unknown"``. An explicit ``False`` always holds. An explicit ``True``
    with ``"present"`` is refused: a stored observation would answer every
    repeated point, which contradicts the declaration. With ``"unknown"`` it
    is an expert override, reported as such. Raises ``ValueError`` on invalid
    input, before any objective evaluation.
    """

    if objective_noise not in OBJECTIVE_NOISE_VALUES:
        raise ValueError(
            f"Unknown objective_noise {objective_noise!r}; known: "
            f"{', '.join(OBJECTIVE_NOISE_VALUES)}"
        )
    if cache_evaluations is None:
        return objective_noise == "none", "automatic", False
    if not isinstance(cache_evaluations, bool):
        raise ValueError("cache_evaluations must be True, False or None (automatic)")
    if cache_evaluations and objective_noise == "present":
        raise ValueError(
            "cache_evaluations=True contradicts objective_noise='present': a repeated "
            "point would be answered with its first noisy observation instead of a "
            "new one. Leave cache_evaluations unset (automatic) or set it to False."
        )
    return cache_evaluations, "explicit", bool(cache_evaluations and objective_noise == "unknown")




@dataclass(frozen=True, init=False)
class SolverOptions:
    """Solver configuration. Unknown option names are refused, never ignored.

    Recovery is internal; no deterministic controller is selected when a model
    is missing.
    """

    _explicit_fields: ClassVar[frozenset[str]] = frozenset()
    _requested_names: ClassVar[tuple[str, ...]] = ()
    #: Optional user-authored guidance, not a replacement for system/tool
    #: constraints. Sent as user content; included in enabled trace options.
    user_instructions: str | None = None
    # Default evaluation budget, not a ceiling: any maxfev >= 1 is accepted
    # and honored. 200 is the budget the shipped tool guidance is written for.
    maxfev: int = 200
    ftarget: float | None = None
    rhobeg: float | str = "auto"
    rhoend: float = 1e-6
    seed: int = 0
    #: What the USER declares about observation noise -- a statement of the
    #: user's knowledge, never inferred from the objective: "unknown"
    #: (default; nothing is claimed either way), "none" (deterministic
    #: observations) or "present" (noisy observations). It selects the
    #: automatic evaluation cache and the shared observation statement every
    #: agent receives; it adds no averaging, detection or replicate calls.
    objective_noise: str = "unknown"
    #: Serve an already-evaluated point from the ledger instead of calling
    #: the objective again (a cache hit spends nothing and records nothing).
    #: None (default) resolves from ``objective_noise``: True for "none",
    #: False for "present" and "unknown". Explicit False always holds;
    #: explicit True is refused with "present" and, with "unknown", is an
    #: expert override that warns and is recorded. See
    #: :func:`resolve_evaluation_cache`.
    cache_evaluations: bool | None = None
    #: Also serve REPEATED submissions of a point whose evaluation already
    #: FAILED (non-finite value or objective exception) from the duplicate
    #: cache instead of calling the objective again. Opt-in: failure caching
    #: assumes the objective is deterministic in its failures, which the
    #: kernel cannot know. Off (the default), a re-submitted bad point is
    #: re-evaluated like any point under ``cache_evaluations`` rules and the
    #: run stays bounded through ``invalid_eval_limit``. The raw ledger is
    #: identical either way: caching only decides whether the objective is
    #: called, never what is recorded. Has no effect while
    #: ``cache_evaluations`` is false.
    cache_invalid_evaluations: bool = False
    #: Invalid objective calls (non-finite values, exceptions) that end the
    #: run. ``None`` (default) resolves to half of ``maxfev``, at least 10:
    #: sporadic failures never end a run, an objective that fails most of the
    #: time still does. A fixed default of 10 ended runs whose objective
    #: fails at random (a 5% failure rate reaches it in about 200 calls),
    #: whatever their remaining budget. See ``invalid_limit()``.
    invalid_eval_limit: int | None = None
    # Additional startup calls after a failed f(x0).
    # 0 preserves immediate termination; global FE/invalid/time limits still
    # apply. Finite starts do not trigger probes or alter their trajectory.
    initial_recovery_evals: int = 8
    # Optional persistent evidence (a preset name or a TraceConfig).
    trace: TraceConfig | str | None = None
    # NON-EVIDENTIAL diagnostics, a SEPARATE axis from the trace tier above.
    # The trace tier decides what is RECORDED AS EVIDENCE (hashed, pinned,
    # compared across configurations); log_level decides what is PRINTED for a human
    # debugging the run. Two runs differing only in log_level produce
    # byte-identical events.jsonl and summary.json -- asserted in
    # tests/test_log_level.py. "off" | "error" | "info" | "debug".
    log_level: str = "off"
    run_dir: str = "runs"
    return_evaluation_history: bool = False
    max_step_multiplier: float = 100.0
    model_call_limit: int | None = None
    model_token_limit: int | None = None
    radius_policy: str = "auto"
    # How many times a run may restart the sampling radius from the incumbent
    # after it reaches ``rhoend`` while objective budget remains. 0 (default)
    # terminates with status 2. See ``tests/test_rhoend_restart.py``.
    rhoend_restarts: int = 0
    # Agent-authored memory budgets (the bounded notebook the memory tools
    # write; see nexteval/agent/memory.py). Zero objective
    # cost; ops are charged against the per-decision session read budget.
    memory_max_entries: int = 16
    memory_max_chars: int = 4000
    memory_max_entry_chars: int = 500
    # Task-agent episode limits (one runner owns the
    # whole solve; see engine/episode.py). All hard except noted:
    # - task_max_tool_calls: gateway calls of any kind (turn limit);
    # - max_read_result_chars: cumulative serialized READ results; exhaustion
    #   makes further reads fail structurally but never blocks acting. None
    #   (default) scales with the evaluation budget; see read_result_limit();
    # - wall_time_limit_s: checked at every gateway call (cooperative — a
    #   single long objective evaluation cannot be interrupted);
    # - nothing is evaluated after a task ends;
    # - task_action_surface: how sampling actions are exposed to a task-agent
    #   runner. "generic" is the single execute_action tool with per-tool
    #   schemas carried in the task description; "per_tool" additionally
    #   exposes one provider-native tool per proposal strategy (act_<tool>)
    #   whose input schema IS the generated catalog schema, so schema-aware
    #   providers constrain argument generation. Both surfaces execute
    #   through the identical validation and transaction path.
    # - param_coercion: "lossless" (default) repairs unambiguous provider
    #   emissions -- numeric strings, integral floats where an integer is
    #   required, the literal strings true/false, and bounded-depth single-key
    #   array wrappers -- before the SAME strict validation runs on the result.
    #   "strict" validates the raw arguments exactly as received.
    #
    #   The default is lossless because a provider that types JSON scalars as
    #   strings (count="3", length="1.0", radius_fraction="1") can otherwise
    #   spend most of its model calls on invalid actions. Under strict, such a
    #   run measures the provider's JSON typing fidelity rather than its
    #   optimization decisions, which is not what the harness exists to
    #   measure.
    #
    #   The repair is LOSSLESS by construction and tested as a boundary: it
    #   never rounds, never accepts NaN/Inf, never widens a range, never
    #   invents a field, and never guesses an ambiguous structure -- every one
    #   of those is still rejected under lossless, on both action surfaces.
    #   Either way, raw schema failures are counted separately
    #   (raw_schema_issue_count): a coerced call is operationally
    #   executable but remains evidence the provider failed the contract,
    #   and never satisfies the schema-reliability gate.
    task_max_tool_calls: int = 200
    max_read_result_chars: int | None = None
    wall_time_limit_s: float | None = None
    task_action_surface: str = "generic"
    #: Which tools a task runner is handed: "full", every task tool (the only
    #: surface).
    task_tool_surface: str = "full"
    param_coercion: str = "lossless"
    #: Campaign controls (kernel method campaigns; see engine/methods.py).
    #: ``max_evals_per_method_call`` caps how many objective evaluations ONE campaign
    #: call may spend, so an agent keeps regular decision points: a campaign
    #: asking for more is truncated to this cap (and to the remaining budget)
    #: and says so in its report. ``None`` removes the cap.
    max_evals_per_method_call: int | None = 40
    #: A model client/specification, separate from the agent runtime.
    model: Any = None
    runner_options: Mapping[str, Any] | None = None
    toolset: str | None = None
    #: Predefine ``fit_poly`` and ``suggest`` in the analysis process and say
    #: so: the ANALYSIS paragraph of the instructions names them and so does
    #: the run_analysis manual (catalog 1.0). Off, neither name exists
    #: there (catalog 1.0-nohelpers). On by default.
    analysis_helpers: bool = True
    #: Make scipy unavailable to ``run_analysis`` code even when it is
    #: installed: it is not imported, and importing it is refused like the
    #: other blocked modules. Off (default), scipy is available when installed.
    #: The paper experiments ran with it blocked. What the agent is told does
    #: not change.
    analysis_block_scipy: bool = False
    #: Add a `readiness` block to get_state: which tool preconditions
    #: currently hold. Harness state only -- no objective identity, formula,
    #: optimum or coordinate beyond what get_state already returns. Off by
    #: default so it can be measured as a treatment before it becomes one.
    include_tool_readiness: bool = False
    #: Solver 2.0 autonomy tier: "auto" selects from runner capability and
    #: calibrated model profile; explicit "guided", "hybrid", or "full"
    #: overrides the default (validated before f(x0)).
    autonomy: str = "auto"
    #: Assistance level exposed inside workspace modes ("hybrid" / "full"):
    #: "ledger" (trusted accounting + history), "monitor" (+ silent 7-metric
    #: diagnostics), or "primitives" (+ 4 optional numerical building blocks).
    workspace_assistance: str = "primitives"
    #: Opt-in deterministic autopilot fallback after a workspace session exits
    #: or times out with budget remaining. Off by default for clean attribution.
    workspace_fallback: bool = False

    def __init__(self, **options: Any) -> None:
        supplied = dict(options)
        object.__setattr__(self, "_requested_names", tuple(sorted(supplied)))
        known = {field.name for field in fields(self)}
        unknown = set(supplied) - known
        if unknown:
            raise ValueError(f"Unknown solver option(s): {', '.join(sorted(unknown))}")
        object.__setattr__(self, "_explicit_fields", frozenset(supplied))
        for field in fields(self):
            value = supplied.get(field.name, field.default)
            if value is MISSING:
                value = field.default_factory()
            object.__setattr__(self, field.name, value)

    def to_dict(self) -> dict[str, Any]:
        """Canonical configuration only; callers must still redact model specs."""
        return {field.name: getattr(self, field.name) for field in fields(self)}

    def manifest_dict(self) -> dict[str, Any]:
        """Describe the effective configuration without credentials or live clients."""
        from nexteval.trace.sanitize import credential_key_paths, without_credential_keys

        payload = self.to_dict()
        model = payload.get("model")
        if model is not None and not isinstance(model, (str, Mapping)):
            describe = getattr(model, "describe", None)
            payload["model"] = dict(describe()) if callable(describe) else type(model).__name__
        removed = credential_key_paths(payload)
        payload = without_credential_keys(payload)
        if removed:
            payload["redacted_keys"] = sorted(removed)
        payload["option_schema"] = "nexteval.options/2"
        payload["explicit_fields"] = sorted(self._explicit_fields)
        payload["requested_option_names"] = list(self._requested_names)
        return payload

    def resolved_evaluation_cache(self) -> bool:
        """Whether this run serves repeated points from the ledger.

        Always a real bool, resolved from the REQUESTED ``cache_evaluations``
        (which stays ``None`` when automatic) and ``objective_noise``.
        """

        return resolve_evaluation_cache(self.objective_noise, self.cache_evaluations)[0]

    def observation_policy(self) -> dict[str, Any]:
        """Requested and effective observation settings, for manifests and results."""

        effective, source, override = resolve_evaluation_cache(
            self.objective_noise, self.cache_evaluations
        )
        return {
            "objective_noise": self.objective_noise,
            "cache_evaluations_requested": self.cache_evaluations,
            "cache_evaluations": effective,
            "cache_source": source,
            "expert_cache_override": override,
            # Failure caching only ever acts through the evaluation cache.
            "cache_invalid_evaluations": bool(effective and self.cache_invalid_evaluations),
        }

    def with_effective(self, **updates: Any) -> "SolverOptions":
        """Resolve defaults without pretending every default was user-supplied."""
        values = self.to_dict()
        values.update(updates)
        parsed = type(self)(**values)
        object.__setattr__(parsed, "_explicit_fields", self._explicit_fields)
        object.__setattr__(parsed, "_requested_names", self._requested_names)
        parsed.validate()
        return parsed

    @classmethod
    def from_mapping(cls, options: Mapping[str, Any] | None) -> "SolverOptions":
        if options is None:
            return cls()
        parsed = cls(**dict(options))
        parsed.validate()
        return parsed

    def initial_radius(self, x0: np.ndarray) -> float:
        if self.rhobeg == "auto":
            return TEXTBOOK_RHOBEG
        return float(self.rhobeg)

    def invalid_limit(self) -> int:
        """The effective ``invalid_eval_limit``."""
        if self.invalid_eval_limit is None:
            return max(10, int(self.maxfev) // 2)
        return int(self.invalid_eval_limit)

    #: Default read allowance: a floor, plus this many characters per
    #: objective evaluation of the budget.
    READ_RESULT_CHARS_FLOOR: ClassVar[int] = 200_000
    READ_RESULT_CHARS_PER_EVALUATION: ClassVar[int] = 2_000

    def read_result_limit(self) -> int:
        """The effective ``max_read_result_chars``.

        ``None`` (default) resolves to ``max(200_000, 2_000 * maxfev)``. Reads
        inform decisions, and the number of decisions grows with the
        evaluation budget: a ``get_situation`` report is 5-8k characters at
        any dimension, so a fixed 200k was spent after about thirty reports
        and an agent reading before each campaign acted unread for the rest
        of a longer run. 2k per evaluation is one full report per three to
        four evaluations; a runner that only reads is still refused once the
        allowance is spent. An explicit value is honoured as given.
        """
        if self.max_read_result_chars is None:
            return max(self.READ_RESULT_CHARS_FLOOR,
                       self.READ_RESULT_CHARS_PER_EVALUATION * int(self.maxfev))
        return int(self.max_read_result_chars)

    def validate(self) -> None:
        if self.user_instructions is not None and not isinstance(self.user_instructions, str):
            raise ValueError("user_instructions must be a string or None")
        _, _, override = resolve_evaluation_cache(self.objective_noise, self.cache_evaluations)
        if override:
            warnings.warn(
                "cache_evaluations=True with objective_noise='unknown' is an expert "
                "override: a repeated point returns its stored observation, so repeated "
                "measurements cannot reveal or estimate noise. The override is recorded "
                "in the run's observation policy.",
                ObjectiveNoiseWarning,
                stacklevel=2,
            )
        if not isinstance(self.cache_invalid_evaluations, bool):
            raise ValueError("cache_invalid_evaluations must be a boolean")
        if (isinstance(self.maxfev, bool)
                or not isinstance(self.maxfev, (int, np.integer))
                or int(self.maxfev) < 1):
            raise ValueError("maxfev must be an integer >= 1")
        if self.rhobeg != "auto" and float(self.rhobeg) <= 0:
            raise ValueError("rhobeg must be positive or 'auto'")
        if self.rhoend <= 0:
            raise ValueError("rhoend must be positive")
        if self.invalid_eval_limit is not None and (
            isinstance(self.invalid_eval_limit, bool)
            or not isinstance(self.invalid_eval_limit, (int, np.integer))
            or int(self.invalid_eval_limit) < 1
        ):
            raise ValueError("invalid_eval_limit must be a positive integer or None")
        if (isinstance(self.initial_recovery_evals, bool)
                or not isinstance(self.initial_recovery_evals, (int, np.integer))
                or self.initial_recovery_evals < 0):
            raise ValueError("initial_recovery_evals must be a nonnegative integer")
        if self.max_step_multiplier <= 0:
            raise ValueError("max_step_multiplier must be positive")
        if not str(self.run_dir):
            raise ValueError("run_dir must not be empty")
        if self.trace is not None:
            TraceConfig.coerce(self.trace)  # raises on unknown preset/type
        coerce_level(self.log_level)  # raises with the known set on anything else
        if self.model_call_limit is not None and self.model_call_limit < 0:
            raise ValueError("model_call_limit must be nonnegative")
        if self.model_token_limit is not None and self.model_token_limit < 0:
            raise ValueError("model_token_limit must be nonnegative")
        if not isinstance(self.radius_policy, str) or not self.radius_policy:
            raise ValueError("radius_policy must be a non-empty string")
        if self.rhoend_restarts < 0:
            raise ValueError("rhoend_restarts must be nonnegative")
        if (
            self.memory_max_entries < 0
            or self.memory_max_chars < 0
            or self.memory_max_entry_chars < 0
        ):
            raise ValueError("agent memory budgets must be nonnegative")
        if (isinstance(self.task_max_tool_calls, bool)
                or not isinstance(self.task_max_tool_calls, (int, np.integer))
                or int(self.task_max_tool_calls) < 1):
            raise ValueError("task_max_tool_calls must be a positive integer")
        if self.max_read_result_chars is not None and self.max_read_result_chars < 0:
            raise ValueError("max_read_result_chars must be nonnegative or None")
        if self.wall_time_limit_s is not None and self.wall_time_limit_s <= 0:
            raise ValueError("wall_time_limit_s must be positive when set")
        if self.task_action_surface not in ("generic", "per_tool"):
            raise ValueError(
                f"Unknown task_action_surface {self.task_action_surface!r}; "
                "known: generic, per_tool"
            )
        if self.task_tool_surface != "full":
            raise ValueError(
                f"Unknown task_tool_surface {self.task_tool_surface!r}; known: full"
            )
        if self.param_coercion not in ("lossless", "strict"):
            raise ValueError(
                f"Unknown param_coercion {self.param_coercion!r}; known: lossless, strict"
            )
        if self.max_evals_per_method_call is not None and self.max_evals_per_method_call < 1:
            raise ValueError("max_evals_per_method_call must be positive when set")
        if self.model is not None and not (
            isinstance(self.model, Mapping) or self.model == "env"
            or hasattr(self.model, "complete")
        ):
            raise ValueError(
                "model must be a provider spec mapping, the string 'env', or a "
                "TextModel instance"
            )
        if self.runner_options is not None and not isinstance(self.runner_options, Mapping):
            raise ValueError("runner_options must be a mapping")
        if self.toolset is not None and not isinstance(self.toolset, str):
            raise ValueError("toolset must be a toolset name")
        if not isinstance(self.analysis_helpers, bool):
            raise ValueError("analysis_helpers must be True or False")
        if not isinstance(self.analysis_block_scipy, bool):
            raise ValueError("analysis_block_scipy must be True or False")
        if self.autonomy not in ("auto", "guided", "hybrid", "full"):
            raise ValueError(
                f"Unknown autonomy {self.autonomy!r}; known: auto, guided, hybrid, full"
            )
        if self.workspace_assistance not in ("ledger", "monitor", "primitives"):
            raise ValueError(
                f"Unknown workspace_assistance {self.workspace_assistance!r}; "
                "known: ledger, monitor, primitives"
            )
        if not isinstance(self.workspace_fallback, bool):
            raise ValueError("workspace_fallback must be True or False")

    def memory_budget(self):
        from nexteval.agent.memory import MemoryBudget

        return MemoryBudget(
            max_entries=self.memory_max_entries,
            max_chars=self.memory_max_chars,
            max_entry_chars=self.memory_max_entry_chars,
        )

    def resolved_trace(self) -> TraceConfig:
        """Explicit ``trace``, else "off"."""

        if self.trace is not None:
            return TraceConfig.coerce(self.trace)
        return TraceConfig.from_preset("off")

    def resolved_log_level(self) -> str:
        """The diagnostic level. Independent of ``trace``: a trace tier selects
        what is recorded as evidence, never what is printed."""

        return coerce_level(self.log_level)

    def run_path(self) -> Path:
        return Path(self.run_dir)
