"""The trusted kernel shared by every runner.

Kernel-owned here, and nowhere else: action/candidate validation, the
evaluation transaction, radius transitions (classified from validated tool
identity, never tool annotations), termination, scoped child RNG derivation,
model-call metering, and all trace writing. Runners and tools only ever see
frozen snapshots, bounded observations, and injected capabilities.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from nexteval.agent.policy import Action
from nexteval.agent.memory import AgentMemoryStore
from nexteval.agent.session import SessionReadRecord
from nexteval.options import SolverOptions
from nexteval.tools import ToolRegistry
from nexteval.trace import TraceWriter

from .decisions import DecisionMemory
from .history import OptimizationHistory, nonfinite_evidence
from .metering import MeteredTextModel
from nexteval.numerics.model import (
    MODEL_CLASSES,
    fit_model,
    parameter_count,
    select_model_class,
)

from .radius import RadiusUpdate
from .services import NumericsProvider
from .snapshot import DiagnosticsProvider, SolverSnapshot, build_ledger_view, deep_freeze, freeze_array
from .state import OptimizationState
from .transaction import EvaluationTransaction


STATUS_MESSAGES = {
    0: "Target objective value reached.",
    1: "Maximum number of objective evaluations reached.",
    2: "Sampling radius reached rhoend.",
    3: "Maximum number of Agent decisions reached.",
    4: "Too many invalid objective evaluations.",
    5: "Stopped by callback.",
    6: "Callback raised an error.",
    7: "Agent finalized the episode.",
    11: "Agent finalized after a degraded tool protocol.",
    8: "Wall-time limit reached.",
    9: "Agent runner raised an error.",
    12: "Agent runner ended the episode without making a decision.",
    -1: "No finite objective value was found during initial evaluation and recovery.",
    -2: "Run interrupted before completion.",
}


def boundary_contact_measured(
    *,
    is_model_action: bool,
    first_evaluation_fresh: bool,
    first_evaluation_valid: bool,
    kernel_model_available: bool,
) -> bool:
    """Whether the kernel actually measured this step against the region.

    All four must hold: the action was a model move, its first candidate
    consumed a FRESH objective evaluation (a cache hit spends nothing and
    measures nothing), that evaluation returned a VALID value, and a
    usable kernel model existed so a step was scored at all.

    Anything else — a non-model action, a truncated decision, a cache hit,
    a fresh but invalid evaluation, or an unusable model — leaves the
    reported interior flag null. The conservative null is deliberate: the
    kernel's internal ``hit_boundary`` defaults to false, so publishing it
    unmeasured would report "interior" for a step nobody measured. A
    geometric fallback (comparing the attempted displacement to the step
    cap) was considered and rejected: it plays no part in the registered
    radius branches, so reporting it would invent a claim the solver never
    acts on.
    """

    return bool(
        is_model_action
        and first_evaluation_fresh
        and first_evaluation_valid
        and kernel_model_available
    )


@dataclass
class TrustRegionState:
    """Kernel-owned ratio-test bookkeeping. Nothing outside the kernel writes it."""

    ratio_history: list[float] = field(default_factory=list)
    last_ratio: float | None = None
    consecutive_successes: int = 0
    consecutive_failures: int = 0
    last_step_norm: float | None = None
    hit_boundary: bool = False
    model_steps: int = 0
    #: Kernel-owned poll-sweep bookkeeping (classical direct search): while
    #: a positive-basis poll is incomplete, its center, radius, and basis
    #: are FROZEN here so consecutive poll_set decisions continue the same
    #: mathematical poll. Any improvement, any other decision, or a changed
    #: basis/length invalidates the sweep; the radius may shrink only after
    #: a COMPLETE unsuccessful sweep (Torczon 1997; Audet–Dennis 2006).
    poll_sweep: dict[str, Any] | None = None
    #: Accumulated SCALE state. Kernel-owned like everything else on
    #: this object, derived only from the radius transition, the action
    #: kind, and the budget — never from a tool annotation. Constructed
    #: fresh with the state itself, so a new episode or a restart starts
    #: from zero and cannot inherit a previous run's counters.
    decisions_since_scale_change: int = 0
    #: Whether the MOST RECENTLY SETTLED action was an evaluated model step
    #: that stopped inside the trust region. None whenever that action was
    #: not an evaluated model step, so "no information" is never read as
    #: boundary contact.
    last_model_step_was_interior: bool | None = None
    radius_max_reached: float | None = None
    #: The exact block returned with the last settled action, cached so the
    #: trust_region diagnostic mirrors it byte-for-byte rather than
    #: recomputing and possibly telling a different story. None before any
    #: action has settled in this episode.
    last_scale_progress: dict[str, Any] | None = None

    def record_scale_progress(
        self,
        *,
        radius_before: float,
        radius_after: float,
        initial_radius: float,
        boundary_contact_measured: bool,
        hit_boundary: bool,
    ) -> None:
        """Fold one settled decision into the accumulated scale state.

        ``boundary_contact_measured`` is the ONLY licence to publish a
        boolean interior flag: see :func:`boundary_contact_measured`. When
        it is false the flag is set to None — never left at a previous
        decision's value, and never derived from ``hit_boundary``, whose
        default is false and would otherwise masquerade as "interior".
        """

        if radius_after != radius_before:
            self.decisions_since_scale_change = 0
        else:
            self.decisions_since_scale_change += 1
        self.last_model_step_was_interior = (
            (not hit_boundary) if boundary_contact_measured else None
        )
        seen = self.radius_max_reached
        self.radius_max_reached = max(
            initial_radius if seen is None else seen,
            float(radius_before),
            float(radius_after),
        )

    def scale_progress(
        self, *, initial_radius: float, radius_now: float, nfev: int, maxfev: int
    ) -> dict[str, Any]:
        """The bounded, JSON-safe view returned to the agent."""

        fraction = 0.0 if maxfev <= 0 else float(nfev) / float(maxfev)
        block = {
            "decisions_since_scale_change": int(self.decisions_since_scale_change),
            "last_model_step_was_interior": self.last_model_step_was_interior,
            "radius_now": float(radius_now),
            "radius_initial": float(initial_radius),
            "radius_max_reached": float(
                initial_radius
                if self.radius_max_reached is None
                else self.radius_max_reached
            ),
            "budget_fraction_used": min(1.0, max(0.0, fraction)),
        }
        self.last_scale_progress = dict(block)
        return block

    def record(self, ratio: float | None, *, eta_low: float, eta_high: float) -> None:
        if ratio is None:
            return
        self.model_steps += 1
        self.last_ratio = ratio
        self.ratio_history.append(ratio)
        del self.ratio_history[:-8]
        if ratio > eta_high:
            self.consecutive_successes += 1
            self.consecutive_failures = 0
        elif ratio < eta_low:
            self.consecutive_failures += 1
            self.consecutive_successes = 0
        else:
            self.consecutive_successes = 0
            self.consecutive_failures = 0

    def to_dict(self, policy: Any) -> dict[str, Any]:
        return {
            "ratio_history": [float(value) for value in self.ratio_history],
            "last_ratio": self.last_ratio,
            "consecutive_successes": self.consecutive_successes,
            "consecutive_failures": self.consecutive_failures,
            "last_step_norm": self.last_step_norm,
            "hit_boundary": self.hit_boundary,
            "model_steps": self.model_steps,
            "poll_sweep": dict(self.poll_sweep) if self.poll_sweep else None,
            "scale_progress": (
                dict(self.last_scale_progress) if self.last_scale_progress else None
            ),
            "thresholds": {
                "eta_low": getattr(policy, "eta_low", None),
                "eta_high": getattr(policy, "eta_high", None),
                "shrink": getattr(policy, "shrink", None),
                "expand": getattr(policy, "expand", None),
            },
        }


@dataclass
class DecisionCounters:
    decisions: int = 0
    by_source: dict[str, int] = field(default_factory=dict)
    fallbacks: int = 0
    invalid_actions: int = 0
    cache_hits: int = 0
    batched_decisions: int = 0
    truncated_batches: int = 0

    def record_source(self, source: str) -> None:
        self.decisions += 1
        self.by_source[source] = self.by_source.get(source, 0) + 1
        if source == "fallback":
            self.fallbacks += 1


@dataclass(frozen=True)
class ResolvedDecision:
    decided_by: str  # the source of the decision, e.g. "task-agent" or a campaign tool
    fallback_kind: str | None  # always None; kept in the decision record format
    action: Action
    points: tuple[np.ndarray, ...]
    annotations: Mapping[str, Any]
    errors: tuple[dict[str, str], ...]
    resolved_parameters: Mapping[str, Any] = field(default_factory=dict)
    #: Lossless repairs applied to THIS decision's raw provider arguments.
    #: Carried to the trace so a successful coercion is auditable instead of
    #: living only on the policy object, where the next decision overwrites it.
    coercions: tuple[str, ...] = ()
    #: typed read ATTEMPT records from the session this decision —
    #: successful, rejected, stopped and failed reads all survive.
    session_log: tuple[SessionReadRecord, ...] = ()
    #: (kind, name) store charges made by successful session reads, for
    #: multiset-deduplication against the per-decision read lists.
    session_store_charges: tuple[tuple[str, str], ...] = ()
    #: sessions that ran and returned Stop (recorded, not an error).
    session_stops: tuple[str, ...] = ()
    #: KERNEL-ONLY fields set by method campaigns (engine/methods.py). An
    #: agent action has no schema field for either: the predicted reduction
    #: that feeds the ratio test comes from the model the kernel method built
    #: itself, and the radius rule is a kernel object the kernel applies after
    #: the evaluation. ``None`` on every agent-authored decision.
    kernel_prediction: float | None = None
    kernel_model_certified: bool = True
    radius_rule: Any = None
    #: Campaign attribution (id, step index, kind) for trace and memory.
    campaign: Mapping[str, Any] | None = None


def _describe_policy(policy: Any) -> dict[str, Any]:
    describe = getattr(policy, "describe", None)
    if callable(describe):
        return dict(describe())
    return {"class": type(policy).__name__}


def _build_snapshot(
    state: OptimizationState,
    registry: ToolRegistry,
    trust_region: Mapping[str, Any] | None = None,
    decisions: Mapping[str, Any] | None = None,
    method_book: Mapping[str, Any] | None = None,
    evaluation_cache: bool | None = None,
) -> SolverSnapshot:
    best = state.history.best()
    provider = DiagnosticsProvider(registry.observers())
    numerics = NumericsProvider()
    snapshot = SolverSnapshot(
        run_id=state.run_id,
        dimension=state.dimension,
        decision_id=state.decision_id,
        nfev=state.budget.nfev,
        maxfev=state.budget.maxfev,
        remaining=state.budget.remaining,
        radius=state.radius,
        initial_radius=state.initial_radius,
        x_best=freeze_array(best.x),
        f_best=float(best.value),
        history=build_ledger_view(state.history.records),
        diagnostics=provider,
        numerics=numerics,
        trust_region_state=deep_freeze(dict(trust_region or {})),
        decisions=deep_freeze(dict(decisions or {})),
        method_book=deep_freeze(dict(method_book or {})),
        evaluation_cache=evaluation_cache,
    )
    provider.bind(snapshot)
    numerics.bind(snapshot)
    return snapshot


def _validate_candidate(
    candidate: np.ndarray,
    state: OptimizationState,
    options: SolverOptions,
) -> np.ndarray:
    """Validate against kernel-owned state, never against the shared snapshot.

    The incumbent and radius on the snapshot are values a tool has been handed;
    measuring the safety limit against them let a tool move the reference and
    walk any step past the guard. ``state`` never crosses the boundary. The
    point is also copied here so the kernel does not hold a tool's array.
    """

    point = np.array(candidate, dtype=float, copy=True)
    if point.shape != (state.dimension,):
        raise ValueError(f"Proposal must have shape ({state.dimension},), got {point.shape}")
    if not np.all(np.isfinite(point)):
        raise ValueError("Proposal contains non-finite coordinates")
    step_norm = float(np.linalg.norm(point - state.best_x))
    limit = options.max_step_multiplier * max(state.radius, state.initial_radius)
    if step_norm > limit:
        raise ValueError(f"Proposal step norm {step_norm:.3e} exceeds safety limit {limit:.3e}")
    return point


def _accepts_ratio(policy: Any) -> bool:
    return hasattr(policy, "eta_low")


def _step_cap(state: OptimizationState) -> float:
    """The trust region, not whatever fraction of it the policy asked for.

    Measuring boundary contact against ``radius_fraction * radius`` let a policy
    request a tenth of the region, have its tenth-length step count as reaching
    the boundary, and double the radius for free.
    """

    return max(state.radius, np.finfo(float).tiny)


def _kernel_fit(state: OptimizationState, parameters: Mapping[str, Any]) -> Any:
    """Fit the local model from kernel-owned state, sharing nothing with tools.

    It does not re-read the memoised fit handed to the proposal tool: that
    object is reachable from the snapshot, and an
    in-process consumer can re-enable ``writeable`` on a numpy array, use
    ``object.__setattr__`` on a frozen dataclass, or write straight into the
    memo dict -- so the tool could choose its own predicted reduction and
    therefore drive the radius. Read-only flags are bug containment, not a
    trust boundary.

    This recomputes from ``state.history``, which never crosses the boundary.
    The cost is one small least-squares solve per model decision.
    """

    from nexteval.engine.services import SAMPLE_WIDTHS, ModelFit

    views = [view for view in state.history.records if view.valid]
    if not views:
        return None
    x_best = state.best_x
    points = np.array([view.x for view in views], dtype=float)
    values = np.array([float(view.value) for view in views], dtype=float)
    # Distinct points only, nearest first -- the same rule services.py uses.
    _, unique = np.unique(points.round(decimals=15), axis=0, return_index=True)
    points, values = points[np.sort(unique)], values[np.sort(unique)]
    order = np.argsort(np.linalg.norm(points - x_best, axis=1))
    points, values = points[order], values[order]

    model_class = str(parameters.get("model", "auto"))
    ridge = float(parameters.get("ridge", 1e-8))
    width = SAMPLE_WIDTHS.get(str(parameters.get("sample", "minimal")), 1.0)
    scale = max(state.radius, np.finfo(float).eps)
    dimension = state.dimension

    candidates = (
        [model_class]
        if model_class != "auto"
        else [
            name
            for name in MODEL_CLASSES
            if len(points) >= parameter_count(name, dimension)
        ]
        or ["linear"]
    )
    fits: dict[str, Any] = {}
    reports: dict[str, Any] = {}
    for name in candidates:
        wanted = max(int(round(width * parameter_count(name, dimension))), dimension + 2)
        take = min(len(points), wanted)
        model, report = fit_model(
            points[:take], values[:take], x_best, scale, name, ridge=ridge
        )
        region = (
            float(np.max(np.linalg.norm(points[:take] - x_best, axis=1)) / scale)
            if take
            else float("inf")
        )
        fits[name] = ModelFit(
            model=model,
            report=report,
            points_used=int(take),
            requested_class=name,
            region_ratio=region,
        )
        reports[name] = report
    if model_class == "auto" and len(candidates) > 1:
        chosen = select_model_class(
            dimension, max(fit.points_used for fit in fits.values()), reports
        )
    else:
        chosen = candidates[0]
    return fits.get(chosen)


def _model_evidence(
    state: OptimizationState,
    snapshot: SolverSnapshot,
    resolved: ResolvedDecision,
    policy: Any,
) -> tuple[float | None, bool, str | None]:
    """Reduction the KERNEL's own model predicts for the first candidate.

    The tool's annotations are not consulted. The kernel refits the model named
    by the validated action parameters — memoised on the snapshot, so this is
    the identical object the tool stepped on and the policy was shown — and
    evaluates it at the candidate itself.
    """

    if resolved.kernel_prediction is not None:
        # A kernel method (engine/methods.py) scored its own step against the
        # model it built from kernel-owned state; no tool annotation is read.
        predicted = float(resolved.kernel_prediction)
        return (
            predicted if np.isfinite(predicted) else None,
            bool(resolved.kernel_model_certified),
            "kernel_method",
        )
    if not hasattr(policy, "is_model_move") or not policy.is_model_move(
        resolved.action.tool
    ):
        return None, True, None
    try:
        fit = _kernel_fit(state, resolved.resolved_parameters)
    except Exception:
        return None, True, None
    if fit is None or not fit.usable or fit.model is None:
        return None, bool(fit.certified) if fit is not None else True, None
    step = np.asarray(resolved.points[0], dtype=float) - state.best_x
    predicted = fit.model.predicted_reduction(step)
    # The class the kernel ACTUALLY fitted and scored — persisted with the
    # decision so later credibility views attribute ratios to the realized
    # class at settlement time, never to whatever "auto" resolves to later.
    return (
        float(predicted) if np.isfinite(predicted) else None,
        fit.certified,
        str(fit.model.model_class),
    )


def _fold_batch_size(action: Action, registry: ToolRegistry) -> Action:
    """Fold the optional ``batch_size`` alias into the tool's ``count`` parameter.

    The count is the schema-validated, manual-documented home of a batch size.
    Accepting an alias keeps the action shape convenient without creating a
    second source of truth: a disagreement is an error, never a silent winner.
    """

    if action.batch_size is None:
        return action
    manual = registry.manuals().get(action.tool)
    if manual is None or not any(spec.name == "count" for spec in manual.parameters):
        raise ValueError(f"{action.tool} does not take a batch size")
    existing = action.parameters.get("count")
    if existing is not None and int(existing) != int(action.batch_size):
        raise ValueError(
            f"batch_size {action.batch_size} disagrees with parameters.count {existing}"
        )
    parameters = dict(action.parameters)
    parameters["count"] = int(action.batch_size)
    return Action(
        tool=action.tool,
        parameters=parameters,
        rationale=action.rationale,
        batch_size=action.batch_size,
        purpose=action.purpose,
    )


def _validate_batch(
    candidates: tuple[np.ndarray, ...],
    state: OptimizationState,
    options: SolverOptions,
    max_batch: int,
) -> tuple[np.ndarray, ...]:
    """Validate every candidate against the snapshot incumbent, all-or-nothing.

    Partial acceptance would let a tool smuggle an illegal point past review by
    hiding it behind a legal one, so one bad candidate rejects the batch.
    """

    if not candidates:
        raise ValueError("Proposal batch is empty")
    if len(candidates) > max_batch:
        raise ValueError(
            f"Batch of {len(candidates)} exceeds the tool maximum of {max_batch}"
        )
    return tuple(
        _validate_candidate(candidate, state, options) for candidate in candidates
    )


def _jsonable_history(history: Any) -> list[dict[str, Any]]:
    """``result.history``: the ledger as JSON a strict parser accepts.

    ``EvaluationRecord.to_dict`` keeps a non-finite ``value`` as the float it
    was, which is right for the in-kernel record and wrong for a returned
    surface -- ``json.dumps`` then emits a bare ``NaN``, which no strict
    (RFC 8259) reader accepts.

    The convention is ``jsonable_copy``'s (non-finite becomes ``None``),
    matching :meth:`~nexteval.engine.snapshot.EvalView.to_dict`, which is how
    the same record is already shown to an agent. That keeps the ``value is
    not None`` filter callers write working, and loses nothing: ``status`` is
    ``"invalid"`` and ``error`` names the value that came back.
    """

    from nexteval.serialization import jsonable_copy

    return [jsonable_copy(record.to_dict()) for record in history]


def _best_or_none(history: OptimizationHistory) -> tuple[np.ndarray | None, float | None]:
    try:
        best = history.best()
    except RuntimeError:
        return None, None
    return best.x.copy(), float(best.value)


def _positively_spans(basis: np.ndarray) -> bool:
    """Geometric positive-spanning check on the KERNEL-VERIFIED basis.

    Never trusts a tool-authored label. Positive spanning of R^n needs
    rank n plus the origin strictly inside the conic hull (Davis 1954).
    The two families the catalog produces are checked exactly: a paired
    ±frame basis (2n rows in sign pairs, frame rank n), and an n+1 minimal
    positive basis (rank n with a strictly same-signed null vector of D^T).
    Anything else — including a coordinate basis of +e_i only — is not
    certified.
    """

    m, n = basis.shape
    if m < n + 1 or np.linalg.matrix_rank(basis, tol=1e-10) < n:
        return False
    used = np.zeros(m, dtype=bool)
    paired = True
    for i in range(m):
        if used[i]:
            continue
        partner = None
        for j in range(m):
            if j != i and not used[j] and np.allclose(
                basis[j], -basis[i], atol=1e-9
            ):
                partner = j
                break
        if partner is None:
            paired = False
            break
        used[i] = used[partner] = True
    if paired and bool(used.all()):
        return True
    if m == n + 1:
        # Null space of D^T is one-dimensional at rank n; positive spanning
        # iff that null combination can be chosen strictly positive.
        _, singular, vh = np.linalg.svd(basis.T, full_matrices=True)
        null_vector = vh[-1]
        if np.all(null_vector > 1e-10) or np.all(null_vector < -1e-10):
            return True
    return False


def _validated_sweep_plan(
    sweep_note: Mapping[str, Any],
    resolved_points: tuple[np.ndarray, ...],
    kernel_incumbent: np.ndarray,
    dimension: int,
    stored: Mapping[str, Any] | None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Kernel-side verification of a tool-authored poll-sweep plan.

    Tool annotations must never change what the kernel believes: before a
    sweep can hold the radius or ever emit positive-spanning evidence, the
    kernel re-derives every claim — basis well-formedness (finite, unit,
    nonzero rows of the right shape), the center being the kernel's own
    incumbent (or the stored frozen center on continuation), candidate
    displacements matching length x basis exactly, index integrity, and
    continuation consistency with the frozen plan. A malformed or lying
    plan is rejected and the decision falls through the standard radius
    rules with no sweep evidence.
    """

    try:
        basis = np.asarray(
            [list(row) for row in sweep_note.get("basis", ())], dtype=float
        )
        center = np.asarray(list(sweep_note.get("center", ())), dtype=float)
        length = float(sweep_note.get("length", 0.0))
        length_multiplier = float(sweep_note.get("length_multiplier", 0.0))
        size = int(sweep_note.get("size", 0))
        proposed = [int(i) for i in sweep_note.get("proposed", ())]
        prior = [int(i) for i in sweep_note.get("evaluated", ())]
        prior_invalid = [int(i) for i in sweep_note.get("invalid", ())]
    except (TypeError, ValueError) as exc:
        return None, f"malformed sweep plan: {exc}"
    n = int(dimension)
    if center.shape != (n,):
        return None, "sweep center does not have the problem dimension"
    if basis.ndim != 2 or basis.shape != (size, n) or size < 1:
        return None, "sweep basis shape does not match its declared size"
    if not np.all(np.isfinite(basis)) or not np.all(np.isfinite(center)):
        return None, "sweep basis or center is not finite"
    if not np.isfinite(length_multiplier) or length_multiplier <= 0.0:
        return None, "sweep length multiplier must be positive and finite"
    norms = np.linalg.norm(basis, axis=1)
    if np.any(norms < 1e-12) or np.any(np.abs(norms - 1.0) > 1e-6):
        return None, "sweep basis rows must be unit vectors"
    if length <= 0.0 or not np.isfinite(length):
        return None, "sweep length must be positive and finite"
    if stored is not None:
        stored_basis = np.asarray(
            [list(row) for row in stored.get("basis", ())], dtype=float
        )
        if (
            stored_basis.shape != basis.shape
            or not np.allclose(stored_basis, basis, atol=1e-12)
            or not np.allclose(
                np.asarray(list(stored.get("center", ())), dtype=float),
                center,
                atol=1e-12,
            )
            or abs(float(stored.get("length", -1.0)) - length) > 1e-12
            or abs(float(stored.get("length_multiplier", -1.0)) - length_multiplier)
            > 1e-12
            or sorted(prior) != sorted(int(i) for i in stored.get("evaluated", ()))
            or sorted(prior_invalid)
            != sorted(int(i) for i in stored.get("invalid", ()))
        ):
            return None, "sweep continuation does not match the frozen plan"
    else:
        if not np.allclose(
            center, np.asarray(kernel_incumbent, dtype=float), atol=1e-12
        ):
            return None, "a new sweep must be centered on the kernel incumbent"
        if prior or prior_invalid:
            return None, "a new sweep cannot claim prior coverage"
    if len(set(proposed)) != len(proposed) or any(
        index < 0 or index >= size for index in proposed
    ):
        return None, "sweep proposed indices are out of range or duplicated"
    if set(proposed) & (set(prior) | set(prior_invalid)):
        return None, "sweep proposes directions already covered or invalid-blocked"
    if len(resolved_points) != len(proposed):
        return None, "sweep proposed indices do not match the candidate count"
    for position, index in enumerate(proposed):
        expected = center + length * basis[index]
        if not np.allclose(
            np.asarray(resolved_points[position], dtype=float),
            expected,
            atol=1e-9,
        ):
            return None, "candidate points do not match the declared sweep plan"
    return (
        {
            "basis": basis,
            "center": center,
            "length": length,
            "size": size,
            "proposed": proposed,
            "prior": prior,
            "prior_invalid": prior_invalid,
        },
        None,
    )


@dataclass(frozen=True)
class AppliedDecision:
    """What executing one validated decision actually did.

    Produced only by :func:`apply_resolved_decision` — the single place a
    settled action becomes ledger records, a trust-region update, and a
    radius transition. Every sampling action and campaign step of a task
    episode goes through it, so the mechanics of evaluation order,
    truncation, the ratio test, and decision memory are shared.
    ``evaluations`` is a JSON-safe per-record account
    (eval_id, x, value, valid, cache_hit) suitable for returning truthfully
    to an agent.
    """

    ftarget_hit: bool
    improved: bool
    ratio: float | None
    evaluated: int
    requested: int
    cache_hits: int
    produced_eval_ids: tuple[int, ...]
    radius_update: Any
    evaluations: tuple[Mapping[str, Any], ...]
    #: Kernel-computed REALIZED poll-sweep summary for poll_set decisions
    #: (None otherwise): which directions produced valid values, whether the
    #: frozen basis is complete, and whether a positive-spanning no-descent
    #: claim is actually justified. Tool preflight annotations predict;
    #: this field is the recorded truth.
    poll_sweep: Mapping[str, Any] | None = None
    #: Kernel-realized account of the PHYSICAL move: the incumbent the step
    #: was measured from, the kernel-resolved parameters, the displacement
    #: actually evaluated (first evaluated candidate — the one the radius
    #: rule measures) with its norm, and the radius before/after with the
    #: update reason. Length parameters are multiples of the CURRENT
    #: radius, and that radius moves with success and failure, so the same
    #: multiplier is not the same physical step twice: this block is what
    #: makes the difference observable instead of inferable.
    realized_step: Mapping[str, Any] | None = None
    #: Accumulated kernel-owned SCALE state after this decision: how
    #: many decisions have passed without the radius changing, whether the
    #: settled action was an interior evaluated model step (None when it
    #: was not one), the current/initial/maximum radius, and the fraction
    #: of the evaluation budget spent. Reported, never acted on.
    scale_progress: Mapping[str, Any] | None = None
    wall_time_hit: bool = False
    #: Eval ids of re-measurements of a candidate whose first measurement was
    #: non-finite (``remeasure_nonfinite``).
    remeasured: tuple[int, ...] = ()


def _remeasure_nonfinite(outcome: Any, history: OptimizationHistory, budget: Any,
                         deadline: float | None) -> bool:
    """Measure this candidate once more before concluding from its failure?

    An objective can fail per CALL (a random NaN, a transient solver failure)
    rather than per point, so a fresh non-finite value or objective error is
    re-measured once at the same point, on the rule the trust-region campaign
    uses (``NonfiniteEvidence.retry_allowed``): while the run's own
    re-measurements have not shown failures to be persistent more often than
    transient. Only a point's first measurement is re-measured -- a point the
    ledger already held was itself a re-measurement -- and never when the
    budget or the deadline is spent, or when failure caching would answer
    the repeat from the cache.
    """

    record = outcome.record
    if outcome.cache_hit or record.status != "invalid":
        return False
    if budget.exhausted or (deadline is not None and time.monotonic() >= deadline):
        return False
    if history.find_cached(record.x) is not None:
        return False
    key = history.key(record.x)
    if sum(1 for other in history.records if history.key(other.x) == key) != 1:
        return False
    return nonfinite_evidence(history.records).retry_allowed


def apply_resolved_decision(
    *,
    state: OptimizationState,
    snapshot: SolverSnapshot,
    resolved: ResolvedDecision,
    transaction: EvaluationTransaction,
    budget: Any,
    counters: DecisionCounters,
    trust_region: TrustRegionState,
    radius_policy: Any,
    decision_memory: DecisionMemory,
    trace: "TraceWriter",
    options: SolverOptions,
    deadline: float | None = None,
    remeasure_nonfinite: bool = False,
) -> AppliedDecision:
    """Evaluate one validated decision and apply its single radius transition.

    With ``remeasure_nonfinite`` a candidate whose first measurement is
    non-finite (or raised) is measured once more at the same point before
    anything is concluded from it (see :func:`_remeasure_nonfinite`); both
    calls are ledger records and both spend budget. Kernel campaigns pass
    False: each method handles its own invalid values.
    """
    old_best = state.best_value
    # KERNEL-OWNED incumbent, copied before any commit. Snapshots are
    # reachable by in-process tools and can be forcibly mutated, so every
    # kernel judgment below — poll-center verification, ratio step norm,
    # boundary contact, restart step norm — measures against this copy,
    # never against snapshot.x_best. No snapshot fallback: decisions only
    # apply after the initial evaluation, so an empty history here is an
    # invariant violation and MUST raise.
    incumbent_before = state.best_x
    predicted, model_certified, realized_model_class = _model_evidence(
        state, snapshot, resolved, radius_policy
    )

    # The kernel owns evaluation order and truncation. Each candidate is
    # its own transaction, so the ledger stays exactly one record per
    # actual call regardless of batching.
    requested = len(resolved.points)
    allowed = min(requested, budget.remaining)
    if allowed < requested:
        counters.truncated_batches += 1
    if requested > 1:
        counters.batched_decisions += 1

    any_valid = False
    any_cache_hit = False
    any_real_evaluation = False
    ftarget_hit = False
    first_value: float | None = None
    # Facts about the FIRST candidate specifically — the one a model step
    # is scored on. `first_value` alone cannot distinguish a fresh call
    # from a cache hit, and the interior flag must not be published for a
    # step that spent nothing.
    first_evaluation_fresh = False
    first_evaluation_valid = False
    produced_eval_ids: list[int] = []
    # Every record in call order (what the agent is shown), and the final
    # measurement of each evaluated candidate (what the sweep is scored on).
    evaluations: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    remeasured: list[int] = []
    decision_cache_hits = 0
    wall_time_hit = False
    for index in range(allowed):
        if deadline is not None and time.monotonic() >= deadline:
            wall_time_hit = True
            if allowed == requested:
                counters.truncated_batches += 1
            allowed = index
            break
        if budget.exhausted:
            # A re-measurement spent the evaluation this candidate had.
            if allowed == requested:
                counters.truncated_batches += 1
            allowed = index
            break
        commits = [transaction.commit(
            resolved.points[index],
            decision_id=state.decision_id,
            source_tool=resolved.action.tool,
        )]
        if (
            remeasure_nonfinite
            and (state.invalid_evaluations + 1) < options.invalid_limit()
            and _remeasure_nonfinite(commits[0], state.history, budget, deadline)
        ):
            commits.append(transaction.commit(
                resolved.points[index],
                decision_id=state.decision_id,
                source_tool=resolved.action.tool,
            ))
            remeasured.append(int(commits[-1].record.eval_id))
        for position, outcome in enumerate(commits):
            record = outcome.record
            evaluations.append(
                {
                    "eval_id": int(record.eval_id),
                    "x": np.asarray(resolved.points[index], dtype=float).tolist(),
                    "value": float(record.value) if record.valid else None,
                    "valid": bool(record.valid),
                    "cache_hit": bool(outcome.cache_hit),
                    **({"nonfinite_retry": True,
                        "retry_of_eval_id": int(commits[0].record.eval_id)}
                       if position else {}),
                }
            )
            if outcome.cache_hit:
                counters.cache_hits += 1
                decision_cache_hits += 1
                any_cache_hit = True
            else:
                produced_eval_ids.append(int(record.eval_id))
                any_real_evaluation = True
                if not record.valid:
                    state.invalid_evaluations += 1
        candidates.append(evaluations[-1])
        outcome = commits[-1]
        record = outcome.record
        if index == 0:
            first_evaluation_fresh = not outcome.cache_hit
            first_evaluation_valid = bool(record.valid)
        if record.valid:
            any_valid = True
            if index == 0:
                first_value = float(record.value)
            if (
                options.ftarget is not None
                and not outcome.cache_hit
                and float(record.value) <= options.ftarget
            ):
                ftarget_hit = True
                break

    improved = any_real_evaluation and any_valid and state.best_value < old_best

    ratio = None
    hit_boundary = False
    if predicted is not None and first_value is not None:
        step_norm = float(
            np.linalg.norm(resolved.points[0] - incumbent_before)
        )
        hit_boundary = step_norm >= 0.99 * _step_cap(state)
        trust_region.last_step_norm = step_norm
        trust_region.hit_boundary = hit_boundary
        if predicted > 1e-14:
            ratio = float((old_best - first_value) / predicted)
        else:
            ratio = 1.0 if first_value < old_best else -1.0
        trust_region.record(
            ratio,
            eta_low=float(getattr(radius_policy, "eta_low", 0.1)),
            eta_high=float(getattr(radius_policy, "eta_high", 0.7)),
        )
    elif predicted is None:
        # A non-model decision breaks a run of failing model steps.
        # Without this the failure counter freezes and any policy that
        # branches on it gets stuck in whatever state it entered.
        trust_region.consecutive_failures = 0
        trust_region.consecutive_successes = 0

    # Kernel-owned poll-sweep advancement, computed from the ORDERED
    # per-candidate records: a direction is covered only when its candidate
    # produced a VALID value (fresh or cached) — budget-truncated or
    # invalid/non-finite results reveal nothing about descent along that
    # direction. The sweep dies on improvement (new incumbent = new
    # center), on any other decision, or on completion. Tool preflight
    # annotations are predictions; this block is the recorded truth.
    poll_sweep_incomplete = False
    poll_plan_rejected = False
    poll_complete_no_descent = False
    poll_nonspanning_complete = False
    poll_blocked_by_invalid = False
    realized_sweep: dict[str, Any] | None = None
    sweep_note = resolved.annotations.get("sweep")
    if resolved.action.tool == "poll_set":
        if not isinstance(sweep_note, Mapping):
            # A poll decision without a verifiable plan is an internal
            # protocol defect: no convergence evidence, and the radius is
            # HELD (never shrunk or grown on the strength of it).
            trust_region.poll_sweep = None
            poll_plan_rejected = True
            realized_sweep = {"plan_rejected": "poll decision carried no sweep plan"}
            sweep_note = None
    if resolved.action.tool == "poll_set" and isinstance(sweep_note, Mapping):
        stored_plan = trust_region.poll_sweep
        plan, plan_error = _validated_sweep_plan(
            sweep_note,
            resolved.points,
            incumbent_before,
            state.dimension,
            stored_plan,
        )
        if plan is None:
            # A lying or malformed poll plan is an internal protocol
            # defect: it must not hold-as-progress, shrink, or resize the
            # radius, and must never emit convergence evidence. The radius
            # is held with an explicit audited reason.
            trust_region.poll_sweep = None
            poll_plan_rejected = True
            realized_sweep = {"plan_rejected": plan_error}
        else:
            covered_now = [
                plan["proposed"][index]
                for index, record_view in enumerate(candidates)
                if index < len(plan["proposed"]) and record_view["valid"]
            ]
            # Deterministic rule: an invalid value along a direction at this
            # frozen center/length is permanent — the direction is BLOCKED,
            # never re-proposed. (Budget-truncated indices are neither
            # covered nor blocked and stay legitimately remaining.)
            invalid_now = [
                plan["proposed"][index]
                for index, record_view in enumerate(candidates)
                if index < len(plan["proposed"]) and not record_view["valid"]
            ]
            covered = sorted(set(plan["prior"]) | set(covered_now))
            invalid_all = sorted(set(plan["prior_invalid"]) | set(invalid_now))
            size = plan["size"]
            complete = len(covered) >= size
            blocked = (
                not complete and len(covered) + len(invalid_all) >= size
            )
            spans = _positively_spans(plan["basis"])
            poll_complete_no_descent = complete and not improved and spans
            poll_nonspanning_complete = complete and not improved and not spans
            poll_blocked_by_invalid = blocked and not improved
            if improved or complete or blocked:
                # A blocked sweep can never complete validly: it ends here
                # with an audited hold, and the agent must change length or
                # strategy rather than burn budget re-evaluating known
                # invalid directions.
                trust_region.poll_sweep = None
            else:
                trust_region.poll_sweep = {
                    "basis_name": sweep_note.get("basis_name"),
                    "basis_realized": sweep_note.get("basis_realized"),
                    "basis": [list(row) for row in plan["basis"]],
                    "center": [float(v) for v in plan["center"]],
                    "length": plan["length"],
                    "length_multiplier": float(
                        sweep_note.get("length_multiplier", 0.0)
                    ),
                    "size": size,
                    "evaluated": covered,
                    "invalid": invalid_all,
                }
                poll_sweep_incomplete = True
            realized_sweep = {
                "basis_name": sweep_note.get("basis_name"),
                "basis_realized": sweep_note.get("basis_realized"),
                "size": size,
                "covered_indices": covered,
                "covered_valid": len(covered),
                "invalid_indices": invalid_all,
                "blocked_by_invalid": bool(blocked),
                "directions_remaining": max(
                    0, size - len(covered) - len(invalid_all)
                ),
                "full_basis_evaluated": complete,
                "complete_unsuccessful_poll": bool(complete and not improved),
                # Both computed from the KERNEL-VERIFIED basis geometry,
                # never from a tool label. The geometric statement and the
                # convergence statement are DIFFERENT claims: no-descent
                # evidence additionally requires the complete poll to have
                # been unsuccessful.
                "positive_spanning_evaluated": bool(complete and spans),
                "no_descent_evidence": bool(
                    complete and not improved and spans
                ),
                "center": [float(v) for v in plan["center"]],
                "length": plan["length"],
                "sweep_active_after": trust_region.poll_sweep is not None,
                "invalidated_by_improvement": bool(improved),
            }
            if complete and not improved:
                # What the completed unsuccessful poll actually showed:
                # evidence about THESE basis directions at THIS finite
                # length — never generic stationarity. And the choices it
                # opens, listed without the kernel picking any of them.
                realized_sweep["evidence_scope"] = {
                    "basis_realized": realized_sweep["basis_realized"],
                    "size": size,
                    "length": plan["length"],
                    "statement": (
                        f"no descent among these {size} "
                        f"{realized_sweep['basis_realized']} directions at "
                        f"length {plan['length']:.6g} from this center; this "
                        "is basis- and scale-specific evidence — it does not "
                        "cover directions between the basis vectors or other "
                        "scales"
                    ),
                }
                realized_sweep["post_no_descent_options"] = [
                    "read_diagnostic directional_evidence: mechanical "
                    "successful-displacement direction/rotation evidence "
                    "from the ledger",
                    "poll_set basis=model_aligned or orthogonal_random: "
                    "rotated directions the completed basis did not cover",
                    "direction_step reference=last_successful_step or "
                    "custom: follow or refine the observed improving "
                    "direction",
                    "the same basis at a smaller length",
                    "model_step only if local_model credibility is "
                    "supported by realized ratios",
                ]
    else:
        trust_region.poll_sweep = None

    first_step_norm = (
        float(np.linalg.norm(np.asarray(resolved.points[0], dtype=float) - incumbent_before))
        if resolved.points
        else None
    )
    if resolved.radius_rule is not None:
        # A kernel method's own radius schedule (engine/methods.RadiusRule),
        # applied here so there is still exactly one transition per decision
        # and it is computed from kernel-owned facts: the realized ratio, the
        # kernel-measured step norm, improvement and validity.
        new_radius, rule_reason = resolved.radius_rule.apply(
            state.radius,
            ratio=ratio,
            step_norm=first_step_norm,
            improved=improved,
            evaluation_valid=any_valid,
        )
        new_radius = float(min(max(new_radius, options.rhoend),
                               radius_policy.max_multiplier * state.initial_radius))
        update = RadiusUpdate(
            old=state.radius, new=new_radius, reason=rule_reason,
            geometry_move=False, ratio=ratio,
        )
    else:
        update = radius_policy.update(
        radius=state.radius,
        initial_radius=state.initial_radius,
        rhoend=options.rhoend,
        improved=improved,
        evaluation_valid=any_valid,
        source_tool=resolved.action.tool,
        # True only when the decision consumed no budget at all. The old
        # condition compared against validity, and a cached record is
        # always valid, so this flag was permanently False and every
        # branch behind it was unreachable.
        cache_hit=any_cache_hit and not any_real_evaluation,
        **(
            {
                "ratio": ratio,
                "hit_boundary": hit_boundary,
                "model_certified": model_certified,
                "poll_sweep_incomplete": poll_sweep_incomplete,
                "poll_plan_rejected": poll_plan_rejected,
                "poll_complete_no_descent": poll_complete_no_descent,
                "poll_nonspanning_complete": poll_nonspanning_complete,
                "poll_blocked_by_invalid": poll_blocked_by_invalid,
                "step_norm": float(
                    np.linalg.norm(
                        np.asarray(resolved.points[0], dtype=float)
                        - incumbent_before
                    )
                )
                if resolved.points
                else None,
            }
            if _accepts_ratio(radius_policy)
            else {}
        ),
        )
    state.radius = update.new
    decision_memory.append(
        decision_id=state.decision_id,
        decided_by=resolved.decided_by,
        fallback_kind=resolved.fallback_kind,
        tool=resolved.action.tool,
        parameters=resolved.action.parameters,
        purpose=resolved.action.purpose,
        rationale=resolved.action.rationale,
        errors=resolved.errors,
        eval_ids=produced_eval_ids,
        cache_hits=decision_cache_hits,
        improved=improved,
        ratio=ratio,
        model_class=realized_model_class,
        radius_reason=update.reason,
        radius_after=update.new,
    )
    trace.event(
        "transition",
        {
            "decision_id": state.decision_id,
            "radius": update.to_dict(),
            "batch": {
                "requested": requested,
                "evaluated": allowed,
                "truncated_from": requested if allowed < requested else None,
            },
            "predicted_reduction": predicted,
            "ratio": ratio,
            "model_certified": model_certified,
            # Kernel-REALIZED sweep state, so the trace is auditable on its
            # own: without this only the tool's preflight annotation would
            # survive into the record.
            "poll_sweep": realized_sweep,
            "campaign": dict(resolved.campaign) if resolved.campaign else None,
            **({"nonfinite_remeasured": list(remeasured)} if remeasured else {}),
            "radius_rule": (
                resolved.radius_rule.to_dict()
                if resolved.radius_rule is not None and hasattr(resolved.radius_rule, "to_dict")
                else None
            ),
        },
    )
    # What PHYSICALLY happened, measured by the kernel against its own
    # incumbent copy — never from a tool annotation. The displacement is
    # the first evaluated candidate's, which is exactly the one the radius
    # rule scored; with nothing evaluated (budget truncation) it is None
    # rather than invented.
    first_point = None
    for record in evaluations:
        first_point = np.asarray(record["x"], dtype=float)
        break
    displacement = None if first_point is None else first_point - incumbent_before
    realized_step = {
        "reference_point": [float(v) for v in incumbent_before],
        "requested_parameters": dict(resolved.resolved_parameters),
        "displacement": (
            None if displacement is None else [float(v) for v in displacement]
        ),
        "displacement_norm": (
            None if displacement is None else float(np.linalg.norm(displacement))
        ),
        "radius_before": float(update.old),
        "radius_after": float(update.new),
        "radius_update_reason": str(update.reason),
    }

    # Accumulated scale state, folded AFTER the radius update so the
    # counter reflects this decision's transition. Whether boundary
    # contact was MEASURED is the kernel's own judgement, from the
    # policy's model-move test and the first candidate's own outcome —
    # never a tool's claim about itself, and never a bare "did anything
    # land in `evaluations`", which a cache hit also satisfies.
    measured = boundary_contact_measured(
        is_model_action=bool(
            hasattr(radius_policy, "is_model_move")
            and radius_policy.is_model_move(resolved.action.tool)
        ),
        first_evaluation_fresh=first_evaluation_fresh,
        first_evaluation_valid=first_evaluation_valid,
        kernel_model_available=predicted is not None,
    )
    trust_region.record_scale_progress(
        radius_before=float(update.old),
        radius_after=float(update.new),
        initial_radius=float(state.initial_radius),
        boundary_contact_measured=measured,
        hit_boundary=bool(hit_boundary),
    )
    scale_progress = trust_region.scale_progress(
        initial_radius=float(state.initial_radius),
        radius_now=float(state.radius),
        nfev=int(budget.nfev),
        maxfev=int(budget.maxfev),
    )

    return AppliedDecision(
        ftarget_hit=ftarget_hit,
        improved=improved,
        ratio=ratio,
        evaluated=allowed,
        requested=requested,
        cache_hits=decision_cache_hits,
        produced_eval_ids=tuple(produced_eval_ids),
        radius_update=update,
        evaluations=tuple(evaluations),
        poll_sweep=realized_sweep,
        realized_step=realized_step,
        scale_progress=scale_progress,
        wall_time_hit=wall_time_hit,
        remeasured=tuple(remeasured),
    )


def _build_summary(
    *,
    state: OptimizationState,
    status: int,
    counters: DecisionCounters,
    meter: MeteredTextModel | None,
    callback_error: str | None,
    rhoend_restarts_used: int = 0,
    external: Mapping[str, Any] | None = None,
    agent_memory: "AgentMemoryStore | None" = None,
) -> dict[str, Any]:
    best_x, best_value = _best_or_none(state.history)
    decisions = counters.decisions
    return {
        "run_id": state.run_id,
        "status": status,
        "message": STATUS_MESSAGES[status],
        # 7 (agent finalized) is a deliberate, clean ending like a callback
        # stop; 8 (wall time) is a hard-limit termination like status 1.
        # 7 stays a success: maxfev is an UPPER BOUND, so an agent that
        # finalizes early has reached a legitimate stopping condition, and the
        # public API must not redefine that. What was missing is not a
        # different verdict but a different field -- `completion_quality` and
        # `comparable_under_budget` say whether the budget was spent, which is
        # what an experiment needs and what `success` was being misread as.
        #
        # 11 is excluded, and only 11: an episode whose tool calls were mostly
        # rejected did not choose to stop, it was unable to continue.
        "success": status in {0, 2, 5, 7},
        "nfev": state.budget.nfev,
        "ledger_length": len(state.history),
        "best_value": best_value,
        "best_x": best_x,
        "nit": state.decision_id,
        "agent_calls": state.agent_calls,
        "final_radius": state.radius,
        "rhoend_restarts_used": rhoend_restarts_used,
        "decisions": counters.decisions,
        "decisions_by_source": dict(counters.by_source),
        "fallback_count": counters.fallbacks,
        "invalid_action_count": counters.invalid_actions,
        "cache_hits": counters.cache_hits,
        "batched_decisions": counters.batched_decisions,
        "truncated_batches": counters.truncated_batches,
        "fallback_rate": (counters.fallbacks / decisions) if decisions > 0 else 0.0,
        "invalid_action_rate": (counters.invalid_actions / decisions) if decisions > 0 else 0.0,
        "model": meter.accounting.to_dict() if meter is not None else None,
        "external": (
            dict(external) if external is not None else None
        ),
        # Final agent notebook, bounded by construction. Audit surface only:
        # nothing in the kernel reads it back.
        "agent_memory": (
            agent_memory.to_dict()
            if agent_memory is not None and (agent_memory.writes or agent_memory.deletes)
            else None
        ),
        "callback_error": callback_error,
    }


