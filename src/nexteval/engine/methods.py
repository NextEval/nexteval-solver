"""Kernel-owned method campaigns: bounded, reported, agent-parameterised.

A campaign is the mechanical part of an optimization method -- the part a
fixed algorithm does better than a language model deciding one point at a
time -- run for an agent-chosen number of evaluations with agent-chosen
settings, and reported step by step. The agent chooses *which* method, *how
long*, *from what state* and *when to switch*; the method chooses the points.

Every point a method proposes goes through the same kernel path as an agent
action: validation against kernel-owned state, the evaluation transaction,
one radius transition per decision, decision memory and trace events. Two
things only a method may attach to a decision, and no agent argument can:

- a **kernel-computed predicted reduction** (from the model the method built
  itself), which feeds the ratio test; and
- a **radius rule** (:class:`RadiusRule`), which the kernel applies after the
  evaluation to move its radius the way the method's theory prescribes
  (Powell's two-radius scheme for the trust region, expansion on a successful
  line-search step, shrink after a complete unsuccessful poll).

Methods keep their state for the campaign and write continuation state to
the :class:`~nexteval.engine.method_book.MethodBook` when they finish, so a
later campaign can resume. Nothing here reads the objective, the budget, the
trace or the options beyond the frozen numbers it is constructed with.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from nexteval.numerics.bases import (
    maximal_positive_basis,
    minimal_positive_basis,
    orthogonal_random_basis,
)
from nexteval.numerics.linesearch import LineSearch
from nexteval.numerics.mfn import MFNSystem, poisedness_over_ball
from nexteval.numerics.model import PolynomialModel, _features, parameter_count, readonly
from nexteval.numerics.structure import newton_step, quadratic_consistency
from nexteval.numerics.surrogate import (
    PREDICTIVE_RELATIVE_ERROR,
    fit_global_surrogate,
    minimum_points,
    surrogate_candidates,
)
from nexteval.numerics.trust_region import trust_region_step

from .analysis_sandbox import DEFAULT_TIMEOUT_S, ledger_data, run_analysis_code
from .history import NonfiniteEvidence, nonfinite_evidence
from .method_book import MethodBook

CAMPAIGN_KINDS: tuple[str, ...] = (
    "run_trust_region",
    "run_line_search",
    "run_poll_sweep",
    "run_coordinate_search",
    "newton_jump",
    "run_geometry_rebuild",
)

#: Powell's ratio thresholds and the poisedness limit above which a geometry
#: step is taken instead of another model step.
ETA_LOW = 0.1
ETA_HIGH = 0.7
POISEDNESS_LIMIT = 10.0


#: A set value is EXTREME when it deviates from the set's best value by more
#: than this factor times the set's median deviation. Interpolating such a
#: value erases the structure of every other point: on a flat valley beside
#: an exponential wall, one evaluation at f = 1e13 over a set whose other
#: values differ by 1e-4 makes the determined quadratic useless everywhere
#: except at the wall point, and each recovery was measured at 12-15
#: evaluations of alternating failed steps and geometry repairs. The factor
#: is six decades above anything a quadratic produces over a set the far-
#: point rules allow (a spree trail spanning three decades of distances
#: measures ~2.6e3); it fires only on genuinely non-polynomial excursions.
EXTREME_DEVIATION_FACTOR = 1e6



def _robust_deviation_scale(values: np.ndarray) -> float:
    """Median absolute deviation of set values from the set's best value.

    The scale a quadratic model of THIS set should be judged against: half
    the points sit within it by construction, so it survives any single
    astronomic value, which is exactly when it is needed.
    """

    values = np.asarray(values, dtype=float)
    if values.size < 2:
        return 0.0
    deviations = np.abs(values - float(np.min(values)))
    deviations = deviations[deviations > 0.0]
    if deviations.size == 0:
        return 0.0
    return float(np.median(deviations))


def _extreme_mask(values: np.ndarray) -> np.ndarray:
    """Which set values are extreme relative to the robust deviation scale."""

    values = np.asarray(values, dtype=float)
    scale = _robust_deviation_scale(values)
    if scale <= 0.0 or not np.isfinite(scale):
        return np.zeros(values.shape, dtype=bool)
    return (values - float(np.min(values))) > EXTREME_DEVIATION_FACTOR * scale


class MethodError(ValueError):
    """A method cannot start in this state (a precondition). Nothing spent."""


# ----------------------------------------------------------------- rules
@dataclass(frozen=True)
class RadiusRule:
    """How the kernel moves its radius after a method step.

    ``kind``:
      ``hold``          leave the radius alone;
      ``trust_region``  Powell's update from the realized ratio and step norm,
                        bounded below by the resolution ``rho``;
      ``expand_on_success``  a successful step of length ``value`` raises the
                        radius to at least half of it, otherwise hold;
      ``set``           set the radius to ``value`` (bounded by the floor/cap).
      ``shrink_on_failure`` set after a valid failure; a success raises the
                        radius to at least ``value`` (half the poll length).
    """

    kind: str = "hold"
    value: float | None = None
    rho: float | None = None
    cap: float | None = None
    floor: float | None = None

    def apply(
        self,
        old: float,
        *,
        ratio: float | None,
        step_norm: float | None,
        improved: bool,
        evaluation_valid: bool,
    ) -> tuple[float, str]:
        floor = float(self.floor if self.floor is not None else 0.0)
        cap = float(self.cap) if self.cap is not None else float("inf")
        rho = float(self.rho) if self.rho is not None else floor

        def bound(value: float) -> float:
            return float(min(cap, max(max(floor, rho), value)))

        if self.kind == "hold":
            return float(old), "method_hold"
        if self.kind == "set":
            return bound(float(self.value if self.value is not None else old)), "method_set"
        if self.kind == "shrink_on_failure":
            if evaluation_valid and improved and self.value is not None:
                return bound(max(old, float(self.value))), "method_success_expand"
            if evaluation_valid and not improved:
                return bound(float(self.value if self.value is not None else old)), "method_poll_unsuccessful"
            return float(old), "method_hold"
        if self.kind == "expand_on_success":
            if improved and self.value is not None:
                return bound(max(old, 0.5 * float(self.value))), "method_success_expand"
            return float(old), "method_hold"
        if self.kind == "trust_region":
            if not evaluation_valid:
                return bound(0.5 * old), "method_tr_invalid"
            if ratio is None or step_norm is None:
                return float(old), "method_tr_unscored_hold"
            # Powell's NEWUOA update (2004), including the halving in the
            # high-ratio branch: a short successful step still lets the
            # region shrink toward the scale the steps are actually taken at,
            # which keeps the interpolation set spread on the same scale.
            # (Two alternatives were tried and rejected: COBYQA's sqrt(2)
            # growth cap starves campaigns that must re-expand a collapsed
            # radius, and a rule raising rho to delta/8 on successful
            # expansion, meant to re-arm the end-of-resolution test after a
            # spree, helped on curved valleys but cost elsewhere. The
            # doubling stays as Powell wrote it.)
            if ratio < ETA_LOW:
                new, reason = 0.5 * step_norm, "method_tr_ratio_low"
            elif ratio < ETA_HIGH:
                new, reason = max(0.5 * old, step_norm), "method_tr_ratio_acceptable"
            else:
                new, reason = max(0.5 * old, 2.0 * step_norm), "method_tr_ratio_high"
            new = bound(new)
            if new <= 1.5 * rho:
                new = max(rho, floor)
            return float(min(new, cap)), reason
        raise ValueError(f"unknown radius rule {self.kind!r}")

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "value": self.value, "rho": self.rho,
                "cap": self.cap, "floor": self.floor}


@dataclass(frozen=True)
class MethodStep:
    points: tuple[np.ndarray, ...]
    label: str
    note: Mapping[str, Any] = field(default_factory=dict)
    predicted_reduction: float | None = None
    model_certified: bool = True
    radius_rule: RadiusRule = field(default_factory=RadiusRule)


@dataclass(frozen=True)
class MethodStop:
    reason: str
    note: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MethodContext:
    """The frozen numbers a method is constructed with. No live objects."""

    dimension: int
    rhoend: float
    initial_radius: float
    max_step_multiplier: float
    rng: np.random.Generator
    #: ``run_analysis`` predefines ``fit_poly`` and ``suggest`` for the code.
    analysis_helpers: bool = True
    #: ``run_analysis`` code cannot import scipy even when it is installed.
    analysis_block_scipy: bool = False


def _valid_views(snapshot) -> dict[int, Any]:
    """Distinct valid points by eval id, the incumbent representing its own.

    Keyed on first measurements alone, an incumbent that re-measured a known
    point was missing from the very set it centres (see ``LedgerView.distinct``).
    """

    return {int(view.eval_id): view for view in snapshot.history.distinct()}


def _incumbent_id(snapshot) -> int:
    best = snapshot.history.best()
    return int(best.eval_id)


def _measured_point(snapshot, eval_id: Any) -> np.ndarray | None:
    """Where a valid measurement was taken, whichever one represents the point."""

    for view in snapshot.history.valid(unique=False):
        if view.eval_id == eval_id:
            return np.asarray(view.x, dtype=float)
    return None


def _point_key(x: Any) -> bytes:
    return np.ascontiguousarray(np.asarray(x, dtype=np.float64)).tobytes()


def _nonfinite_evidence(snapshot) -> NonfiniteEvidence:
    return nonfinite_evidence(snapshot.history.records())


#: A resolution is noise-limited when the values the region holds within twice
#: its resolution span less than this many noise standard deviations: the
#: next resolution, a tenth of this one, would see about a hundredth of the
#: spread, a few deviations, and its ratio tests would compare noise.
#: Measured on the noisy bench: 3 / 10 / 30 / 100 / 300 / 1000 deviations
#: scored 0.603 / 0.631 / 0.643 / 0.645 / 0.653 / 0.654.
NOISE_SPREAD_FACTOR = 300.0

#: The first replicate waits until the region resolves differences below this
#: fraction of ``max(1, |f_best|)``.
REPLICATE_SPREAD_FRACTION = 1e-2


def _replicate_noise(snapshot) -> tuple[int, float]:
    """``(replicated points, pooled standard deviation)`` of repeated valid
    measurements. A deterministic objective returns the same value at the
    same point, so any spread is observation noise."""

    groups: dict[bytes, list[float]] = {}
    for record in snapshot.history.records():
        if record.valid:
            groups.setdefault(_point_key(record.x), []).append(float(record.value))
    squares = 0.0
    freedom = 0
    replicated = 0
    for values in groups.values():
        if len(values) < 2:
            continue
        replicated += 1
        squares += float(np.sum((np.asarray(values) - np.mean(values)) ** 2))
        freedom += len(values) - 1
    return replicated, (float(np.sqrt(squares / freedom)) if freedom else 0.0)


def _copy_noise(state: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(state)
    out["center"] = readonly(np.array(state["center"], dtype=float))
    return out


def _local_quadratic(snapshot, center: np.ndarray, count: int, scale: float):
    """Least-squares quadratic over the valid measurements within twice
    ``scale`` of ``center``, and at least the ``count`` nearest (every
    measurement, replicates included: under noise each one is information).
    Returns ``(gradient, hessian, points_used)`` at ``center`` in true
    coordinates, or ``None`` when underdetermined."""

    records = [record for record in snapshot.history.records() if record.valid]
    if not records:
        return None
    points = np.array([record.x for record in records], dtype=float)
    values = np.array([float(record.value) for record in records], dtype=float)
    n = points.shape[1]
    p = parameter_count("quadratic", n)
    distances = np.linalg.norm(points - center, axis=1)
    order = np.argsort(distances, kind="stable")
    order = order[:max(count, int(np.sum(distances <= 2.0 * scale)))]
    if order.size < p + 1:
        return None
    offsets = (points[order] - center) / scale
    design = _features(offsets, "quadratic")
    coefficients, _, rank, _ = np.linalg.lstsq(design, values[order], rcond=None)
    if rank < p or not np.all(np.isfinite(coefficients)):
        return None
    gradient = coefficients[1:n + 1] / scale
    hessian = np.diag(coefficients[n + 1:2 * n + 1])
    position = 2 * n + 1
    for i in range(n):
        for j in range(i + 1, n):
            hessian[i, j] = hessian[j, i] = coefficients[position]
            position += 1
    return gradient, hessian / scale ** 2, int(order.size)


def _last_successful_step(snapshot) -> np.ndarray | None:
    best_so_far = float("inf")
    previous: np.ndarray | None = None
    improvement: np.ndarray | None = None
    for view in snapshot.history.records():
        if not view.valid:
            continue
        value = float(view.value)
        if value < best_so_far:
            if previous is not None:
                improvement = np.asarray(view.x, dtype=float) - previous
            best_so_far = value
            previous = np.asarray(view.x, dtype=float)
    return improvement


def _unit(vector: np.ndarray, what: str) -> np.ndarray:
    array = np.asarray(vector, dtype=float).ravel()
    norm = float(np.linalg.norm(array))
    if not np.isfinite(norm) or norm <= 1e-14:
        raise MethodError(f"{what} has zero or non-finite length")
    return array / norm


def _weak_direction(offsets: np.ndarray, dimension: int, fallback_index: int) -> np.ndarray:
    """Unit direction least represented by the rows of ``offsets``."""

    if offsets.size == 0 or offsets.shape[0] == 0:
        unit = np.zeros(dimension)
        unit[fallback_index % dimension] = 1.0
        return unit
    _, _, right = np.linalg.svd(np.atleast_2d(offsets), full_matrices=True)
    candidate = right[-1]
    norm = float(np.linalg.norm(candidate))
    if norm <= 1e-14:
        unit = np.zeros(dimension)
        unit[fallback_index % dimension] = 1.0
        return unit
    return candidate / norm


def analysis_scale(snapshot) -> float:
    """A scale for whole-sample analyses that survives a collapsed radius.

    Fits normalised by the kernel radius alone become numerically meaningless
    once that radius has fallen many orders of magnitude below the spread of
    the sample (offsets of 1e10 in the design). The median distance from the
    incumbent to its nearest 2n+1 neighbours is the scale the sample actually
    has; the radius is used only when it is larger.
    """

    views = list(snapshot.history.valid(unique=True))
    n = snapshot.dimension
    radius = max(float(snapshot.radius), np.finfo(float).tiny)
    if len(views) < 2:
        return radius
    center = np.asarray(snapshot.x_best, dtype=float)
    distances = np.sort(np.linalg.norm(np.array([v.x for v in views]) - center, axis=1))
    distances = distances[distances > 0.0][: 2 * n + 1]
    if distances.size == 0:
        return radius
    return float(max(radius, np.median(distances)))


def curvature_model(snapshot, book: MethodBook, *, prefer: str = "auto") -> tuple[PolynomialModel | None, dict[str, Any]]:
    """The best quadratic picture the kernel currently has, and where it came from.

    Preference order for ``auto``: a determined least-squares quadratic over
    the whole distinct sample; else the minimum-Frobenius interpolant over
    the nearest ``2n+1`` points carrying the trust-region campaign's Hessian.
    Pure read of the snapshot and the book.
    """

    n = snapshot.dimension
    # The kernel's shared sample (distinct valid points, nearest first): the
    # same rows in the same order as the trust region's consistency stop, so
    # the two never disagree by rounding on a fit the other took as decided.
    points, values = snapshot.numerics.sample()
    points = np.asarray(points, dtype=float)
    values = np.asarray(values, dtype=float)
    count = int(points.shape[0])
    center = np.asarray(snapshot.x_best, dtype=float)
    scale = analysis_scale(snapshot)
    p = parameter_count("quadratic", n)
    if prefer in ("auto", "quadratic") and count >= p + 1:
        consistency = quadratic_consistency(points, values, center, scale, radius=snapshot.radius)
        if consistency.checked and consistency.newton_point is not None:
            # The model object IS the analysis' fit, re-expanded at the incumbent.
            model = _model_from_consistency(consistency, center)
            if model is not None:
                return model, {"source": "quadratic_ls", "consistent": consistency.consistent,
                               "relative_residual": consistency.relative_residual,
                               "sample_count": count,
                               "gradient_norm": consistency.gradient_norm_at_incumbent,
                               "regularised": consistency.regularised}
        if prefer == "quadratic":
            return None, {"source": None, "reason": "the least-squares quadratic is not determined"}
    if prefer in ("auto", "mfn_quadratic") and count >= n + 1:
        take = min(count, 2 * n + 1)
        entry = book.get("trust_region") or {}
        h_prev = entry.get("hessian")
        system = MFNSystem(points[:take], center, scale)
        model, report = system.fit(values[:take], hessian_prev=h_prev)
        if model is not None and report.usable:
            return model, {"source": "mfn_quadratic", "sample_count": int(take),
                           "carried_hessian": h_prev is not None,
                           "condition": report.condition}
    return None, {"source": None, "reason": "no usable quadratic model: fewer than n+1 poised points"}


def _model_from_consistency(consistency, center) -> PolynomialModel | None:
    """The whole-sample regression quadratic as a model object at the incumbent."""

    if consistency.gradient is None or consistency.hessian is None:
        return None
    if not (np.all(np.isfinite(consistency.gradient)) and np.all(np.isfinite(consistency.hessian))):
        return None
    from nexteval.numerics.model import readonly

    return PolynomialModel(
        center=readonly(np.asarray(center, dtype=float)),
        constant=float(consistency.value_at_incumbent),
        gradient=readonly(np.asarray(consistency.gradient, dtype=float)),
        hessian=readonly(np.asarray(consistency.hessian, dtype=float)),
        model_class="quadratic",
    )


# ----------------------------------------------------------------- continuation
#: Schema of the private trust-region continuation. A state written under
#: another version is never restored: the campaign rebuilds instead.
TRUST_REGION_CONTINUATION_VERSION = "nexteval.trust-region-continuation/1"

#: Agent parameters that define the method. The slice length
#: (``max_evaluations``) and the reset-only radius arguments are not among
#: them: a pause may be followed by a slice of any length.
_TRUST_REGION_METHOD_PARAMETERS = ("npt", "stall_limit", "poisedness_limit", "resolution_floor")

_REBUILT = ("saved radius, resolution, curvature and set are reused; "
            "counters and random stream restart")


@dataclass(frozen=True)
class TrustRegionContinuation:
    """Private numerical state of a trust-region campaign at its last step.

    Kernel-internal and never part of the agent-visible method book: it holds
    the random-stream state and a model object. It is restored only when the
    campaign was PAUSED at its evaluation cap and nothing happened since (see
    ``TrustRegionMethod._continue_paused``). Every other case takes the
    rebuild path, which reuses the public entry and restarts the rest.
    """

    version: str
    ended_by: str
    parameters: tuple[tuple[str, Any], ...]
    requested: tuple[tuple[str, Any], ...]
    # -- where the run stood when the campaign ended
    nfev: int
    decision_id: int
    campaigns: int
    incumbent_id: int
    kernel_radius: float
    # -- what the next step depends on
    delta: float
    rho: float
    hessian: np.ndarray | None
    y_ids: tuple[int, ...]
    reanchored: bool
    failures: int
    model_steps: int
    build_steps: int
    geometry_steps: int
    pending_geometry_check: bool
    recent_accuracy: tuple[float, ...]
    geometry_after_short: int
    consistency_check_at: int
    last_model: PolynomialModel | None
    pending_stop: MethodStop | None
    rng_state: Mapping[str, Any]
    pending_retry: Mapping[str, Any] | None = None
    noise_mode: Mapping[str, Any] | None = None
    pending_replicate: bool = False
    reduce_after_replicate: bool = False
    replicates_proposed: int = 0


# ----------------------------------------------------------------- base
class Method:
    family: str = ""
    kind: str = ""
    #: A family whose steps never use the kernel scale keeps it at rhoend.
    holds_scale: bool = False

    def __init__(self, params: Mapping[str, Any], context: MethodContext) -> None:
        self.params = dict(params)
        self.context = context
        self.steps: list[dict[str, Any]] = []
        self.evaluations = 0
        self._stop: MethodStop | None = None
        #: Why the campaign loop ended; the episode sets it before ``finish``.
        self.ended_by: str | None = None
        #: Did ``start`` continue a paused campaign exactly?
        self.exact_resume = False

    # -- lifecycle ----------------------------------------------------------
    def start(self, snapshot, book: MethodBook) -> None:
        raise NotImplementedError

    def next(self, snapshot) -> MethodStep | MethodStop:
        raise NotImplementedError

    def observe(self, step: MethodStep, applied: Any, snapshot_after) -> None:
        raise NotImplementedError

    def finish(self, book: MethodBook, snapshot) -> dict[str, Any]:
        return {}

    # -- helpers ------------------------------------------------------------
    def _record(self, step: MethodStep, applied: Any, **extra: Any) -> dict[str, Any]:
        first = applied.evaluations[0] if applied.evaluations else None
        record = {
            "label": step.label,
            "eval_id": None if first is None else first["eval_id"],
            "value": None if first is None else first["value"],
            "improved": bool(applied.improved),
            "ratio": applied.ratio,
            "radius_after": float(applied.radius_update.new),
            "radius_reason": str(applied.radius_update.reason),
            "cache_hit": bool(first is not None and first["cache_hit"]),
        }
        record.update(extra)
        self.steps.append(record)
        self.evaluations += int(len(applied.produced_eval_ids))
        return record

    def cap(self) -> float:
        return self.context.max_step_multiplier * self.context.initial_radius


# ----------------------------------------------------------------- trust region
class TrustRegionMethod(Method):
    """Powell-style model-based trust region with a minimum-Frobenius model.

    Two radii: ``delta`` (the trust region, moved by the ratio test) and
    ``rho`` (the resolution, reduced only when a short step says the current
    resolution is exhausted). Geometry steps replace the worst-poised point
    when the model's Lagrange polynomials exceed the poisedness limit inside
    the region or a point drifted beyond twice the radius.
    """

    family = "trust_region"
    kind = "run_trust_region"

    def start(self, snapshot, book: MethodBook) -> None:
        n = snapshot.dimension
        p = parameter_count("quadratic", n)
        npt = str(self.params.get("npt", "auto"))
        if npt == "auto":
            # Powell's 2n+1 (NEWUOA's recommendation) in every dimension.
            npt = "standard"
        target = {"minimal": n + 2, "standard": 2 * n + 1, "full": p}[npt]
        self.npt = int(max(n + 2, min(target, p)))
        self.npt_choice = npt
        self._consistency_check_at = 0
        self.stall_limit = int(self.params.get("stall_limit", 2 * n + 1))
        self.poisedness_limit = float(self.params.get("poisedness_limit", POISEDNESS_LIMIT))
        entry = book.get("trust_region")
        self._book_newton = book.get("newton")
        continuation = str(self.params.get("continuation", "auto"))
        resume = continuation == "resume" or (continuation == "auto" and entry is not None)
        floor = max(float(self.params.get("resolution_floor", 0.0) or 0.0), float(self.context.rhoend))
        self.rho_floor = floor
        views = _valid_views(snapshot)
        self.reanchored = False
        if resume and entry is not None:
            self.delta = float(entry.get("delta", snapshot.radius))
            self.rho = float(entry.get("rho", self.delta))
            h_prev = entry.get("hessian")
            self.h_prev = None if h_prev is None else np.asarray(h_prev, dtype=float)
            self.y_ids = [int(i) for i in entry.get("y_ids", ()) if int(i) in views]
            self.resumed = True
            # Re-anchor: when another campaign (a line search, a jump, a
            # restart) moved the incumbent far from the saved centre, the
            # saved set is a cloud of far points that would be replaced one
            # geometry step at a time. Keep the curvature, rebuild the set
            # around the new incumbent at the larger of the saved and the
            # kernel radius, and let the build steps do it in n evaluations.
            # By id over every measurement: a saved centre that re-measured
            # its point is a view key only while it is the incumbent.
            saved_center = _measured_point(snapshot, entry.get("center_eval_id"))
            if saved_center is not None:
                moved = float(np.linalg.norm(
                    saved_center - np.asarray(snapshot.x_best, dtype=float)))
                if moved > 2.0 * max(self.delta, float(snapshot.radius)):
                    self.delta = max(self.delta, float(snapshot.radius), 0.25 * moved)
                    self.rho = min(self.rho, self.delta)
                    self.y_ids = []
                    self.reanchored = True
        else:
            factor = float(self.params.get("radius_factor", 1.0))
            reference = str(self.params.get("radius_reference", "current_radius"))
            if reference == "initial_radius":
                base = float(self.context.initial_radius)
            elif reference == "history_spread":
                base = max(analysis_scale(snapshot), float(self.context.initial_radius) * 1e-3)
            else:
                base = float(snapshot.radius)
            self.delta = float(max(factor * base, floor))
            self.rho = self.delta
            self.h_prev = None
            self.y_ids = []
            self.resumed = False
        self.delta = max(self.delta, self.rho, floor)
        self.rho = max(min(self.rho, self.delta), floor)
        self.failures = 0
        self.rho_reductions = 0
        self.geometry_steps = 0
        self.build_steps = 0
        self.model_steps = 0
        self._pending_geometry_check = False
        self._last_model: PolynomialModel | None = None
        self._last_system: MFNSystem | None = None
        #: |actual - predicted| of the last three scored steps, in units of
        #: the predicted reduction: the resolution is reduced only when the
        #: model has been accurate at the current scale (NEWUOA's DIFFA/B/C
        #: test); an inaccurate model gets a geometry step instead.
        self._recent_accuracy: list[float] = []
        self._geometry_after_short = 0
        self.cache_hits = 0
        self.guarded_placements = 0
        self.extreme_evictions = 0
        self.invalid_evaluations = 0
        #: Did the set behind the CURRENT fit contain an extreme value? Such a
        #: fit still drives the next step (its failure is one evaluation and
        #: routes to the eviction below), but its Hessian is never absorbed
        #: into the carried curvature: a 1e13 excursion interpolated once
        #: would otherwise dominate every later least-change fit.
        self._fit_had_extreme = False
        #: The step whose fresh evaluation came back non-finite and is
        #: re-measured next, as the same step (see ``_schedule_retry``).
        self._pending_retry: dict[str, Any] | None = None
        self.nonfinite_retries = 0
        #: Re-measure the incumbent before the first resolution reduction:
        #: whether the observations are noisy decides what a smaller
        #: resolution can resolve (see ``_resolution_gate``).
        self._pending_replicate = False
        self._reduce_after_replicate = False
        self._replicates_proposed = 0
        self._replicate_cached = False
        #: Set once the resolution is noise-limited: the region then refines
        #: a least-squares quadratic at that resolution instead of shrinking.
        self._noise: dict[str, Any] | None = None
        if resume and entry is not None and not self.reanchored and entry.get("noise_mode"):
            self._noise = _copy_noise(entry["noise_mode"])
        self.resume_mode, self.resume_reason = self._continue_paused(
            snapshot, book, continuation)
        #: Step counts when this campaign started: its report stays
        #: campaign-local while the numerical counters continue.
        self._baseline = (self.model_steps, self.geometry_steps, self.build_steps)
        if not self.exact_resume:
            self._ensure_set(snapshot)

    # -- pause and resume -------------------------------------------------
    def _parameters_key(self) -> tuple[tuple[str, Any], ...]:
        """The EFFECTIVE method-defining numbers (defaults resolved)."""

        context = self.context
        return (
            ("dimension", int(context.dimension)),
            ("rhoend", float(context.rhoend)),
            ("initial_radius", float(context.initial_radius)),
            ("max_step_multiplier", float(context.max_step_multiplier)),
            ("npt", int(self.npt)),
            ("npt_choice", str(self.npt_choice)),
            ("stall_limit", int(self.stall_limit)),
            ("poisedness_limit", float(self.poisedness_limit)),
            ("resolution_floor", float(self.rho_floor)),
        )

    def _continue_paused(self, snapshot, book, continuation: str) -> tuple[str, str]:
        """Restore a paused campaign when, and only when, nothing intervened.

        Returns ``(mode, reason)``. ``exact``: the previous campaign of this
        family stopped at its evaluation cap, the method-defining parameters
        are the same, and no evaluation, action, campaign or scale change
        happened since; the numerical state and the random stream continue,
        so slicing a campaign does not change the points it proposes.
        ``rebuild``: saved public state is reused as before and the rest
        restarts. ``reset`` and ``fresh`` use no saved state.
        """

        self.exact_resume = False
        if continuation == "reset":
            return "reset", "explicit reset: saved state is not used"
        if not self.resumed:
            return "fresh", "no saved trust-region state exists"
        getter = getattr(book, "get_private", None)
        state = getter("trust_region") if callable(getter) else None
        if not isinstance(state, TrustRegionContinuation):
            return "rebuild", "no paused campaign is recorded: " + _REBUILT
        if state.version != TRUST_REGION_CONTINUATION_VERSION:
            return "rebuild", "the saved continuation has another version: " + _REBUILT
        if state.ended_by != "evaluation_cap":
            return "rebuild", (f"the previous campaign ended by {state.ended_by!r}, "
                               "not at its evaluation cap: " + _REBUILT)
        current = self._parameters_key()
        changed = [name for (name, value), (_, saved) in zip(current, state.parameters)
                   if value != saved]
        if changed or len(current) != len(state.parameters):
            return "rebuild", ("method parameters changed (" + ", ".join(changed) + "): "
                               + _REBUILT)
        position = (int(snapshot.nfev), int(snapshot.decision_id), int(book.campaigns))
        if position != (state.nfev, state.decision_id, state.campaigns):
            return "rebuild", ("evaluations, actions or campaigns intervened since the "
                               "pause: " + _REBUILT)
        if state.incumbent_id != _incumbent_id(snapshot):
            return "rebuild", "the incumbent moved since the pause: " + _REBUILT
        radius = float(snapshot.radius)
        # At the radius floor the episode presents the initial radius to
        # ``start``; the paused campaign's own scale is what continues.
        at_floor = state.kernel_radius <= float(self.context.rhoend)
        if radius != state.kernel_radius and not (
                at_floor and radius == float(self.context.initial_radius)):
            return "rebuild", "the kernel radius changed since the pause: " + _REBUILT
        generator = self.context.rng.bit_generator
        if generator.state.get("bit_generator") != state.rng_state.get("bit_generator"):
            return "rebuild", "the random generator type differs: " + _REBUILT
        self.delta, self.rho = float(state.delta), float(state.rho)
        self.h_prev = None if state.hessian is None else np.array(state.hessian, dtype=float)
        self.y_ids = [int(i) for i in state.y_ids]
        self.reanchored = bool(state.reanchored)
        self.failures = int(state.failures)
        self.model_steps = int(state.model_steps)
        self.build_steps = int(state.build_steps)
        self.geometry_steps = int(state.geometry_steps)
        self._pending_geometry_check = bool(state.pending_geometry_check)
        self._recent_accuracy = [float(v) for v in state.recent_accuracy]
        self._geometry_after_short = int(state.geometry_after_short)
        self._consistency_check_at = int(state.consistency_check_at)
        self._last_model = state.last_model
        # A stop the method reached on the very step that spent the cap.
        self._stop = state.pending_stop
        self._pending_retry = None if state.pending_retry is None else dict(state.pending_retry)
        self._noise = None if state.noise_mode is None else _copy_noise(state.noise_mode)
        self._pending_replicate = bool(state.pending_replicate)
        self._reduce_after_replicate = bool(state.reduce_after_replicate)
        self._replicates_proposed = int(state.replicates_proposed)
        generator.state = copy.deepcopy(dict(state.rng_state))
        self.exact_resume = True
        return "exact", ("paused at its evaluation cap and nothing intervened: "
                         "numerical state and random stream continue")

    def _save_continuation(self, book, snapshot) -> None:
        put = getattr(book, "put_private", None)
        if not callable(put):
            return
        ended_by = getattr(self, "ended_by", None)
        if ended_by is None:
            # Finished outside a campaign loop: nothing says this was a pause.
            put("trust_region", None)
            return
        put("trust_region", TrustRegionContinuation(
            version=TRUST_REGION_CONTINUATION_VERSION,
            ended_by=str(ended_by),
            parameters=self._parameters_key(),
            requested=tuple(sorted((name, self.params[name])
                                   for name in _TRUST_REGION_METHOD_PARAMETERS
                                   if self.params.get(name) is not None)),
            nfev=int(snapshot.nfev),
            decision_id=int(snapshot.decision_id),
            campaigns=int(book.campaigns),
            incumbent_id=_incumbent_id(snapshot),
            kernel_radius=float(snapshot.radius),
            delta=float(self.delta),
            rho=float(self.rho),
            hessian=None if self.h_prev is None else readonly(np.array(self.h_prev, dtype=float)),
            y_ids=tuple(int(i) for i in self.y_ids),
            reanchored=bool(self.reanchored),
            failures=int(self.failures),
            model_steps=int(self.model_steps),
            build_steps=int(self.build_steps),
            geometry_steps=int(self.geometry_steps),
            pending_geometry_check=bool(self._pending_geometry_check),
            recent_accuracy=tuple(float(v) for v in self._recent_accuracy),
            geometry_after_short=int(self._geometry_after_short),
            consistency_check_at=int(self._consistency_check_at),
            last_model=self._last_model,
            pending_stop=self._stop,
            rng_state=copy.deepcopy(self.context.rng.bit_generator.state),
            pending_retry=None if self._pending_retry is None else dict(self._pending_retry),
            noise_mode=None if self._noise is None else _copy_noise(self._noise),
            pending_replicate=bool(self._pending_replicate),
            reduce_after_replicate=bool(self._reduce_after_replicate),
            replicates_proposed=int(self._replicates_proposed),
        ))

    def _campaign_counts(self) -> tuple[int, int, int]:
        """Model, geometry and build steps of THIS campaign."""

        base = getattr(self, "_baseline", (0, 0, 0))
        return (int(self.model_steps - base[0]), int(self.geometry_steps - base[1]),
                int(self.build_steps - base[2]))

    # -- interpolation set ------------------------------------------------
    def _ensure_set(self, snapshot) -> None:
        views = _valid_views(snapshot)
        best_id = _incumbent_id(snapshot)
        center = np.asarray(snapshot.x_best, dtype=float)
        self.y_ids = [i for i in self.y_ids if i in views]
        if best_id not in self.y_ids:
            self.y_ids.append(best_id)
        if len(self.y_ids) < self.npt:
            ranked = sorted(
                (i for i in views if i not in self.y_ids),
                key=lambda i: float(np.linalg.norm(views[i].x - center)),
            )
            if self.reanchored:
                # A re-anchored set is LOCAL by construction: points beyond
                # twice the radius describe somewhere else and would be
                # replaced one geometry step at a time; the build steps
                # establish the local set in n evaluations instead.
                ranked = [i for i in ranked
                          if float(np.linalg.norm(views[i].x - center)) <= 2.0 * self.delta]
            self.y_ids.extend(ranked[: self.npt - len(self.y_ids)])
        while len(self.y_ids) > self.npt:
            candidates = [i for i in self.y_ids if i != best_id]
            values = np.array([float(views[i].value) for i in self.y_ids], dtype=float)
            extreme = {self.y_ids[k] for k in np.flatnonzero(_extreme_mask(values))}
            extreme.discard(best_id)
            if extreme:
                drop = max(extreme, key=lambda i: float(views[i].value))
                self.extreme_evictions += 1
            else:
                drop = max(candidates,
                           key=lambda i: float(np.linalg.norm(views[i].x - center)))
            self.y_ids.remove(drop)

    def _set(self, snapshot) -> tuple[np.ndarray, np.ndarray, list[int]]:
        views = _valid_views(snapshot)
        ids = [i for i in self.y_ids if i in views]
        points = np.array([views[i].x for i in ids], dtype=float)
        values = np.array([float(views[i].value) for i in ids], dtype=float)
        return points, values, ids

    def _sanity_value(self, point: np.ndarray, center: np.ndarray, f_best: float) -> float | None:
        """Predicted value at ``point`` from the best picture the campaign has:
        the last fit, else a curvature-only quadratic from the carried Hessian.
        The prediction only ever VETOES a placement, so a stale or uncertified
        picture is acceptable: after one evaluation on a wall the model
        reliably screams in that direction, and that is the whole job."""

        if self._last_model is not None:
            value = float(self._last_model.value(np.asarray(point, dtype=float)))
            if np.isfinite(value):
                return value
        if self.h_prev is not None:
            offset = np.asarray(point, dtype=float) - np.asarray(center, dtype=float)
            value = float(f_best + 0.5 * offset @ self.h_prev @ offset)
            if np.isfinite(value):
                return value
        return None

    def _guard_placement(
        self, center: np.ndarray, point: np.ndarray, values: np.ndarray
    ) -> tuple[np.ndarray, dict[str, Any] | None]:
        """Shrink a build/geometry placement the model predicts to be extreme.

        Geometry placement is value-blind in the Powell family; beside an
        exponential wall that put repair points at f = 1e13 (measured), and
        one such value in the set costs the whole recovery cycle. The radius
        is quartered (direction kept -- the direction is WHY the point is
        needed) until the predicted value is no longer extreme relative to
        the set or the resolution ``rho`` is reached; a nearer point along
        the same direction serves the same rank/poisedness purpose at the
        scale the set actually resolves. No-op when nothing predicts an
        extreme value, so tame runs are bit-identical.
        """

        values = np.asarray(values, dtype=float)
        scale = _robust_deviation_scale(values)
        if scale <= 0.0 or not np.isfinite(scale):
            return point, None
        center = np.asarray(center, dtype=float)
        f_best = float(np.min(values))
        limit = f_best + EXTREME_DEVIATION_FACTOR * scale
        offset = np.asarray(point, dtype=float) - center
        radius = float(np.linalg.norm(offset))
        if radius <= 0.0 or not np.isfinite(radius):
            return point, None
        prediction = self._sanity_value(point, center, f_best)
        if prediction is None or prediction <= limit:
            return point, None
        direction = offset / radius
        original = radius
        while radius / 4.0 >= self.rho:
            radius /= 4.0
            prediction = self._sanity_value(center + radius * direction, center, f_best)
            if prediction is None or prediction <= limit:
                break
        self.guarded_placements += 1
        return center + radius * direction, {
            "placement_guarded": True,
            "guard_radius_fraction": float(radius / original),
        }

    def _invalid_backoff_radius(self, snapshot, center: np.ndarray) -> float | None:
        """Placement radius cap while the ledger holds NON-FINITE evaluations.

        An invalid value (overflow to inf, NaN from a domain edge) reveals a
        region the objective cannot be sampled in, but nothing about its
        shape; the one safe fact is that the incumbent itself evaluated
        finite. Placements are therefore kept inside half the distance to
        the NEAREST invalid point, floored at ``rho`` — a geometric backoff
        out of the overflow region that costs at most one evaluation per
        halving. Measured before this rule: a build step re-proposed one NaN
        point ten times (invalid evaluations are excluded from the valid
        views AND from the evaluation cache, so nothing changed between
        retries) and the run was terminated by the invalid-evaluation limit
        with 13 of 150 evaluations spent. ``None`` when the ledger is clean,
        which keeps every finite-valued run byte-identical.

        A point that a re-measurement returned finite is not a region the
        objective cannot be sampled in -- its failure was the call's, not the
        point's -- and is ignored here.
        """

        center = np.asarray(center, dtype=float)
        nearest = None
        failed = [record for record in snapshot.history.records() if not record.valid]
        if not failed:
            return None
        finite_keys = _nonfinite_evidence(snapshot).finite_keys
        for record in failed:
            if _point_key(record.x) in finite_keys:
                continue
            distance = float(np.linalg.norm(np.asarray(record.x, dtype=float) - center))
            if np.isfinite(distance) and distance > 0.0:
                nearest = distance if nearest is None else min(nearest, distance)
        if nearest is None:
            return None
        # Quartering, floored at the RESOLUTION floor, not at the current
        # rho: during the build phase rho still equals the initial radius,
        # and a cap stuck there burned the whole invalid-evaluation limit on
        # ten distinct far points (measured: a five-dimensional fit problem
        # whose finite pocket around x0 is far smaller than the initial
        # radius). Ten quarterings cover six decades of scale.
        return max(float(self.rho_floor), 0.25 * nearest)

    def _fresh_placement(
        self, snapshot, center: np.ndarray, point: np.ndarray, values: np.ndarray
    ) -> tuple[np.ndarray, dict[str, Any]] | None:
        """Guard a placement and make sure it would spend a FRESH evaluation.

        A deterministic repair direction can re-propose a point the ledger
        already holds; the evaluation cache then returns the old record, the
        set does not change, and the campaign live-locks proposing the same
        point (observed: six consecutive zero-evaluation campaigns after a
        spree left a collinear set). "Already holds" includes INVALID
        records: those are not even cached, so re-proposing one burns a real
        objective call on a known-bad point every time (observed: ten calls
        on one NaN point, then termination). Fallbacks keep the repair
        purpose: first a shorter step along the same direction, then a
        rotated frame. ``None`` means every candidate is already evaluated
        and THIS repair cannot progress; the caller falls through or stops,
        it never loops.
        """

        center = np.asarray(center, dtype=float)
        backoff = self._invalid_backoff_radius(snapshot, center)
        note: dict[str, Any] = {}
        if backoff is not None:
            offset = np.asarray(point, dtype=float) - center
            radius = float(np.linalg.norm(offset))
            if radius > backoff > 0.0 and np.isfinite(radius):
                point = center + offset * (backoff / radius)
                note["invalid_backoff"] = True
        point, guard = self._guard_placement(center, point, values)
        note.update(guard or {})
        evaluated = {
            np.ascontiguousarray(np.asarray(record.x, dtype=np.float64)).tobytes()
            for record in snapshot.history.records()
        }

        def fresh(candidate: np.ndarray) -> bool:
            key = np.ascontiguousarray(np.asarray(candidate, dtype=np.float64)).tobytes()
            return key not in evaluated

        if fresh(point):
            return point, note
        offset = np.asarray(point, dtype=float) - center
        radius = float(np.linalg.norm(offset))
        if radius <= 0.0 or not np.isfinite(radius):
            return None
        direction = offset / radius
        for factor in (0.5, 0.25):
            candidate = center + factor * radius * direction
            if fresh(candidate):
                return candidate, {**note, "placement_deduplicated": True}
        rotation, _ = np.linalg.qr(
            self.context.rng.normal(size=(self.context.dimension, self.context.dimension))
        )
        for row in rotation:
            for sign in (1.0, -1.0):
                candidate = center + sign * radius * row
                if fresh(candidate):
                    return candidate, {**note, "placement_deduplicated": True}
        return None

    # -- non-finite values that may be the call's, not the point's ---------
    def _schedule_retry(self, step: MethodStep, label: str, replaces: Any, snapshot_after) -> bool:
        """Re-measure this step's fresh non-finite value as the same step?

        An objective can fail per CALL (a random NaN, a transient solver
        failure) rather than per point. Treating such a failure as a fact
        about the point's neighbourhood -- the invalid backoff, a halved
        radius, a failed step, a geometry repair -- costs far more than the
        one evaluation a re-measurement takes (measured: eighteen geometry
        steps in a row after one random NaN). The same step is proposed
        again with its own prediction and radius rule while the run's
        evidence allows (``NonfiniteEvidence.retry_allowed``).
        """

        if not _nonfinite_evidence(snapshot_after).retry_allowed:
            return False
        self._pending_retry = {
            "label": label, "replaces": replaces,
            "point": readonly(np.array(step.points[0], dtype=float)),
            "note": dict(step.note), "predicted_reduction": step.predicted_reduction,
            "model_certified": bool(step.model_certified), "radius_rule": step.radius_rule,
        }
        return True

    def _retry_step(self, snapshot) -> MethodStep | None:
        """The pending re-measurement, else one of a nearby non-finite value
        another method left (a failed start, a poll point) when allowed."""

        pending, self._pending_retry = self._pending_retry, None
        if pending is not None:
            self._pending = (pending["label"], pending["replaces"])
            if pending["label"] == "tr_step":
                self.model_steps += 1
            self.nonfinite_retries += 1
            return MethodStep(points=(np.array(pending["point"], dtype=float),), label=pending["label"],
                              note={**pending["note"], "nonfinite_retry": True},
                              predicted_reduction=pending["predicted_reduction"],
                              model_certified=pending["model_certified"],
                              radius_rule=pending["radius_rule"])
        failed = [record for record in snapshot.history.records() if not record.valid]
        if not failed:
            return None
        evidence = _nonfinite_evidence(snapshot)
        if not evidence.retry_allowed:
            return None
        seen: dict[bytes, int] = {}
        for record in snapshot.history.records():
            key = _point_key(record.x)
            seen[key] = seen.get(key, 0) + 1
        center = np.asarray(snapshot.x_best, dtype=float)
        limit = 2.0 * max(self.delta, self.rho)
        for record in reversed(failed):
            if seen[_point_key(record.x)] != 1:
                continue
            distance = float(np.linalg.norm(np.asarray(record.x, dtype=float) - center))
            if not (np.isfinite(distance) and 0.0 < distance <= limit):
                continue
            self._pending = ("retry", None)
            self.nonfinite_retries += 1
            return MethodStep(points=(np.array(record.x, dtype=float),), label="retry",
                              note={"reason": "re-measure a nearby non-finite value",
                                    "nonfinite_retry": True, "retry_of_eval_id": int(record.eval_id),
                                    "delta": self.delta, "rho": self.rho},
                              radius_rule=RadiusRule("hold"))
        return None

    # -- observation noise ---------------------------------------------------
    def _resolution_gate(self, snapshot) -> str:
        """What the region does where it would reduce its resolution: it
        reduces (``"reduce"``). The textbook region has no noise-floor
        refinement and re-measures nothing before reducing."""

        return "reduce"

    def _replicate_step(self, snapshot) -> MethodStep:
        self._pending_replicate = False
        self._replicates_proposed += 1
        self._pending = ("replicate", None)
        return MethodStep(points=(np.array(snapshot.x_best, dtype=float),), label="replicate",
                          note={"reason": "re-measure the incumbent before reducing the "
                                          "resolution", "delta": self.delta, "rho": self.rho},
                          radius_rule=RadiusRule("hold"))

    def _noise_step(self, snapshot) -> MethodStep:
        """One step of the noise-floor refinement.

        A jump to the minimiser of the least-squares quadratic over the
        measurements nearest the current estimate (clipped to the
        noise-limited radius), then two design points at that radius in
        random directions, which keep the regression determined at a scale
        where the curvature is visible through the noise. The radius doubles
        while the fit is not positive definite and contracts once jumps
        settle well inside it. Every measurement is used, replicates
        included; no single noisy comparison decides. (Measured on the noisy
        bench: one design point per jump 0.653, two 0.664, three 0.662, two
        jumps per design 0.636; contraction added 0.002 to two designs.)
        """

        noise = self._noise
        n = self.context.dimension
        p = parameter_count("quadratic", n)
        center = np.asarray(noise["center"], dtype=float)
        radius = float(noise["radius"])
        if noise["phase"] == 0:
            fit = _local_quadratic(snapshot, center, 2 * p, radius)
            solved = None if fit is None else newton_step(fit[0], fit[1])
            if solved is not None and not solved["positive_definite"]:
                # The curvature is not visible through the noise at this
                # radius in some direction: sample farther out.
                radius = min(2.0 * radius, 0.5 * self.cap())
                noise["radius"] = radius
            if fit is not None:
                gradient, hessian, used = fit
                if solved["positive_definite"] and np.all(np.isfinite(solved["step"])):
                    step = np.asarray(solved["step"], dtype=float)
                    norm = float(np.linalg.norm(step))
                    if norm > radius:
                        step = step * (radius / norm)
                    target = center + step
                    noise.update(center=readonly(target.copy()), phase=1,
                                 jumps=int(noise["jumps"]) + 1)
                    if norm < 0.25 * radius:
                        # The estimate has settled inside the design: a
                        # tighter design trades curvature signal for less
                        # higher-order bias.
                        noise["radius"] = 0.8 * radius
                    self._pending = ("noise_jump", None)
                    return MethodStep(points=(target,), label="noise_jump",
                                      note={"reason": "minimiser of the local least-squares "
                                                      "quadratic at the noise floor",
                                            "radius": radius, "sigma": noise["sigma"],
                                            "points_used": used, "step_norm": min(norm, radius)},
                                      radius_rule=RadiusRule("hold"))
        direction = self.context.rng.normal(size=n)
        direction /= max(float(np.linalg.norm(direction)), np.finfo(float).tiny)
        # Two design points per jump: the regression, not the jump, is what
        # the noise limits.
        noise.update(phase=0 if int(noise["designs"]) % 2 else 1,
                     designs=int(noise["designs"]) + 1)
        self._pending = ("noise_design", None)
        return MethodStep(points=(center + radius * direction,), label="noise_design",
                          note={"reason": "design point for the local regression at the "
                                          "noise floor", "radius": radius,
                                "sigma": noise["sigma"]},
                          radius_rule=RadiusRule("hold"))

    def _affine_deficient(self, points: np.ndarray, center: np.ndarray) -> bool:
        n = self.context.dimension
        if points.shape[0] < n + 1:
            return True
        offsets = (points - center) / max(self.delta, np.finfo(float).tiny)
        design = np.column_stack([np.ones(len(offsets)), offsets])
        singular = np.linalg.svd(design, compute_uv=False)
        tolerance = np.finfo(float).eps * max(design.shape) * singular[0] * 1e3
        return int(np.sum(singular > tolerance)) < n + 1

    # -- the iteration -------------------------------------------------------
    def next(self, snapshot) -> MethodStep | MethodStop:
        if self._stop is not None:
            return self._stop
        retry = self._retry_step(snapshot)
        if retry is not None:
            return retry
        if self._pending_replicate:
            return self._replicate_step(snapshot)
        if self._noise is not None:
            return self._noise_step(snapshot)
        n = self.context.dimension
        self._ensure_set(snapshot)
        center = np.asarray(snapshot.x_best, dtype=float)
        points, values, ids = self._set(snapshot)
        best_index = ids.index(_incumbent_id(snapshot))
        self._fit_had_extreme = bool(np.any(_extreme_mask(values)))
        rule_hold = RadiusRule("hold")
        # 1. Not enough affinely independent points: build geometry first.
        if self._affine_deficient(points, center):
            offsets = (points - center) / max(self.delta, np.finfo(float).tiny)
            offsets = offsets[np.linalg.norm(offsets, axis=1) > 0]
            direction = _weak_direction(offsets, n, self.build_steps)
            placed = self._fresh_placement(snapshot, center, center + self.delta * direction, values)
            if placed is None:
                self._stop = MethodStop("geometry_exhausted",
                                        {"reason": "every build candidate is already evaluated"})
                return self._stop
            placement, extras = placed
            self._pending = ("build", None)
            return MethodStep(
                points=(placement,),
                label="build",
                note={"reason": "fewer than n+1 poised points", "delta": self.delta,
                      "rho": self.rho, **extras},
                radius_rule=rule_hold,
            )
        system = MFNSystem(points, center, self.delta)
        model, report = system.fit(values, hessian_prev=self.h_prev)
        self._last_system = system
        self._last_model = model
        uncertified = False
        if (
            model is not None and not report.usable and report.determined_affine
            and self.failures == 0 and self.model_steps > 0
            and not self._far_point_exists(snapshot)
        ):
            # The set became ill-conditioned while steps kept succeeding:
            # points lining up along a valley floor. NEWUOA repairs geometry
            # only after a failed step; a pre-emptive geometry point here
            # is taken across the valley and, beside a wall, poisons the
            # model (observed: f = 1e14 at the geometry point after eight
            # doubling steps with ratio 1.000). The least-change interpolant
            # with the carried Hessian is used uncertified; the ratio test
            # decides, and a failure routes to the geometry branch below.
            uncertified = True
        if not uncertified and (model is None or not report.usable):
            # A set that spans many radii (after a collapse of delta) makes
            # the KKT system singular through its far points, and the
            # Lagrange polynomial of a far point is tiny inside the region,
            # so a poisedness search there would keep replacing the NEAR
            # points and never the far ones (observed: eighteen geometry
            # steps in a row on a two-dimensional cliff). Evict the farthest
            # point first, placing its replacement along the direction the
            # near points cover least, exactly as the build phase does.
            distances = np.linalg.norm(points - center, axis=1)
            far = int(np.argmax(distances))
            if far != best_index and distances[far] > 2.0 * self.delta:
                near = (points[distances <= 2.0 * self.delta] - center) / max(self.delta, np.finfo(float).tiny)
                near = near[np.linalg.norm(near, axis=1) > 0]
                direction = _weak_direction(near, n, self.geometry_steps)
                placed = self._fresh_placement(snapshot, center, center + self.delta * direction, values)
                if placed is None:
                    self._stop = MethodStop("geometry_exhausted",
                                            {"reason": "every repair candidate is already evaluated"})
                    return self._stop
                placement, extras = placed
                self._pending = ("geometry", ids[far])
                return MethodStep(
                    points=(placement,),
                    label="geometry",
                    note={"reason": "degenerate set with a far point", "replaces_eval_id": ids[far],
                          "far_distance_over_delta": float(distances[far] / max(self.delta, 1e-300)),
                          "delta": self.delta, "rho": self.rho, **extras},
                    radius_rule=rule_hold,
                )
            # No far point, yet the KKT system is singular: the points are
            # dependent for a quadratic -- lined up along a valley floor, or
            # (observed) five points on the two diagonals of the region plus
            # the centre, on which x^2 - y^2 vanishes. The Lagrange
            # polynomials of a singular system carry no information, so
            # choosing the "worst" point by them replaced an arbitrary point
            # with an arbitrary one, six times in a row. Replace the most
            # redundant point (the one nearest another point) with the
            # candidate on the region boundary whose quadratic feature row
            # has the largest component outside the row space of the rest of
            # the design: that removes the dependency in one step.
            offsets = (points - center) / max(self.delta, np.finfo(float).tiny)
            candidates = [i for i in range(len(ids)) if i != best_index]
            redundancy = {}
            for i in candidates:
                others = np.delete(offsets, i, axis=0)
                redundancy[i] = float(np.min(np.linalg.norm(others - offsets[i], axis=1))) if len(others) else 0.0
            worst = min(candidates, key=redundancy.get) if candidates else best_index
            remaining = np.delete(offsets, worst, axis=0)
            direction = self._design_completing_direction(remaining, n)
            placed = self._fresh_placement(snapshot, center, center + self.delta * direction, values)
            if placed is None:
                self._stop = MethodStop("geometry_exhausted",
                                        {"reason": "every repair candidate is already evaluated"})
                return self._stop
            placement, extras = placed
            self._pending = ("geometry", ids[worst])
            return MethodStep(
                points=(placement,),
                label="geometry",
                note={"reason": "degenerate interpolation set", "replaces_eval_id": ids[worst],
                      "delta": self.delta, "rho": self.rho, **extras},
                radius_rule=rule_hold,
            )
        # 2. After a failed step, repair geometry when it is the likely cause.
        if self._pending_geometry_check:
            self._pending_geometry_check = False
            distances = np.linalg.norm(points - center, axis=1)
            far = int(np.argmax(distances))
            if far != best_index and distances[far] > self._far_limit():
                radius = float(min(self.delta, max(0.1 * distances[far], self.rho)))
                maximiser = self._lagrange_maximiser(system, far, center, radius)
                placed = self._fresh_placement(snapshot, center, maximiser, values)
                if placed is not None:
                    maximiser, extras = placed
                    self._pending = ("geometry", ids[far])
                    return MethodStep(points=(maximiser,), label="geometry",
                                      note={"reason": "point beyond twice the radius",
                                            "replaces_eval_id": ids[far], "delta": self.delta,
                                            "rho": self.rho, **extras},
                                      radius_rule=rule_hold)
            estimate, worst, maximiser = poisedness_over_ball(
                system, center, self.delta, self.context.rng, protected=[best_index]
            )
            if estimate > self.poisedness_limit:
                placed = self._fresh_placement(snapshot, center, maximiser, values)
                if placed is not None:
                    maximiser, extras = placed
                    self._pending = ("geometry", ids[worst])
                    return MethodStep(points=(maximiser,), label="geometry",
                                      note={"reason": "poisedness above the limit",
                                            "replaces_eval_id": ids[worst],
                                            "poisedness_estimate": estimate,
                                            "delta": self.delta, "rho": self.rho, **extras},
                                      radius_rule=rule_hold)
        # 3. The textbook region has no whole-sample quadratic-consistency
        #    stop; the sample count is read here.
        snapshot.numerics.distinct_count()
        # 4. The trust-region step.
        evaluated = {
            np.ascontiguousarray(np.asarray(record.x, dtype=np.float64)).tobytes()
            for record in snapshot.history.records()
        }
        # While the ledger holds non-finite values, the model step obeys the
        # same backoff as placements: an invalid step only halves delta, and
        # with the set unchanged the model kept walking the same ray into
        # the overflow region one halving (and one real objective call) per
        # iteration — eight of the ten invalid evaluations that terminated
        # a measured run came from exactly this loop.
        backoff = self._invalid_backoff_radius(snapshot, center)
        step_limit = self.delta if backoff is None else min(self.delta, backoff)
        while True:
            step = trust_region_step(model.gradient, model.hessian, step_limit)
            norm = float(np.linalg.norm(step))
            predicted = float(model.predicted_reduction(step))
            if norm >= 0.5 * self.rho and predicted > 0.0 and np.all(np.isfinite(step)):
                # Never re-evaluate a point the ledger already holds. With
                # delta clamped at rho, an INVALID step changes neither the
                # set nor the model, so the exact same step came back every
                # iteration (measured: one NaN point evaluated three times
                # while the invalid-evaluation limit counted down). Valid
                # duplicates are free cache hits; invalid ones burn real
                # calls. Shrinking along the model step keeps its descent
                # direction; when the shrunk candidates are spent too, the
                # short-step machinery below changes the scale instead.
                taken = step
                key = np.ascontiguousarray(np.asarray(center + taken, dtype=np.float64)).tobytes()
                for shrink in (0.5, 0.25):
                    if key not in evaluated:
                        break
                    candidate = shrink * step
                    if float(model.predicted_reduction(candidate)) <= 0.0:
                        continue
                    taken = candidate
                    key = np.ascontiguousarray(np.asarray(center + taken, dtype=np.float64)).tobytes()
                if key not in evaluated:
                    norm = float(np.linalg.norm(taken))
                    predicted = float(model.predicted_reduction(taken))
                    self._pending = ("tr_step", None)
                    self.model_steps += 1
                    return MethodStep(
                        points=(center + taken,),
                        label="tr_step",
                        note={"delta": self.delta, "rho": self.rho, "step_norm": norm,
                              "predicted_reduction": predicted, "model_points": len(ids),
                              "model_condition": report.condition,
                              **({"uncertified_model": True} if uncertified else {}),
                              **({"step_deduplicated": True} if taken is not step else {})},
                        predicted_reduction=predicted,
                        model_certified=bool(report.determined_affine) and not uncertified,
                        radius_rule=RadiusRule("trust_region", rho=self.rho, cap=self.cap(),
                                               floor=self.rho_floor),
                    )
            # Short step: the model has nothing left at this resolution.
            distances = np.linalg.norm(points - center, axis=1)
            far = int(np.argmax(distances))
            if far != best_index and distances[far] > self._far_limit():
                radius = float(min(self.delta, max(0.1 * distances[far], self.rho)))
                maximiser = self._lagrange_maximiser(system, far, center, radius)
                placed = self._fresh_placement(snapshot, center, maximiser, values)
                if placed is not None:
                    maximiser, extras = placed
                    self._pending = ("geometry", ids[far])
                    return MethodStep(points=(maximiser,), label="geometry",
                                      note={"reason": "short step with a far point",
                                            "replaces_eval_id": ids[far],
                                            "delta": self.delta, "rho": self.rho,
                                            **extras},
                                      radius_rule=rule_hold)
            inaccurate = any(err > 0.5 for err in self._recent_accuracy[-3:])
            if inaccurate and self._geometry_after_short < 1:
                # The model is not trustworthy at this scale: improve it
                # before concluding the scale is exhausted.
                estimate, worst, maximiser = poisedness_over_ball(
                    system, center, max(self.delta, self.rho), self.context.rng,
                    protected=[best_index]
                )
                placed = self._fresh_placement(snapshot, center, maximiser, values)
                if placed is not None:
                    maximiser, extras = placed
                    self._geometry_after_short += 1
                    self._pending = ("geometry", ids[worst])
                    return MethodStep(points=(maximiser,), label="geometry",
                                      note={"reason": "short step from an inaccurate model",
                                            "replaces_eval_id": ids[worst],
                                            "poisedness_estimate": estimate,
                                            "delta": self.delta, "rho": self.rho,
                                            **extras},
                                      radius_rule=rule_hold)
            if self.rho <= self.rho_floor * (1.0 + 1e-12):
                self._stop = MethodStop("resolution_floor",
                                        {"rho": self.rho, "delta": self.delta})
                return self._stop
            gate = self._resolution_gate(snapshot)
            if gate == "replicate":
                return self._replicate_step(snapshot)
            if gate == "noise_floor":
                return self._noise_step(snapshot)
            self._geometry_after_short = 0
            self._reduce_rho()
            # Radius shrank: refit at the new scale and try again (no cost).
            step_limit = self.delta if backoff is None else min(self.delta, backoff)
            system = MFNSystem(points, center, self.delta)
            model, report = system.fit(values, hessian_prev=self.h_prev)
            self._last_system, self._last_model = system, model
            if model is None:
                self._stop = MethodStop("degenerate_model", {"rho": self.rho})
                return self._stop

    def _design_completing_direction(self, offsets: np.ndarray, n: int) -> np.ndarray:
        """Unit direction whose quadratic feature row (at unit radius) lies
        farthest outside the row space of ``offsets``'s quadratic design."""

        q, _ = np.linalg.qr(self.context.rng.normal(size=(n, n)))
        frame = [np.eye(n), -np.eye(n), q.T, -q.T]
        if n >= 2:
            diagonals = []
            for i in range(n):
                for j in range(i + 1, n):
                    for sign in (1.0, -1.0):
                        vector = np.zeros(n)
                        vector[i] = 1.0
                        vector[j] = sign
                        diagonals.append(vector / np.sqrt(2.0))
            frame.append(np.array(diagonals))
            frame.append(-np.array(diagonals))
        candidates = np.vstack(frame)
        design = _features(np.atleast_2d(offsets), "quadratic") if offsets.size else np.zeros((0, parameter_count("quadratic", n)))
        if design.shape[0]:
            _, singular, rows = np.linalg.svd(design, full_matrices=False)
            tolerance = np.finfo(float).eps * max(design.shape) * (singular[0] if singular.size else 0.0)
            basis = rows[: int(np.sum(singular > tolerance))].T
            features = _features(candidates, "quadratic")
            residual = features - (features @ basis) @ basis.T
            scores = np.linalg.norm(residual, axis=1)
        else:
            scores = np.ones(len(candidates))
        return candidates[int(np.argmax(scores))]

    def _jump_already_failed(self, snapshot) -> bool:
        """Has a Newton jump from this incumbent already failed?

        Then the jump has tested the consistency hypothesis HERE and refuted
        it, and the region keeps iterating until the incumbent moves; its own
        steps add the information a new jump would need. Keyed on the sample
        as well, one more evaluation re-armed the stop: the region then
        stopped with zero evaluations on every slice while the strategist,
        rightly, did not jump again from the same incumbent (measured: 21 of
        1104 bench runs finalized with up to three quarters of the budget
        left).
        """

        previous = self._book_newton or {}
        return bool(
            previous
            and not previous.get("improved", True)
            and previous.get("from_eval_id") == _incumbent_id(snapshot)
        )

    def _reduce_rho(self) -> None:
        floor = self.rho_floor
        if self.rho > 250.0 * floor:
            new = 0.1 * self.rho
        elif self.rho > 16.0 * floor:
            new = float(np.sqrt(self.rho * floor))
        else:
            new = floor
        self.rho = max(new, floor)
        self.delta = max(0.5 * self.delta, self.rho)
        self.rho_reductions += 1
        self.steps.append({"label": "rho_reduce", "rho": self.rho, "delta": self.delta,
                           "eval_id": None})

    def _lagrange_maximiser(self, system: MFNSystem, index: int, center, radius: float) -> np.ndarray:
        n = self.context.dimension
        coefficients = system.lagrange_coefficients()[:, index]
        lam = coefficients[: system.m]
        g = coefficients[system.m + 1:]
        h = (system.offsets.T * lam) @ system.offsets
        directions = [row for row in np.eye(n)]
        q, _ = np.linalg.qr(self.context.rng.normal(size=(n, n)))
        directions.extend(row for row in q.T)
        norm = float(np.linalg.norm(g))
        if norm > 1e-14:
            directions.append(g / norm)
        if np.any(h):
            eigenvalues, vectors = np.linalg.eigh(0.5 * (h + h.T))
            directions.append(vectors[:, int(np.argmax(np.abs(eigenvalues)))])
        stack = np.array(directions, dtype=float)
        stack = np.vstack([stack, -stack])
        candidates = np.asarray(center, dtype=float)[None, :] + radius * stack
        values = np.abs(system.lagrange_values_many(candidates)[:, index])
        return candidates[int(np.argmax(values))]

    def observe(self, step: MethodStep, applied: Any, snapshot_after) -> None:
        label, replaces = self._pending
        first = applied.evaluations[0] if applied.evaluations else None
        fresh = first is not None and not first["cache_hit"] and first["valid"]
        if first is not None and not first["valid"] and not first["cache_hit"]:
            # Fresh non-finite returns only: a cache hit on a known-bad point
            # spends nothing and re-learns nothing.
            self.invalid_evaluations += 1
            if not step.note.get("nonfinite_retry") and self._schedule_retry(
                    step, label, replaces, snapshot_after):
                # Nothing is learned from the failure until it is re-measured:
                # radius, counters, set and curvature stay as they were.
                self._record(step, applied, rho=self.rho, delta=self.delta, fresh=False,
                             retry_scheduled=True)
                return
        new_id = int(first["eval_id"]) if first is not None and first["valid"] else None
        if label == "replicate":
            self._replicate_cached = self._replicate_cached or bool(
                first is not None and first["cache_hit"])
            if self._reduce_after_replicate:
                # The reduction the replicate interrupted, decided now.
                self._reduce_after_replicate = False
                if self._resolution_gate(snapshot_after) == "reduce":
                    self._reduce_rho()
            self._record(step, applied, rho=self.rho, delta=self.delta, fresh=fresh)
            return
        if label in ("noise_jump", "noise_design"):
            self._record(step, applied, rho=self.rho, delta=self.delta, fresh=fresh)
            return
        if label == "build":
            self.build_steps += 1
            if new_id is not None and new_id not in self.y_ids:
                self.y_ids.append(new_id)
        elif label == "retry":
            if new_id is not None and new_id not in self.y_ids:
                self.y_ids.append(new_id)
        elif label == "geometry":
            self.geometry_steps += 1
            if new_id is not None and new_id not in self.y_ids:
                self.y_ids.append(new_id)
                if replaces in self.y_ids and len(self.y_ids) > self.npt:
                    self.y_ids.remove(replaces)
        else:  # tr_step
            self.delta = float(applied.radius_update.new)
            self.delta = max(self.delta, self.rho)
            if first is not None and first["cache_hit"]:
                self.cache_hits += 1
            if applied.ratio is not None:
                self._recent_accuracy.append(abs(float(applied.ratio) - 1.0))
                del self._recent_accuracy[:-3]
            if applied.improved:
                self._geometry_after_short = 0
            if self._last_model is not None and not self._fit_had_extreme:
                self.h_prev = np.array(self._last_model.hessian, dtype=float)
            if new_id is not None and new_id not in self.y_ids:
                self.y_ids.append(new_id)
                if len(self.y_ids) > self.npt:
                    self._drop_after_step(snapshot_after, new_id, bool(applied.improved))
            if applied.improved:
                self.failures = 0
            else:
                self.failures += 1
                step_norm = float(step.note.get("step_norm", self.delta))
                if self._far_point_exists(snapshot_after):
                    if applied.ratio is not None and applied.ratio < ETA_LOW:
                        self._pending_geometry_check = True
                elif max(self.delta, step_norm) <= self.rho * (1.0 + 1e-12):
                    # NEWUOA's end-of-resolution test: a step no longer than
                    # rho, taken from a compact set, that failed to improve.
                    # The work at this resolution is complete; without this
                    # rule the loop keeps stepping at delta = rho until the
                    # stall limit, which is how a badly scaled objective sat
                    # at its initial radius for a whole campaign.
                    self._pending_geometry_check = False
                    if self.rho <= self.rho_floor * (1.0 + 1e-12):
                        self._stop = MethodStop("resolution_floor",
                                                {"rho": self.rho, "delta": self.delta})
                    else:
                        gate = self._resolution_gate(snapshot_after)
                        if gate == "replicate":
                            self._pending_replicate = True
                            self._reduce_after_replicate = True
                        elif gate == "reduce":
                            self._reduce_rho()
                elif applied.ratio is not None and applied.ratio < ETA_LOW:
                    self._pending_geometry_check = True
                if self._stop is None and self.failures >= self.stall_limit:
                    self._stop = MethodStop("stalled", {"consecutive_failures": self.failures})
        self._record(step, applied, rho=self.rho, delta=self.delta, fresh=fresh)

    def _far_limit(self) -> float:
        """Distance beyond which an interpolation point is "far": twice the
        radius. NEWUOA's max(2 delta, 10 rho) was tried and rejected: it lost
        on curved valleys, where the extra replacements at delta = rho are
        what keeps the set poised."""

        return 2.0 * self.delta

    def _far_point_exists(self, snapshot) -> bool:
        """Is any interpolation point beyond the far limit from the incumbent?"""

        views = _valid_views(snapshot)
        center = np.asarray(snapshot.x_best, dtype=float)
        limit = self._far_limit()
        return any(
            float(np.linalg.norm(np.asarray(views[i].x, dtype=float) - center)) > limit
            for i in self.y_ids if i in views
        )

    def _drop_after_step(self, snapshot, new_id: int, improved: bool) -> None:
        views = _valid_views(snapshot)
        best_id = _incumbent_id(snapshot)
        new_point = np.asarray(views[new_id].x, dtype=float)
        reference = new_point if improved else np.asarray(snapshot.x_best, dtype=float)
        system = self._last_system
        candidates = [i for i in self.y_ids if i not in (best_id, new_id) and i in views]
        if not candidates:
            return
        set_values = np.array([float(views[i].value) for i in self.y_ids if i in views])
        extreme_ids = {i for i, flag in zip((j for j in self.y_ids if j in views),
                                            _extreme_mask(set_values)) if flag}
        extreme_ids &= set(candidates)
        if extreme_ids:
            # An extreme value leaves first, whatever its geometry: while it
            # is interpolated, every other value in the set is numerically
            # zero beside it and the model describes only the excursion.
            self.extreme_evictions += 1
            self.y_ids.remove(max(extreme_ids, key=lambda i: float(views[i].value)))
            return
        if system is not None and system.m == len(self.y_ids) - 1:
            old_ids = [i for i in self.y_ids if i != new_id]
            lagrange = np.abs(system.lagrange_values(new_point))
            scores = {}
            for position, ident in enumerate(old_ids):
                if ident not in candidates:
                    continue
                distance = float(np.linalg.norm(views[ident].x - reference))
                # NEWUOA's point-drop weight uses max(0.1 delta, rho).
                reference_radius = max(0.1 * self.delta, self.rho)
                sigma = max(1.0, (distance / max(reference_radius, 1e-300)) ** 2) ** 3
                scores[ident] = sigma * max(float(lagrange[position]), 1e-300)
            drop = max(scores, key=scores.get) if scores else None
        else:
            drop = max(candidates, key=lambda i: float(np.linalg.norm(views[i].x - reference)))
        if drop is not None:
            self.y_ids.remove(drop)

    def _phase(self) -> dict[str, Any]:
        """A factual label for what the campaign spent its evaluations on.

        ``building`` -- most steps established the interpolation set (build
        or geometry steps); the ratios of the few model steps say little yet.
        ``progressing`` -- the incumbent moved in the last third of the steps.
        ``resolving`` -- the resolution was reduced and the last model steps
        no longer improve: the region is closing in on a local minimum at
        the current scale. ``stalled`` -- model steps at one resolution stopped
        improving without a reduction. ``noise_floor`` -- the resolution is
        limited by observation noise and the region refines a least-squares
        quadratic there (``_noise_step``); no model step is scored, so the
        other labels would read it as a stall. The label ranks no action; it
        names the state so a strategist does not read a build phase or a
        noise-floor refinement as a failure.
        """

        scored = [s for s in self.steps if s.get("label") == "tr_step"]
        recent = scored[-max(3, len(scored) // 3):] if scored else []
        recent_improved = any(bool(s.get("improved")) for s in recent)
        ratios = [float(s["ratio"]) for s in scored if s.get("ratio") is not None]
        model_steps, geometry_steps, build_steps = self._campaign_counts()
        if self._noise is not None:
            phase = "noise_floor"
        elif build_steps + geometry_steps > max(model_steps, 0):
            phase = "building"
        elif recent_improved:
            phase = "progressing"
        elif self.rho_reductions > 0 or self.rho <= self.rho_floor * (1.0 + 1e-12):
            phase = "resolving"
        else:
            phase = "stalled"
        return {
            "phase": phase,
            "improved_recently": bool(recent_improved),
            "model_steps_improving": int(sum(1 for s in scored if s.get("improved"))),
            "model_steps_scored": len(scored),
            "recent_ratios": [round(r, 3) for r in ratios[-4:]],
            "at_resolution_floor": bool(self.rho <= self.rho_floor * (1.0 + 1e-12)),
        }

    def finish(self, book: MethodBook, snapshot) -> dict[str, Any]:
        book.put("trust_region", {
            "delta": float(self.delta),
            "rho": float(self.rho),
            "hessian": None if self.h_prev is None else np.array(self.h_prev, dtype=float),
            "y_ids": [int(i) for i in self.y_ids],
            "center_eval_id": _incumbent_id(snapshot),
            "campaign_evaluations": int(self.evaluations),
            "rho_reductions": int(self.rho_reductions),
            "last_phase": self._phase()["phase"],
            "noise_mode": None if self._noise is None else _copy_noise(self._noise),
        })
        self._save_continuation(book, snapshot)
        model_steps, geometry_steps, build_steps = self._campaign_counts()
        return {
            "delta": float(self.delta), "rho": float(self.rho), "resumed": self.resumed,
            "reanchored": bool(self.reanchored),
            "model_steps": model_steps, "geometry_steps": geometry_steps,
            "build_steps": build_steps, "rho_reductions": self.rho_reductions,
            "interpolation_points": len(self.y_ids), "npt_target": self.npt,
            "npt_choice": self.npt_choice, "cache_hits": self.cache_hits,
            "guarded_placements": int(self.guarded_placements),
            "extreme_evictions": int(self.extreme_evictions),
            "invalid_evaluations": int(self.invalid_evaluations),
            "nonfinite_retries": int(self.nonfinite_retries),
            "noise_floor": None if self._noise is None else {
                "sigma": float(self._noise["sigma"]), "radius": float(self._noise["radius"]),
                "jumps": int(self._noise["jumps"]), "designs": int(self._noise["designs"])},
            **self._phase(),
        }

    # -- zero-cost preview of the next step -------------------------------
    def preview(self, snapshot) -> dict[str, Any]:
        step = self.next(snapshot)
        if isinstance(step, MethodStop):
            return {"next": None, "stop": step.reason, "delta": self.delta, "rho": self.rho}
        return {
            "next": {"label": step.label, "point": [float(v) for v in step.points[0]],
                     "predicted_reduction": step.predicted_reduction, **dict(step.note)},
            "delta": self.delta, "rho": self.rho,
            "model": None if self._last_model is None else self._last_model.to_dict(),
        }


# ----------------------------------------------------------------- line search
class LineSearchMethod(Method):
    family = "line_search"
    kind = "run_line_search"

    def start(self, snapshot, book: MethodBook) -> None:
        n = self.context.dimension
        reference = str(self.params.get("direction", "valley_axis"))
        center = np.asarray(snapshot.x_best, dtype=float)
        if reference == "custom":
            vector = self.params.get("direction_vector")
            if vector is None:
                raise MethodError("direction='custom' requires direction_vector")
            direction = _unit(np.asarray(vector, dtype=float), "direction_vector")
            if direction.shape != (n,):
                raise MethodError(f"direction_vector must have {n} components")
        elif reference == "coordinate":
            direction = np.zeros(n)
            direction[int(self.params.get("index", 0)) % n] = 1.0
        elif reference == "last_successful_step":
            step = _last_successful_step(snapshot)
            if step is None:
                raise MethodError("no improving step exists yet for direction='last_successful_step'")
            direction = _unit(step, "last successful step")
        else:
            model, source = curvature_model(snapshot, book)
            if model is None:
                raise MethodError(f"direction={reference!r} needs a quadratic model: {source.get('reason')}")
            if reference == "model_descent":
                direction = _unit(-model.gradient, "model gradient")
            elif reference == "valley_axis":
                eigenvalues, vectors = np.linalg.eigh(0.5 * (model.hessian + model.hessian.T))
                direction = vectors[:, 0]
                if float(model.gradient @ direction) > 0.0:
                    direction = -direction
                self.eigenvalue = float(eigenvalues[0])
            else:
                raise MethodError(f"unknown direction {reference!r}")
        self.direction = direction
        self.reference = reference
        radius = float(snapshot.radius)
        step0 = float(self.params.get("initial_step", 1.0)) * radius
        max_step = float(self.params.get("max_step_factor", 32.0)) * step0
        max_step = min(max_step, 0.99 * self.cap())
        self.search = LineSearch(initial_step=step0, max_step=max_step,
                                 min_step=max(self.context.rhoend, 1e-4 * step0))
        self.search.observe(0.0, float(snapshot.f_best))
        self.center = center
        self.f_start = float(snapshot.f_best)
        self.improved_any = False

    def next(self, snapshot) -> MethodStep | MethodStop:
        if self._stop is not None:
            return self._stop
        t = self.search.propose()
        if t is None:
            self._stop = MethodStop(self.search.stop_reason or "converged",
                                    {"best_t": self.search.best()[0]})
            return self._stop
        self._t = float(t)
        return MethodStep(
            points=(self.center + t * self.direction,),
            label="probe",
            note={"t": float(t), "direction": self.reference},
            radius_rule=RadiusRule("expand_on_success", value=abs(float(t)), cap=self.cap(),
                                   floor=self.context.rhoend),
        )

    def observe(self, step: MethodStep, applied: Any, snapshot_after) -> None:
        first = applied.evaluations[0] if applied.evaluations else None
        if first is None or not first["valid"]:
            self.search.observe(self._t, self.f_start + abs(self.f_start) + 1.0)
        else:
            self.search.observe(self._t, float(first["value"]))
        if applied.improved:
            self.improved_any = True
        self._record(step, applied, t=self._t)
        if len(self.search.samples) >= 5:
            recent = [v for _, v in self.search.samples[-2:]]
            best = self.search.best()[1]
            if all(v > best - 1e-12 * max(1.0, abs(best)) for v in recent):
                self._stop = MethodStop("converged", {"best_t": self.search.best()[0]})

    def finish(self, book: MethodBook, snapshot) -> dict[str, Any]:
        best_t, best_value = self.search.best()
        book.put("line_search", {
            "direction": np.array(self.direction, dtype=float),
            "reference": self.reference,
            "best_step": float(best_t),
            "improved": bool(self.improved_any),
            "campaign_evaluations": int(self.evaluations),
        })
        return {"direction": self.reference, "best_step": float(best_t),
                "improved": bool(self.improved_any), "samples": len(self.search.samples) - 1}


# ----------------------------------------------------------------- polls
class PollSweepMethod(Method):
    family = "poll"
    kind = "run_poll_sweep"

    def start(self, snapshot, book: MethodBook) -> None:
        n = self.context.dimension
        basis = str(self.params.get("basis", "maximal_positive"))
        if basis == "minimal_positive":
            frame = minimal_positive_basis(n)
        elif basis == "orthogonal_random":
            q = orthogonal_random_basis(n, self.context.rng)
            frame = np.vstack([q, -q])
        else:
            frame = maximal_positive_basis(n)
        self.frame = np.asarray(frame, dtype=float)
        self.length = float(self.params.get("length", 1.0)) * float(snapshot.radius)
        self.opportunistic = bool(self.params.get("opportunistic", True))
        self.index = 0
        self.sweeps_completed = 0
        self.unsuccessful_sweeps = 0
        self.improvements = 0
        self._sweep_improved = False
        self._sweep_valid = True
        self.min_length = max(self.context.rhoend, 1e-6 * self.length)

    def next(self, snapshot) -> MethodStep | MethodStop:
        if self._stop is not None:
            return self._stop
        if self.index == 0:
            self._sweep_improved = False
            self._sweep_valid = True
        center = np.asarray(snapshot.x_best, dtype=float)
        direction = self.frame[self.index]
        last_of_sweep = self.index == len(self.frame) - 1
        rule = RadiusRule("expand_on_success", value=self.length, cap=self.cap(),
                          floor=self.context.rhoend)
        if last_of_sweep and not self._sweep_improved and self._sweep_valid:
            # A complete unsuccessful sweep is the classical shrink signal.
            rule = RadiusRule("shrink_on_failure", value=0.5 * self.length, floor=self.context.rhoend,
                              cap=self.cap())
        return MethodStep(points=(center + self.length * direction,), label="poll",
                          note={"direction_index": self.index, "length": self.length,
                                "sweep": self.sweeps_completed},
                          radius_rule=rule)

    def observe(self, step: MethodStep, applied: Any, snapshot_after) -> None:
        self._sweep_valid = self._sweep_valid and bool(applied.evaluations) and all(
            item["valid"] for item in applied.evaluations)
        if applied.improved:
            self.improvements += 1
            self._sweep_improved = True
            if self.opportunistic:
                self.index = 0
                self._record(step, applied, length=self.length)
                self._sweep_improved = False
                return
        self.index += 1
        self._record(step, applied, length=self.length)
        # Commit the completed sweep now, including when the campaign ends
        # exactly here and next() will not be called again.
        if self.index == len(self.frame):
            self.sweeps_completed += 1
            if not self._sweep_improved:
                if not self._sweep_valid:
                    self._stop = MethodStop("inconclusive_sweep", {"invalid_evaluations": True})
                else:
                    self.unsuccessful_sweeps += 1
                    self.length *= 0.5
                    if self.length < self.min_length:
                        self._stop = MethodStop("length_floor", {"length": self.length})
            self.index = 0

    def finish(self, book: MethodBook, snapshot) -> dict[str, Any]:
        book.put("poll", {"length": float(self.length), "improvements": int(self.improvements),
                          "unsuccessful_sweeps": int(self.unsuccessful_sweeps),
                          "campaign_evaluations": int(self.evaluations)})
        return {"length": float(self.length), "improvements": self.improvements,
                "sweeps_completed": self.sweeps_completed,
                "unsuccessful_sweeps": self.unsuccessful_sweeps}


class CoordinateSearchMethod(Method):
    """Compass search with a step size per coordinate, persisted in the book."""

    family = "coordinate"
    kind = "run_coordinate_search"

    def start(self, snapshot, book: MethodBook) -> None:
        n = self.context.dimension
        entry = book.get("coordinate")
        continuation = str(self.params.get("continuation", "auto"))
        resume = continuation == "resume" or (continuation == "auto" and entry is not None)
        base = float(self.params.get("length", 1.0)) * float(snapshot.radius)
        if resume and entry is not None and len(entry.get("steps", ())) == n:
            self.steps_by_axis = np.array(entry["steps"], dtype=float)
        else:
            self.steps_by_axis = np.full(n, base)
        self.expansion = float(self.params.get("expansion", 2.0))
        self.floor = max(self.context.rhoend, 1e-8 * max(base, 1e-300))
        self.axis = 0
        self.sign = 1.0
        if resume and entry is not None and len(entry.get("steps", ())) == n:
            self.axis = int(entry.get("axis", 0)) % n
            # A negative probe continues a failed positive probe only at the
            # same incumbent; a different method may have moved the center.
            if np.array_equal(entry.get("center"), np.asarray(snapshot.x_best)):
                self.sign = float(entry.get("sign", 1.0))
        self.improvements = 0

    def next(self, snapshot) -> MethodStep | MethodStop:
        if self._stop is not None:
            return self._stop
        if float(np.max(self.steps_by_axis)) < self.floor:
            self._stop = MethodStop("step_floor", {"max_step": float(np.max(self.steps_by_axis))})
            return self._stop
        n = self.context.dimension
        # Skip axes whose step already fell below the floor.
        for _ in range(2 * n):
            if self.steps_by_axis[self.axis] >= self.floor:
                break
            self._advance_axis()
        center = np.asarray(snapshot.x_best, dtype=float)
        direction = np.zeros(n)
        direction[self.axis] = self.sign
        step = float(self.steps_by_axis[self.axis])
        return MethodStep(points=(center + step * direction,), label="axis_probe",
                          note={"axis": int(self.axis), "sign": float(self.sign), "step": step},
                          radius_rule=RadiusRule("expand_on_success", value=step, cap=self.cap(),
                                                 floor=self.context.rhoend))

    def _advance_axis(self) -> None:
        self.axis = (self.axis + 1) % self.context.dimension
        self.sign = 1.0

    def observe(self, step: MethodStep, applied: Any, snapshot_after) -> None:
        axis = int(step.note["axis"])
        used = float(step.note["step"])
        if applied.improved:
            self.improvements += 1
            self.steps_by_axis[axis] *= self.expansion
            self._record(step, applied, axis=axis, step_used=used,
                         step_size=float(self.steps_by_axis[axis]))
            self._advance_axis()
            return
        if self.sign > 0:
            self.sign = -1.0
        else:
            self.steps_by_axis[axis] *= 0.5
            self._advance_axis()
        self._record(step, applied, axis=axis, step_used=used,
                     step_size=float(self.steps_by_axis[axis]))

    def finish(self, book: MethodBook, snapshot) -> dict[str, Any]:
        book.put("coordinate", {"steps": np.array(self.steps_by_axis, dtype=float),
                                "axis": int(self.axis), "sign": float(self.sign),
                                "center": np.array(snapshot.x_best, dtype=float),
                                "improvements": int(self.improvements),
                                "campaign_evaluations": int(self.evaluations)})
        return {"improvements": self.improvements,
                "max_step": float(np.max(self.steps_by_axis)),
                "min_step": float(np.min(self.steps_by_axis))}


# ----------------------------------------------------------------- newton jump
class NewtonJumpMethod(Method):
    """Newton iteration on the kernel's determined quadratic model.

    One evaluation at the unconstrained minimiser of the model (clipped to the
    step guard) tests the hypothesis that the objective is quadratic. With
    ``max_evaluations`` above one the campaign CHAINS: after an improving jump
    the model is refitted on the enlarged sample around the new incumbent and
    the next jump is taken, until a jump fails to improve, the model stops
    being positive definite, the predicted gain reaches rounding level, or the
    cap is spent. On a badly conditioned quadratic (where one jump is clipped
    or lands short) the chain is a linearly convergent Newton iteration that
    needs no trust-region evaluations between jumps.
    """

    family = "newton"
    kind = "newton_jump"

    def start(self, snapshot, book: MethodBook) -> None:
        self.prefer = str(self.params.get("model", "auto"))
        self.max_jumps = int(self.params.get("max_evaluations", 1))
        self._book = book
        previous = book.get("newton") or {}
        # Safety rail, kernel-enforced: a jump from an incumbent where a jump
        # already failed re-evaluates the same hypothesis with the same data
        # (the failed point is in the sample either way). Agents have
        # produced chains of dozens of such jumps; each one is an
        # evaluation spent to learn nothing new.
        if (
            not previous.get("improved", True)
            and previous.get("from_eval_id") == _incumbent_id(snapshot)
            and previous.get("sample_count") == snapshot.numerics.distinct_count()
        ):
            raise MethodError(
                "a Newton jump from this incumbent already failed with the same "
                "sample; run a campaign that adds information (trust region, line "
                "search, geometry rebuild) before jumping again"
            )
        ready, reason = self._prepare(snapshot)
        if not ready:
            raise MethodError(reason)
        self.jumps = 0
        self.improvements = 0
        self._last_improved: bool | None = None
        self._outcomes: list[dict[str, Any]] = []

    def _prepare(self, snapshot) -> tuple[bool, str]:
        """Fit the model at the current incumbent and compute the jump."""

        try:
            model, source = curvature_model(snapshot, self._book, prefer=self.prefer)
        except np.linalg.LinAlgError:
            return False, "Newton model analysis is numerically unavailable"
        if model is None:
            return False, f"newton_jump needs a determined quadratic model: {source.get('reason')}"
        try:
            solved = newton_step(model.gradient, model.hessian)
        except np.linalg.LinAlgError:
            return False, "Newton eigendecomposition is numerically unavailable"
        if not solved["positive_definite"]:
            return False, (
                "the quadratic model is not positive definite (smallest eigenvalue "
                f"{solved['eigenvalue_min']:.3g}); a Newton point is not a minimiser here"
            )
        step = np.asarray(solved["step"], dtype=float)
        self.regularised = bool(solved["regularised"])
        limit = 0.99 * self.context.max_step_multiplier * max(
            float(snapshot.radius), self.context.initial_radius)
        norm = float(np.linalg.norm(step))
        self.clipped = False
        if norm > limit:
            step = step * (limit / norm)
            self.clipped = True
        self.step = step
        self.predicted = float(model.value(np.asarray(snapshot.x_best) + step))
        self.source = source
        self.f_start = float(snapshot.f_best)
        self._from_eval_id = _incumbent_id(snapshot)
        self._sample_count = snapshot.numerics.distinct_count()
        return True, "ok"

    def next(self, snapshot) -> MethodStep | MethodStop:
        if self._stop is not None:
            return self._stop
        if self.jumps >= self.max_jumps:
            self._stop = MethodStop("jumped", {"jumps": self.jumps})
            return self._stop
        if self.jumps > 0:
            if not self._last_improved:
                self._stop = MethodStop("jump_failed", {"jumps": self.jumps,
                                                        "hint": "the last jump did not improve; "
                                                                "the model is not quadratic at that scale"})
                return self._stop
            ready, reason = self._prepare(snapshot)
            if not ready:
                self._stop = MethodStop("model_not_positive_definite"
                                        if "positive definite" in reason else "no_model",
                                        {"jumps": self.jumps, "reason": reason})
                return self._stop
            noise = 1e-14 * max(1.0, abs(self.f_start))
            if self.f_start - self.predicted <= noise or float(np.linalg.norm(self.step)) <= self.context.rhoend:
                self._stop = MethodStop("converged", {"jumps": self.jumps,
                                                      "predicted_gain": self.f_start - self.predicted})
                return self._stop
        return MethodStep(
            points=(np.asarray(snapshot.x_best, dtype=float) + self.step,),
            label="jump",
            note={"predicted_value": self.predicted, "jump_norm": float(np.linalg.norm(self.step)),
                  "clipped_to_step_guard": self.clipped, "regularised": self.regularised,
                  "model_source": self.source.get("source"), "jump_index": self.jumps + 1},
            predicted_reduction=max(self.f_start - self.predicted, 0.0),
            model_certified=True,
            radius_rule=RadiusRule("hold"),
        )

    def observe(self, step: MethodStep, applied: Any, snapshot_after) -> None:
        self.jumps += 1
        self._last_improved = bool(applied.improved)
        if applied.improved:
            self.improvements += 1
        record = self._record(step, applied, predicted_value=self.predicted, jump=self.jumps,
                              clipped=self.clipped)
        self._outcomes.append({"jump": self.jumps, "predicted_value": self.predicted,
                               "actual_value": record.get("value"), "improved": bool(applied.improved),
                               "ratio": applied.ratio, "clipped": self.clipped})

    def finish(self, book: MethodBook, snapshot) -> dict[str, Any]:
        last = self.steps[-1] if self.steps else {}
        book.put("newton", {"jump_norm": float(np.linalg.norm(self.step)),
                            "predicted_value": self.predicted,
                            "actual_value": last.get("value"),
                            "improved": bool(last.get("improved")),
                            "from_eval_id": int(self._from_eval_id),
                            "sample_count": int(snapshot.numerics.distinct_count()),
                            "jumps": int(self.jumps),
                            "improvements": int(self.improvements),
                            "campaign_evaluations": int(self.evaluations)})
        return {"predicted_value": self.predicted, "actual_value": last.get("value"),
                "improved": bool(last.get("improved")), "clipped": self.clipped,
                "model_source": self.source.get("source"),
                "jumps": int(self.jumps), "improvements": int(self.improvements),
                "chain": list(self._outcomes)}


# ----------------------------------------------------------------- geometry rebuild
class GeometryRebuildMethod(Method):
    family = "trust_region"
    kind = "run_geometry_rebuild"

    def start(self, snapshot, book: MethodBook) -> None:
        self.model_class = str(self.params.get("model", "quadratic"))
        self.length = float(self.params.get("length", 1.0)) * float(snapshot.radius)
        self.added = 0

    def _design_rank(self, snapshot) -> tuple[int, int, np.ndarray]:
        n = self.context.dimension
        views = list(snapshot.history.valid(unique=True))
        center = np.asarray(snapshot.x_best, dtype=float)
        points = np.array([view.x for view in views], dtype=float)
        scale = max(self.length, np.finfo(float).tiny)
        design = _features((points - center) / scale, self.model_class)
        singular = np.linalg.svd(design, compute_uv=False)
        tolerance = np.finfo(float).eps * max(design.shape) * (singular[0] if singular.size else 0.0)
        rank = int(np.sum(singular > tolerance))
        return rank, parameter_count(self.model_class, n), design

    def next(self, snapshot) -> MethodStep | MethodStop:
        if self._stop is not None:
            return self._stop
        n = self.context.dimension
        rank, count, design = self._design_rank(snapshot)
        if rank >= count:
            self._stop = MethodStop("determined", {"rank": rank, "parameter_count": count})
            return self._stop
        center = np.asarray(snapshot.x_best, dtype=float)
        q, _ = np.linalg.qr(self.context.rng.normal(size=(n, n)))
        candidates = np.vstack([np.eye(n), -np.eye(n), q.T, -q.T])
        features = _features(candidates, self.model_class)
        _, singular, rows = np.linalg.svd(design, full_matrices=False)
        tolerance = np.finfo(float).eps * max(design.shape) * (singular[0] if singular.size else 0.0)
        basis = rows[: int(np.sum(singular > tolerance))].T
        residual = features - (features @ basis) @ basis.T
        scores = np.linalg.norm(residual, axis=1)
        best = int(np.argmax(scores))
        return MethodStep(points=(center + self.length * candidates[best],), label="rebuild",
                          note={"rank_before": rank, "parameter_count": count,
                                "residual_score": float(scores[best])},
                          radius_rule=RadiusRule("hold"))

    def observe(self, step: MethodStep, applied: Any, snapshot_after) -> None:
        self.added += 1
        self._record(step, applied)

    def finish(self, book: MethodBook, snapshot) -> dict[str, Any]:
        rank, count, _ = self._design_rank(snapshot)
        return {"model": self.model_class, "rank": rank, "parameter_count": count,
                "points_added": self.added}


# ----------------------------------------------------------------- global surrogate
class GlobalSurrogateMethod(Method):
    """Evaluate the minimisers of one polynomial fitted to the whole sample.

    The fit and its candidates are computed once, at start: every candidate
    tests the same hypothesis, so one candidate's outcome does not change the
    next. A candidate that an improvement moved beyond the step guard of the
    new incumbent is skipped. The surrogate is not the kernel's local model,
    so a step carries no predicted reduction and never moves the radius.
    """

    family = "global_surrogate"
    kind = "run_global_surrogate"

    def start(self, snapshot, book: MethodBook) -> None:
        n = self.context.dimension
        self.max_candidates = int(self.params.get("max_evaluations", 3))
        starts = int(self.params.get("starts", 30))
        views = snapshot.history.distinct()
        if len(views) < minimum_points(n):
            raise MethodError(
                f"run_global_surrogate needs at least {minimum_points(n)} distinct valid points; "
                f"the sample has {len(views)}"
            )
        sample = np.array([view.x for view in views], dtype=float)
        values = np.array([float(view.value) for view in views])
        model = fit_global_surrogate(sample, values, self.context.rng)
        if model is None:
            raise MethodError(
                "the sample does not support a degree-2 polynomial fit: it needs more distinct "
                "points than 1.25 times the quadratic's coefficients, and at most 400 coefficients"
            )
        if not model.predictive:
            raise MethodError(
                f"the degree-{model.degree} fit does not predict held-out values: its RMSE is "
                f"{model.relative_error:.3g} of the value spread (at most "
                f"{PREDICTIVE_RELATIVE_ERROR:g} is needed); the objective is not polynomial at "
                "the scale of the sample"
            )
        evaluated = np.array([view.x for view in snapshot.history.records()], dtype=float)
        candidates = surrogate_candidates(
            model, sample, evaluated, np.asarray(snapshot.x_best, dtype=float),
            count=self.max_candidates, starts=starts, rng=self.context.rng,
            step_limit=self._step_limit(snapshot),
        )
        if not candidates:
            raise MethodError(
                "the fitted polynomial has no minimiser within the step guard that is not "
                "already evaluated"
            )
        self.model = model
        self._queue = list(enumerate(candidates, start=1))
        self.f_start = float(snapshot.f_best)
        self.tested = 0
        self.improvements = 0
        self.skipped = 0
        self._outcomes: list[dict[str, Any]] = []

    def _step_limit(self, snapshot) -> float:
        return 0.99 * self.context.max_step_multiplier * max(
            float(snapshot.radius), self.context.initial_radius)

    def next(self, snapshot) -> MethodStep | MethodStop:
        if self._stop is not None:
            return self._stop
        center = np.asarray(snapshot.x_best, dtype=float)
        limit = self._step_limit(snapshot)
        while self._queue:
            rank, (point, predicted) = self._queue.pop(0)
            if float(np.linalg.norm(point - center)) > limit:
                self.skipped += 1
                continue
            return MethodStep(
                points=(point,),
                label="candidate",
                note={"predicted_value": predicted, "candidate_rank": rank,
                      "degree": self.model.degree,
                      "holdout_rmse": self.model.holdout_rmse},
                predicted_reduction=None,
                model_certified=False,
                radius_rule=RadiusRule("hold"),
            )
        self._stop = MethodStop("candidates_exhausted", {"tested": self.tested,
                                                         "improvements": self.improvements,
                                                         "skipped": self.skipped})
        return self._stop

    def observe(self, step: MethodStep, applied: Any, snapshot_after) -> None:
        self.tested += 1
        if applied.improved:
            self.improvements += 1
        predicted = step.note["predicted_value"]
        record = self._record(step, applied, predicted_value=predicted,
                              candidate_rank=step.note["candidate_rank"])
        self._outcomes.append({"candidate_rank": step.note["candidate_rank"],
                               "predicted_value": predicted,
                               "actual_value": record.get("value"),
                               "improved": bool(applied.improved)})

    def finish(self, book: MethodBook, snapshot) -> dict[str, Any]:
        summary = {**self.model.describe(), "tested": int(self.tested),
                   "improvements": int(self.improvements), "skipped": int(self.skipped),
                   "f_start": self.f_start, "f_end": float(snapshot.f_best)}
        book.put("global_surrogate", dict(summary))
        return {**summary, "candidates": list(self._outcomes)}


# ----------------------------------------------------------------- agent analysis code
class AnalysisMethod(Method):
    """Evaluate the candidate points returned by the agent's own analysis code.

    The code runs once, at start, in a separate restricted process on a copy
    of the ledger (``engine/analysis_sandbox.py``); it never sees kernel state.
    Its candidates are evaluated in order, one per step. A candidate already
    evaluated, or beyond the step guard of the incumbent at its turn, is
    skipped. The code is not the kernel's model: a step carries no predicted
    reduction and never moves the radius, and running it never resets the
    kernel scale.
    """

    family = "analysis"
    kind = "run_analysis"
    holds_scale = True

    def start(self, snapshot, book: MethodBook) -> None:
        n = self.context.dimension
        data = ledger_data(snapshot, self._step_limit(snapshot))
        outcome = run_analysis_code(
            str(self.params.get("code", "")), data,
            seed=int(self.context.rng.integers(2**62)),
            timeout_s=float(self.params.get("timeout_s", DEFAULT_TIMEOUT_S)),
            helpers=self.context.analysis_helpers,
            block_scipy=self.context.analysis_block_scipy,
        )
        if outcome.error is not None:
            output = f"\nprinted before the error:\n{outcome.output[-2000:]}" if outcome.output else ""
            raise MethodError(f"the analysis code failed: {outcome.error}{output}")
        self.outcome = outcome
        evaluated = {tuple(np.asarray(view.x, dtype=float)) for view in snapshot.history.records()}
        self._queue = []
        self._skipped: list[dict[str, Any]] = []
        seen: set[tuple[float, ...]] = set()
        for rank, point in enumerate(outcome.candidates, start=1):
            key = tuple(point)
            if key in evaluated or key in seen:
                self._skipped.append({"candidate_rank": rank, "reason": "already evaluated"})
                continue
            seen.add(key)
            self._queue.append((rank, point.reshape(n)))
        self.f_start = float(snapshot.f_best)
        self.tested = 0
        self.improvements = 0
        self._outcomes: list[dict[str, Any]] = []

    def _step_limit(self, snapshot) -> float:
        return 0.99 * self.context.max_step_multiplier * max(
            float(snapshot.radius), self.context.initial_radius)

    def next(self, snapshot) -> MethodStep | MethodStop:
        if self._stop is not None:
            return self._stop
        center = np.asarray(snapshot.x_best, dtype=float)
        limit = self._step_limit(snapshot)
        while self._queue:
            rank, point = self._queue.pop(0)
            distance = float(np.linalg.norm(point - center))
            if distance > limit:
                self._skipped.append({"candidate_rank": rank, "reason": "beyond the step guard",
                                      "distance": distance, "step_guard": limit})
                continue
            return MethodStep(points=(point,), label="candidate", note={"candidate_rank": rank},
                              predicted_reduction=None, model_certified=False,
                              radius_rule=RadiusRule("hold"))
        self._stop = MethodStop("candidates_exhausted", {"tested": self.tested,
                                                         "improvements": self.improvements,
                                                         "skipped": len(self._skipped)})
        return self._stop

    def observe(self, step: MethodStep, applied: Any, snapshot_after) -> None:
        self.tested += 1
        if applied.improved:
            self.improvements += 1
        record = self._record(step, applied, candidate_rank=step.note["candidate_rank"])
        self._outcomes.append({"candidate_rank": step.note["candidate_rank"],
                               "value": record.get("value"), "improved": bool(applied.improved)})

    def finish(self, book: MethodBook, snapshot) -> dict[str, Any]:
        outcome = self.outcome
        summary = {"candidates_returned": len(outcome.candidates) + outcome.dropped_candidates,
                   "candidates_dropped_over_20": outcome.dropped_candidates,
                   "tested": int(self.tested), "improvements": int(self.improvements),
                   "skipped": len(self._skipped), "f_start": self.f_start,
                   "f_end": float(snapshot.f_best), "seconds": round(outcome.seconds, 3),
                   "scipy_available": outcome.scipy}
        book.put("analysis", dict(summary))
        return {**summary, "output": outcome.output, "output_truncated": outcome.truncated,
                "candidates": list(self._outcomes), "skipped_candidates": list(self._skipped)}


METHODS: dict[str, type[Method]] = {
    TrustRegionMethod.kind: TrustRegionMethod,
    LineSearchMethod.kind: LineSearchMethod,
    PollSweepMethod.kind: PollSweepMethod,
    CoordinateSearchMethod.kind: CoordinateSearchMethod,
    NewtonJumpMethod.kind: NewtonJumpMethod,
    GeometryRebuildMethod.kind: GeometryRebuildMethod,
    GlobalSurrogateMethod.kind: GlobalSurrogateMethod,
    AnalysisMethod.kind: AnalysisMethod,
}


def build_method(kind: str, params: Mapping[str, Any], context: MethodContext) -> Method:
    try:
        factory = METHODS[kind]
    except KeyError:
        raise MethodError(f"unknown campaign {kind!r}; known: {sorted(METHODS)}") from None
    return factory(params, context)
