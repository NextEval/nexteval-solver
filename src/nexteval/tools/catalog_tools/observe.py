"""The read-only observation tools.

Every observer is a pure function of the frozen snapshot, costs no objective
evaluations, and returns bounded JSON-safe data. Vectors longer than
``MAX_VECTOR`` are summarised rather than dumped, so an observation stays a
readable prompt section in high dimension instead of becoming a wall of
numbers. These are *observation payload limits*: they bound what is rendered
into a prompt, never which points the solver may propose or evaluate, and
they do not constrain the problem dimension.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from nexteval.catalog.manuals import (
    STRUCTURE,
    COVARIANCE_STATE,
    DECISION_LOG,
    DIRECTIONAL_EVIDENCE,
    DISPERSION,
    GEOMETRY,
    GEOMETRY_DEBT,
    HISTORY_DIGEST,
    LOCAL_MODEL,
    NOISE_EVIDENCE,
    PROGRESS,
    TRUST_REGION,
)
from nexteval.engine.snapshot import SolverSnapshot
from nexteval.numerics.estimators import three_point_difference
from nexteval.numerics.model import MODEL_CLASSES, parameter_count
from nexteval.numerics.structure import quadratic_consistency

# Observation *payload* limits (prompt-rendering truncation only; see the
# module docstring). They never constrain dimension, budget, or proposals.
MAX_VECTOR = 12
MAX_POINTS = 5
MAX_SERIES = 10
GEOMETRY_SCALES: tuple[float, ...] = (0.5, 1.0, 2.0)


def _vector(values: Any) -> list[float] | None:
    array = np.asarray(values, dtype=float).ravel()
    if array.size > MAX_VECTOR:
        return None
    return [float(v) for v in array]


def _downsample(series: Sequence[float], limit: int = MAX_SERIES) -> list[float]:
    values = list(series)
    if len(values) <= limit:
        return [float(v) for v in values]
    indices = np.linspace(0, len(values) - 1, limit).round().astype(int)
    return [float(values[i]) for i in indices]


class CatalogObserver:
    """Binds an observer implementation to its catalog manual."""

    def __init__(self, manual) -> None:
        self.manual = manual
        self.name = manual.tool_id
        self.eager = manual.eager

    def observe(self, snapshot: SolverSnapshot) -> Mapping[str, Any]:
        raise NotImplementedError


class ProgressObserver(CatalogObserver):
    def __init__(self) -> None:
        super().__init__(PROGRESS)

    def observe(self, snapshot: SolverSnapshot) -> Mapping[str, Any]:
        valid = snapshot.history.valid(unique=False)
        best_so_far = float("inf")
        last_improvement = 0
        improvements = 0
        trajectory: list[float] = []
        for index, view in enumerate(valid):
            value = float(view.value)
            if value < best_so_far:
                best_so_far = value
                last_improvement = index
                improvements += 1
            trajectory.append(best_so_far)
        stagnation = max(0, len(valid) - 1 - last_improvement)

        recent = 0.0
        if len(trajectory) >= 2:
            window = max(1, min(5, len(trajectory) - 1))
            earlier = trajectory[-1 - window]
            latest = trajectory[-1]
            denominator = max(abs(earlier), 1e-12)
            recent = float((earlier - latest) / denominator)
        return {
            "valid_requests": len(valid),
            "improvements": improvements,
            "stagnation": stagnation,
            "best_value": snapshot.f_best,
            "budget_fraction_used": (
                float(snapshot.nfev / snapshot.maxfev) if snapshot.maxfev else 0.0
            ),
            "remaining_evaluations": snapshot.remaining,
            "recent_relative_improvement": recent,
        }


class HistoryDigestObserver(CatalogObserver):
    def __init__(self) -> None:
        super().__init__(HISTORY_DIGEST)

    def observe(self, snapshot: SolverSnapshot) -> Mapping[str, Any]:
        records = snapshot.history.records()
        valid = snapshot.history.valid(unique=False)
        distinct = snapshot.history.valid(unique=True)
        if not valid:
            return {"total": {"ledger": len(records), "valid": 0, "distinct": 0}}

        values = np.array([float(view.value) for view in valid])
        best_series = np.minimum.accumulate(values)
        points = np.array([view.x for view in distinct], dtype=float)
        order = np.argsort([float(view.value) for view in distinct])
        top = [
            {
                "x": _vector(distinct[index].x),
                "value": float(distinct[index].value),
            }
            for index in order[:MAX_POINTS]
        ]
        centroid = points.mean(axis=0)
        span = {
            "min": _vector(points.min(axis=0)),
            "max": _vector(points.max(axis=0)),
        }
        return {
            "total": {
                "ledger": len(records),
                "valid": len(valid),
                "invalid": len(records) - len(valid),
                "distinct": len(distinct),
            },
            "best_trajectory": _downsample(best_series.tolist()),
            "value_quantiles": {
                "min": float(values.min()),
                "q25": float(np.percentile(values, 25)),
                "median": float(np.median(values)),
                "q75": float(np.percentile(values, 75)),
                "max": float(values.max()),
            },
            "coordinate_span": span,
            "top_points": top,
            "incumbent_offset": float(np.linalg.norm(snapshot.x_best - centroid)),
        }


class GeometryObserver(CatalogObserver):
    def __init__(self) -> None:
        super().__init__(GEOMETRY)

    def _at_scale(
        self, offsets: np.ndarray, dimension: int
    ) -> dict[str, Any]:
        if not len(offsets):
            return {"point_count": 0, "affine_rank": 0, "poisedness_proxy": 0.0}
        singular = np.linalg.svd(offsets, compute_uv=False)
        tolerance = np.finfo(float).eps * max(offsets.shape) * singular[0]
        rank = int(np.sum(singular > tolerance))
        smallest = float(singular[rank - 1]) if rank else 0.0
        largest = float(singular[0]) if singular.size else 0.0
        full = rank >= min(dimension, offsets.shape[0])
        return {
            "point_count": int(offsets.shape[0]),
            "affine_rank": rank,
            "condition": float(largest / smallest) if smallest > 0 else None,
            "poisedness_proxy": float(smallest / largest) if largest > 0 else 0.0,
            "singular_values": _vector(singular),
            "well_poised": bool(full and smallest > 0 and smallest / largest > 1e-3),
        }

    def observe(self, snapshot: SolverSnapshot) -> Mapping[str, Any]:
        points, _ = snapshot.numerics.sample()
        scale = max(snapshot.radius, np.finfo(float).eps)
        if not len(points):
            weak = np.zeros(snapshot.dimension)
            weak[0] = 1.0
            return {
                "point_count": 0,
                "affine_rank": 0,
                "poisedness_proxy": 0.0,
                "weak_direction": weak.tolist(),
                "scales": {},
            }

        offsets = (points - snapshot.x_best) / scale
        distances = np.linalg.norm(offsets, axis=1)
        nonzero = offsets[distances > 0]

        scales: dict[str, Any] = {}
        for factor in GEOMETRY_SCALES:
            within = nonzero[np.linalg.norm(nonzero, axis=1) <= factor]
            scales[f"{factor:g}x"] = self._at_scale(within, snapshot.dimension)

        current = self._at_scale(nonzero, snapshot.dimension)
        weak = np.zeros(snapshot.dimension)
        weak[snapshot.decision_id % snapshot.dimension] = 1.0
        if len(nonzero):
            _, _, right = np.linalg.svd(nonzero, full_matrices=True)
            candidate = right[-1]
            norm = float(np.linalg.norm(candidate))
            if norm > 1e-14:
                weak = candidate / norm

        pairwise = None
        if len(points) >= 2:
            differences = points[:, None, :] - points[None, :, :]
            matrix = np.linalg.norm(differences, axis=-1) / scale
            np.fill_diagonal(matrix, np.inf)
            pairwise = float(matrix.min())

        return {
            **current,
            "scales": scales,
            "weak_direction": weak.tolist() if snapshot.dimension <= MAX_VECTOR
            else None,
            "min_pairwise_distance": pairwise,
            "scaled_distances": _vector(distances),
        }


#: Recent class-attributed realized ratios kept in the credibility view,
#: and how many of the most recent ones decide the narration. Bounds only;
#: never problem-, dimension-, or budget-specific.
MAX_ATTRIBUTED_RATIOS = 5
RATIO_VERDICT_WINDOW = 3


def _attributed_outcomes(
    decisions: Mapping[str, Any] | None, class_name: str
) -> list[dict[str, Any]]:
    """Recent settled decisions whose KERNEL-REALIZED model class is this
    one, with their ratio and acceptance outcome.

    Attribution uses only the ``model_class`` the kernel persisted at
    settlement time — never the class selected NOW (it can change with
    later evaluations) and never an inference from ``model: "auto"``
    parameters. A record without the persisted field stays unattributed.
    """

    if not isinstance(decisions, Mapping):
        return []
    out: list[dict[str, Any]] = []
    for record in decisions.get("recent") or ():
        if not isinstance(record, Mapping):
            continue
        if record.get("model_class") != class_name:
            continue
        ratio = record.get("ratio")
        if ratio is None:
            continue
        out.append(
            {"ratio": float(ratio), "improved": bool(record.get("improved"))}
        )
    return out[-MAX_ATTRIBUTED_RATIOS:]


def _credibility_view(
    report: dict,
    *,
    realized_outcomes: list[dict[str, Any]] | None = None,
) -> dict:
    """Label in-sample residuals so they cannot be read as prediction error.

    An agent can treat a tiny
    interpolation RMSE as evidence of an excellent model while the
    realized step ratios are negative and LOO is undefined — the exact
    over-trust Conn–Scheinberg–Vicente's fully-linear theory warns about:
    interpolation fits the sample by construction; predictive claims need
    held-out (LOO) error, poisedness, and realized ratios. For a usable
    fit WITHOUT LOO the narration is therefore dynamic: it folds in the
    class-attributed recent realized ratios (the only empirical evidence
    there is) and can only ever read as contradicted, unvalidated, or
    scale-locally consistent — never as trusted.
    """

    view = dict(report)
    if "rmse" in view:
        view["in_sample_rmse"] = view.pop("rmse")
    if "loo_rmse" in view:
        view["predictive_rmse_loo"] = view.pop("loo_rmse")
    if "certified" in view:
        # The internal flag proves full rank, conditioning, and locality of
        # the interpolation set — NOTHING about error against the unknown
        # objective. Present it as what it is.
        view["geometry_adequate"] = view.pop("certified")
    if view.get("usable"):
        has_loo = view.get("predictive_rmse_loo") is not None
        view["predictive_evidence"] = "loo" if has_loo else "none"
        if not has_loo:
            outcomes = list(realized_outcomes or [])
            view["recent_realized_ratios"] = [o["ratio"] for o in outcomes]
            verdict = outcomes[-RATIO_VERDICT_WINDOW:]
            contradicted = any(
                o["ratio"] < 0.0 or not o["improved"] for o in verdict
            )
            if not outcomes:
                view["credibility"] = (
                    "interpolation_unvalidated: in_sample_rmse is ~0 by "
                    "construction and is NOT predictive evidence; there is "
                    "no LOO and no realized step `ratio` with this model "
                    "class yet. geometry_adequate plus smoothness "
                    "assumptions is theory-conditional support only"
                )
            elif contradicted:
                view["credibility"] = (
                    "interpolation_contradicted: no LOO, and recent steps "
                    "with this model class include a negative ratio or a "
                    "kernel-rejected (non-improving) outcome "
                    f"(min ratio {min(o['ratio'] for o in verdict):.3g}) — "
                    "do not rely on this model at this scale"
                )
            else:
                view["credibility"] = (
                    "interpolation_kernel_accepted_recently: still "
                    "unvalidated — no LOO. The kernel accepted the recent "
                    "steps taken with this model class, but step acceptance "
                    "is a control outcome, not predictive calibration: a "
                    "small positive ratio can be directionally useful and "
                    "badly calibrated at once"
                )
        else:
            view["credibility"] = (
                "regression_with_loo: predictive_rmse_loo estimates "
                "out-of-sample error"
            )
    return view


class LocalModelObserver(CatalogObserver):
    def __init__(self) -> None:
        super().__init__(LOCAL_MODEL)

    def observe(self, snapshot: SolverSnapshot) -> Mapping[str, Any]:
        supported = snapshot.numerics.supported_classes()
        payload: dict[str, Any] = {
            "sample_count": snapshot.numerics.distinct_count(),
            "supported_classes": list(supported),
            "parameter_counts": {
                name: parameter_count(name, snapshot.dimension) for name in MODEL_CLASSES
            },
        }
        chosen = snapshot.model_fit("auto")
        selected_class = chosen.model.model_class if chosen.model is not None else None
        for name in MODEL_CLASSES:
            if name not in supported:
                payload[name] = {
                    "usable": False,
                    "reason": "sample smaller than the parameter count",
                    "parameter_count": parameter_count(name, snapshot.dimension),
                }
                continue
            payload[name] = _credibility_view(
                snapshot.model_fit(name).to_dict(payload_vector_limit=MAX_VECTOR),
                realized_outcomes=_attributed_outcomes(snapshot.decisions, name),
            )
        payload["selected_class"] = selected_class
        payload["selected_usable"] = chosen.usable
        # Geometry debt of the NEAREST fit sample — the subset a fit will
        # actually use, not the global distinct set. A sample can pass every
        # count threshold above and still be rank-deficient here; policies
        # that gate on counts alone are blind to that state.
        debt_classes = {"linear"}
        if payload["selected_class"] is not None:
            debt_classes.add(str(payload["selected_class"]))
        payload["fit_sample"] = {
            name: snapshot.numerics.fit_sample_debt(name)
            for name in sorted(debt_classes)
        }
        return payload


class DecisionLogObserver(CatalogObserver):
    def __init__(self) -> None:
        super().__init__(DECISION_LOG)

    def observe(self, snapshot: SolverSnapshot) -> Mapping[str, Any]:
        view = dict(snapshot.decisions or {})
        if not view:
            return {"total_decisions": 0, "window": 0, "rejected_decisions": 0,
                    "by_tool": {}, "recent": [], "last_rejected": None}
        return view


class TrustRegionObserver(CatalogObserver):
    def __init__(self) -> None:
        super().__init__(TRUST_REGION)

    def observe(self, snapshot: SolverSnapshot) -> Mapping[str, Any]:
        state = dict(snapshot.trust_region_state)
        state.setdefault("radius", snapshot.radius)
        state.setdefault("initial_radius", snapshot.initial_radius)
        # Mirror of the kernel-owned scale block returned on the last
        # settled action, so reading it here and reading an action result
        # can never tell different stories. Bounded; no new observer.
        # Before ANY action has settled there is no block, and the honest
        # answer is null — never a fabricated one, and never an error from
        # copying it. Reading this diagnostic first must simply work.
        progress = state.get("scale_progress")
        state["scale_progress"] = dict(progress) if isinstance(progress, Mapping) else None
        state["radius_ratio"] = float(
            snapshot.radius / max(snapshot.initial_radius, np.finfo(float).eps)
        )
        sweep = state.get("poll_sweep")
        if isinstance(sweep, Mapping):
            # Bounded summary only: the frozen basis matrix is internal
            # plumbing for the trusted poll tool, not agent reading matter.
            evaluated_count = len(tuple(sweep.get("evaluated", ())))
            invalid_count = len(tuple(sweep.get("invalid", ())))
            state["poll_sweep"] = {
                "basis_name": sweep.get("basis_name"),
                "basis_realized": sweep.get("basis_realized"),
                "size": sweep.get("size"),
                "evaluated_count": evaluated_count,
                "invalid_count": invalid_count,
                # UNBLOCKED remaining — consistent with the tool annotation
                # and the kernel-realized result view.
                "directions_remaining": int(sweep.get("size", 0))
                - evaluated_count
                - invalid_count,
                "length": sweep.get("length"),
                "length_multiplier": sweep.get("length_multiplier"),
            }
        return state


#: A coherent tail extends backwards from the LATEST successful
#: displacement only while consecutive turn cosines stay strictly above
#: this threshold. A nonpositive turn (a reversal or right angle) ends it:
#: averaging across a reversal points the synthesized direction into the
#: wrong region, so the resultant is restricted to the latest coherent run.
COHERENT_TURN_MIN = 0.0


def _successful_displacement_evidence(snapshot: SolverSnapshot) -> dict[str, Any]:
    """Rotation/direction evidence from the incumbent-improving steps.

    Mechanically derived from the ledger (ES/CMA-ES evolution-path idea,
    Hansen & Ostermeier 2001): the sequence of displacements between
    successive incumbents traces the path the search actually descended.
    ``turn_cosines`` near 1 mean straight travel; consistently below 1, a
    curving path. ``latest_successful_unit_direction`` is always the raw
    latest improving direction; the synthesized ``coherent_tail`` resultant
    is NOT a tangent estimate of anything global — it is the normalized
    resultant of the latest run of displacements whose consecutive turn
    cosines exceed ``COHERENT_TURN_MIN``, with the tail length and rule
    reported so the agent can judge from the raw sequence itself.
    Dimension- and budget-generic; carries no problem identity.
    """

    displacements: list[np.ndarray] = []
    best_so_far = float("inf")
    previous_best: np.ndarray | None = None
    for view in snapshot.history.records():
        if not view.valid or view.value is None:
            continue
        value = float(view.value)
        if value < best_so_far:
            point = np.asarray(view.x, dtype=float)
            if previous_best is not None:
                step = point - previous_best
                if float(np.linalg.norm(step)) > 1e-14:
                    displacements.append(step)
            best_so_far = value
            previous_best = point
    if not displacements:
        return {"status": "insufficient_evidence", "count": 0}
    recent = displacements[-MAX_POINTS:]
    units = [step / np.linalg.norm(step) for step in recent]
    turn_cosines = [
        float(units[i] @ units[i + 1]) for i in range(len(units) - 1)
    ]
    # Latest coherent tail: walk backwards from the newest displacement,
    # stopping BEFORE the first turn cosine at or below the threshold.
    tail_length = 1
    for cosine in reversed(turn_cosines):
        if cosine <= COHERENT_TURN_MIN:
            break
        tail_length += 1
    tail = units[-tail_length:]
    resultant = np.sum(tail, axis=0)
    resultant_norm = float(np.linalg.norm(resultant))
    resultant_unit = (
        resultant / resultant_norm if resultant_norm > 1e-14 else None
    )
    return {
        "status": "ok",
        "count": len(displacements),
        "unit_displacements": [_vector(unit) for unit in units],
        "step_norms": [float(np.linalg.norm(step)) for step in recent],
        "turn_cosines": turn_cosines,
        "latest_successful_unit_direction": _vector(units[-1]),
        "coherent_tail": {
            "length": tail_length,
            "rule": (
                "latest consecutive successful displacements with pairwise "
                f"turn cosine > {COHERENT_TURN_MIN:g}; a resultant, not a "
                "tangent estimate"
            ),
            "resultant_unit": (
                _vector(resultant_unit) if resultant_unit is not None else None
            ),
            "resultant_max_axis_alignment": (
                float(np.max(np.abs(resultant_unit)))
                if resultant_unit is not None
                else None
            ),
        },
    }


# A numerical collinearity tolerance, not an angle at which derivatives along
# different lines can be interchanged. In particular, cosine > .999 is unsafe.
COLLINEAR_UNIT_TOL = 64 * np.finfo(float).eps


def _directional_sample(snapshot: SolverSnapshot) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Finite off-center samples only; never modify or re-evaluate the ledger."""
    points, values = snapshot.numerics.sample()
    base = np.asarray(snapshot.x_best, dtype=float)
    empty = (np.empty((0, base.size)), np.empty(0), np.empty(0))
    if not len(points) or not np.all(np.isfinite(base)) or not np.isfinite(snapshot.f_best):
        return empty
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        offsets = np.asarray(points, dtype=float) - base
        distances = np.linalg.norm(offsets, axis=1)
        usable = (np.all(np.isfinite(offsets), axis=1) & np.isfinite(values)
                  & np.isfinite(distances) & (distances > 1e-14))
        return (offsets[usable] / distances[usable, None],
                distances[usable], np.asarray(values)[usable])


def _opposite_samples(units: np.ndarray, index: int) -> np.ndarray:
    return np.flatnonzero(np.linalg.norm(units + units[index], axis=1) <= COLLINEAR_UNIT_TOL)


class DirectionalEvidenceObserver(CatalogObserver):
    def __init__(self) -> None:
        super().__init__(DIRECTIONAL_EVIDENCE)

    def observe(self, snapshot: SolverSnapshot) -> Mapping[str, Any]:
        base = np.asarray(snapshot.x_best, dtype=float)
        base_value = float(snapshot.f_best)
        unit_vectors, distances, values = _directional_sample(snapshot)
        directions: list[dict[str, Any]] = []
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            slopes = (values - base_value) / distances

        order = np.argsort(slopes, kind="stable")
        order = order[np.isfinite(slopes[order])]
        for index in order[:MAX_POINTS]:
            unit = unit_vectors[index]
            entry: dict[str, Any] = {
                "direction": _vector(unit),
                "step": float(distances[index]),
                "directional_derivative": float(slopes[index]),
            }
            mirror = _opposite_samples(unit_vectors, int(index))
            if len(mirror):
                other = min(mirror, key=lambda j: (distances[j], tuple(unit_vectors[j])))
                first, second = three_point_difference(
                    base_value, values[index], values[other], distances[index], distances[other]
                )
                entry["opposite_step"] = float(distances[other])
                entry["collinearity_residual"] = float(np.linalg.norm(unit + unit_vectors[other]))
                if np.isfinite(first):
                    entry["central_derivative"] = first
                if np.isfinite(second):
                    entry["second_difference"] = second
            directions.append(entry)

        alignment = None
        fit = snapshot.model_fit("auto") if directions else None
        if fit is not None and fit.usable and fit.model is not None:
            gradient = fit.model.gradient
            norm = float(np.linalg.norm(gradient))
            best = unit_vectors[int(order[0])]
            if np.isfinite(norm) and norm > 1e-14:
                alignment = float(best @ (-gradient / norm))
        return {
            "directions": directions,
            "center": _vector(base) if np.all(np.isfinite(base)) else None,
            "center_value": base_value if np.isfinite(base_value) else None,
            "pairing_rule": "nearest opposite collinear sample; unequal-spacing quadratic interpolation",
            "collinearity_tolerance": COLLINEAR_UNIT_TOL,
            "note": "Observed-value estimates, not certified derivatives or noise estimates; no new evaluations.",
            "model_gradient_alignment": alignment,
            "best_observed_direction": directions[0]["direction"] if directions else None,
            "successful_displacements": _successful_displacement_evidence(snapshot),
            "status": "ok" if directions else "insufficient_evidence",
        }


class DispersionObserver(CatalogObserver):
    def __init__(self) -> None:
        super().__init__(DISPERSION)

    def observe(self, snapshot: SolverSnapshot) -> Mapping[str, Any]:
        points, _ = snapshot.numerics.sample()
        records = snapshot.history.records()
        scale = max(snapshot.radius, np.finfo(float).eps)
        if len(points) < 2:
            return {
                "distinct_points": int(len(points)),
                "duplicate_count": len(records) - int(len(points)),
                "status": "insufficient_evidence",
            }
        differences = points[:, None, :] - points[None, :, :]
        matrix = np.linalg.norm(differences, axis=-1) / scale
        np.fill_diagonal(matrix, np.inf)
        nearest = matrix.min(axis=1)
        upper = matrix[np.triu_indices(len(points), k=1)]
        finite = upper[np.isfinite(upper)]
        offsets = (points - snapshot.x_best) / scale
        return {
            "distinct_points": int(len(points)),
            "duplicate_count": len(records) - int(len(points)),
            "min_pairwise": float(nearest.min()),
            "mean_pairwise": float(finite.mean()) if finite.size else None,
            "fill_distance_proxy": float(nearest.max()),
            "coordinate_coverage": _vector(offsets.max(axis=0) - offsets.min(axis=0)),
            "status": "ok",
        }


class NoiseEvidenceObserver(CatalogObserver):
    def __init__(self) -> None:
        super().__init__(NOISE_EVIDENCE)

    def observe(self, snapshot: SolverSnapshot) -> Mapping[str, Any]:
        records = [view for view in snapshot.history.records() if view.valid]
        by_key: dict[bytes, list[float]] = {}
        for view in records:
            key = np.ascontiguousarray(view.x, dtype=np.float64).tobytes()
            by_key.setdefault(key, []).append(float(view.value))
        repeats = {key: values for key, values in by_key.items() if len(values) > 1}
        disagreement = max(
            (max(values) - min(values) for values in repeats.values()), default=None
        )

        triples = 0
        second_differences: list[float] = []
        base_value = float(snapshot.f_best)
        units, distances, values = _directional_sample(snapshot)
        for index in range(len(units)):
            for other in _opposite_samples(units, index):
                if other <= index:
                    continue
                _, curvature = three_point_difference(
                    base_value, values[index], values[other], distances[index], distances[other]
                )
                if np.isfinite(curvature):
                    triples += 1
                    second_differences.append(abs(curvature))

        if repeats and disagreement is not None and disagreement > 0:
            status = "repeats_disagree"
        elif repeats:
            status = "consistent_with_deterministic"
        else:
            status = "insufficient_evidence"
        # Say what the run's cache actually does rather than assuming a
        # deterministic scope: under caching repeats are never re-measured.
        caching = getattr(snapshot, "evaluation_cache", None)
        if caching is True:
            note = ("Evaluation caching is on: a re-proposed point is answered from the "
                    "ledger without a new measurement, so replicate evidence cannot "
                    "accumulate.")
        elif caching is False:
            note = ("Evaluation caching is off: every repeat above is a separate "
                    "measurement, and re-proposing a point spends one evaluation.")
        else:
            note = ("The evaluation-cache setting of this run was not reported, so whether "
                    "repeats could be re-measured is unknown.")
        return {
            "repeat_count": len(repeats),
            "repeat_disagreement": disagreement,
            "collinear_triples": triples,
            "second_difference_scale": (
                float(np.median(second_differences)) if second_differences else None
            ),
            "status": status,
            "evaluation_cache": caching,
            "note": note + " The second-difference scale mixes curvature and observation noise; it is not a noise-level estimate.",
        }


class CovarianceStateObserver(CatalogObserver):
    def __init__(self) -> None:
        super().__init__(COVARIANCE_STATE)

    def observe(self, snapshot: SolverSnapshot) -> Mapping[str, Any]:
        estimate = snapshot.covariance()
        payload = estimate.to_dict(payload_vector_limit=MAX_VECTOR)
        payload["dimension"] = snapshot.dimension
        payload["guidance"] = (
            "Covariance adaptation needs roughly n^2/mu_eff generations to take effect; "
            "at this budget treat an unreliable shape as isotropic."
        )
        return payload


class GeometryDebtObserver(CatalogObserver):
    """What the nearest fit sample still lacks, per model class.

    Adds no mathematics: ``fit_sample_debt`` is already kernel-owned,
    memoised, and used internally by the repair tool. Until now it was
    unreadable from outside the kernel, so an agent could see that geometry
    was poor (``geometry.poisedness_proxy``) without being able to ask what
    specifically was missing or which class a repair would actually
    determine. That asymmetry is the gap this closes.

    Read-only over kernel state and it spends NO objective evaluations: every
    number here is computed from points already in the ledger.
    """

    def __init__(self) -> None:
        super().__init__(GEOMETRY_DEBT)

    def observe(self, snapshot: SolverSnapshot) -> Mapping[str, Any]:
        numerics = snapshot.numerics
        # The class the kernel would actually fit, plus every class the
        # current sample could support: a decision comparing "what would it
        # cost to determine a richer model" needs both.
        supported = tuple(numerics.supported_classes())
        primary = supported[-1] if supported else MODEL_CLASSES[0]
        payload = dict(numerics.fit_sample_debt(primary))
        classes = {
            name: dict(numerics.fit_sample_debt(name)) for name in MODEL_CLASSES
        }
        payload["classes"] = classes
        payload["supported_classes"] = list(supported)
        return payload


class StructureObserver(CatalogObserver):
    """Whole-sample quadratic consistency and the Newton point (zero cost)."""

    def __init__(self) -> None:
        super().__init__(STRUCTURE)

    def observe(self, snapshot: SolverSnapshot) -> Mapping[str, Any]:
        points, values = snapshot.numerics.sample()
        # Scale by the sample's own spread when the radius has collapsed far
        # below it (see engine.methods.analysis_scale); a fit normalised by a
        # 1e-10 radius over a 1e-3 sample is numerically meaningless.
        scale = max(snapshot.radius, np.finfo(float).eps)
        if len(points) >= 2:
            distances = np.linalg.norm(points - snapshot.x_best, axis=1)
            distances = np.sort(distances[distances > 0.0])[: 2 * snapshot.dimension + 1]
            if distances.size:
                scale = max(scale, float(np.median(distances)))
        analysis = quadratic_consistency(points, values, snapshot.x_best, scale,
                                         radius=snapshot.radius)
        payload = analysis.to_dict(payload_vector_limit=MAX_VECTOR)
        payload["distinct_points"] = int(len(points))
        payload["dimension"] = int(snapshot.dimension)
        return {"quadratic": payload}


def observers() -> list[CatalogObserver]:
    """The observations of nexteval.toolset/1, in catalog order."""

    return [
        ProgressObserver(),
        DecisionLogObserver(),
        HistoryDigestObserver(),
        GeometryObserver(),
        LocalModelObserver(),
        TrustRegionObserver(),
        DirectionalEvidenceObserver(),
        DispersionObserver(),
        NoiseEvidenceObserver(),
        CovarianceStateObserver(),
        GeometryDebtObserver(),
        StructureObserver(),
    ]
