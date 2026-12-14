"""Zero-cost structural analyses of the evaluated sample.

Everything here reads ``(x, f)`` pairs already paid for and returns evidence a
strategist can act on: whether the whole sample is consistent with a single
quadratic (and where that quadratic's minimiser lies), and how anisotropic
the determined curvature is. Nothing here proposes or evaluates a point.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .model import _features, parameter_count

#: Relative residual below which a regression quadratic is "consistent" with
#: every sampled value: the fit explains the data to a part in 1e6 of the
#: observed value spread, which noise-free floating point achieves on a true
#: quadratic and no smooth non-quadratic achieves on a spread sample.
QUADRATIC_CONSISTENCY_TOLERANCE = 1e-6

#: Eigenvalues of a fitted Hessian below this fraction of the largest one are
#: unresolved by double-precision regression on function values: their sign
#: is rounding noise. A Hessian is treated as positive definite when no
#: eigenvalue is more negative than this floor, and the Newton step damps the
#: unresolved directions to the floor instead of dividing by noise. Observed:
#: on a linear least-squares objective whose true Hessian spans thirteen
#: decades, two identical fits over the same points in different row orders
#: disagreed on the sign of the smallest eigenvalue, so one code path stopped
#: a campaign for a jump the other refused.
CURVATURE_RESOLUTION = 1e-10


def newton_step(gradient: np.ndarray, hessian: np.ndarray) -> dict[str, Any]:
    """The regularised Newton step of a quadratic model.

    Returns ``positive_definite`` (to the curvature resolution), the step
    (``None`` when the Hessian is indefinite beyond that resolution), the
    eigenvalue range, and ``regularised`` -- whether any direction was damped
    to the floor.
    """

    symmetric = 0.5 * (np.asarray(hessian, dtype=float) + np.asarray(hessian, dtype=float).T)
    gradient = np.asarray(gradient, dtype=float)
    eigenvalues, vectors = np.linalg.eigh(symmetric)
    e_min, e_max = float(eigenvalues[0]), float(eigenvalues[-1])
    floor = CURVATURE_RESOLUTION * max(e_max, 0.0)
    positive = bool(e_max > 0.0 and e_min > -floor)
    if not positive:
        return {"positive_definite": False, "step": None, "eigenvalue_min": e_min,
                "eigenvalue_max": e_max, "regularised": False}
    clamped = np.maximum(eigenvalues, floor if floor > 0.0 else np.finfo(float).tiny)
    regularised = bool(np.any(eigenvalues < clamped))
    step = -vectors @ ((vectors.T @ gradient) / clamped)
    return {"positive_definite": True, "step": step, "eigenvalue_min": e_min,
            "eigenvalue_max": e_max, "regularised": regularised}


@dataclass(frozen=True)
class QuadraticConsistency:
    checked: bool
    reason: str
    sample_count: int
    parameter_count: int
    surplus: int
    relative_residual: float | None
    loo_relative_error: float | None
    consistent: bool
    positive_definite: bool | None
    condition: float | None
    eigenvalue_min: float | None
    eigenvalue_max: float | None
    newton_point: np.ndarray | None
    newton_distance_over_radius: float | None
    predicted_minimum: float | None
    gradient_norm_at_incumbent: float | None
    #: The fitted quadratic expressed at the incumbent (true coordinates):
    #: gradient at the incumbent, Hessian, and the model value there. Shared
    #: with the Newton jump so the stop that says "consistent" and the jump
    #: that acts on it never disagree by a refit in a different row order.
    gradient: np.ndarray | None = None
    hessian: np.ndarray | None = None
    value_at_incumbent: float | None = None
    regularised: bool = False

    def to_dict(self, *, payload_vector_limit: int = 12) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "checked": self.checked,
            "reason": self.reason,
            "sample_count": self.sample_count,
            "parameter_count": self.parameter_count,
            "surplus_points": self.surplus,
            "relative_residual": self.relative_residual,
            "loo_relative_error": self.loo_relative_error,
            "consistent": self.consistent,
            "tolerance": QUADRATIC_CONSISTENCY_TOLERANCE,
            "positive_definite": self.positive_definite,
            "hessian_condition": self.condition,
            "hessian_eigenvalue_min": self.eigenvalue_min,
            "hessian_eigenvalue_max": self.eigenvalue_max,
            "newton_distance_over_radius": self.newton_distance_over_radius,
            "predicted_minimum": self.predicted_minimum,
            "gradient_norm_at_incumbent": self.gradient_norm_at_incumbent,
        }
        if self.newton_point is not None and len(self.newton_point) <= payload_vector_limit:
            payload["newton_point"] = [float(v) for v in self.newton_point]
        return payload


def _safe_norm(vector) -> float:
    """Overflow-safe Euclidean norm for REPORTING fields (math.hypot; no
    squared intermediates). Inf only when the true norm is unrepresentable.
    Never used to alter a fit or a step."""

    import math as _math
    values = np.asarray(vector, dtype=float).ravel().tolist()
    if not values:
        return 0.0
    return _math.hypot(*values)


def _scale_safe_rms(values: np.ndarray) -> float:
    """RMS whose squares can neither overflow nor underflow to a lie.

    Inside the comfortably representable band the classic expression is
    used UNCHANGED (bitwise identity for every existing normal-scale run).
    Outside it, the values are normalised by their max magnitude before
    squaring: measured on a real ledger, residual**2 overflowed to Inf at
    |f|~5.6e304 (false inconsistency) and underflowed to exact 0 at
    |f|~1e-200 (FALSE perfect-quadratic evidence).
    """

    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return 0.0
    magnitude = float(np.max(np.abs(values)))
    if magnitude == 0.0:
        return 0.0
    if not np.isfinite(magnitude):
        return float("inf")
    if 1e-140 < magnitude < 1e140:
        return float(np.sqrt(np.mean(values**2)))
    return magnitude * float(np.sqrt(np.mean((values / magnitude) ** 2)))


def quadratic_consistency(
    points: Sequence[np.ndarray],
    values: Sequence[float],
    center: np.ndarray,
    scale: float,
    *,
    radius: float | None = None,
) -> QuadraticConsistency:
    """Least-squares full quadratic over the WHOLE distinct sample, with a
    held-out (leave-one-out) error, a relative residual, and the Newton point
    when the Hessian is positive definite."""

    center = np.asarray(center, dtype=float)
    n = len(center)
    p = parameter_count("quadratic", n)
    sample = np.atleast_2d(np.asarray(points, dtype=float)) if len(points) else np.empty((0, n))
    f = np.asarray(values, dtype=float)
    m = int(sample.shape[0])
    surplus = m - p
    empty = dict(
        sample_count=m, parameter_count=p, surplus=surplus, relative_residual=None,
        loo_relative_error=None, consistent=False, positive_definite=None, condition=None,
        eigenvalue_min=None, eigenvalue_max=None, newton_point=None,
        newton_distance_over_radius=None, predicted_minimum=None,
        gradient_norm_at_incumbent=None,
    )
    if m < p + 1:
        return QuadraticConsistency(checked=False,
                                    reason=f"needs at least {p + 1} distinct points, have {m}",
                                    **empty)
    # The regression is centred at the incumbent (where its gradient and
    # Newton point are used, so rounding in the fit stays local). After a
    # long Newton jump, though, the incumbent sits far from a tight cluster
    # of earlier points and offsets measured from it make every row of the
    # design nearly identical: a rank-deficient fit of a sample that
    # determines the quadratic perfectly (observed: "not poised" right after
    # two jumps with ratio 1.000). A quadratic is the same object wherever
    # it is expanded, so that case is refitted at the sample centroid, on
    # the sample's own scale, and re-expanded at the incumbent below.
    # Cross-signed values near the representable limit make both the
    # spread and the shift overflow, which would leave a "checked"
    # verdict carrying NaN diagnostics. Ordinary samples take the exact
    # expressions below, bit for bit; only an overflow falls back to the
    # magnitude-normalised arithmetic, and a spread that is still not
    # representable there is reported as unavailable rather than tested.
    low, high = float(np.min(f)), float(np.max(f))
    with np.errstate(over="ignore", invalid="ignore"):
        # Cross-signed extremes make this subtraction overflow; the guard
        # below handles it, so the warning is expected, not a surprise.
        spread = high - low
        shifted = f - low
    if not (np.isfinite(spread) and np.all(np.isfinite(shifted))):
        magnitude = max(abs(low), abs(high), 1.0)
        with np.errstate(over="ignore", invalid="ignore"):
            spread = float(magnitude * (high / magnitude - low / magnitude))
            shifted = (f / magnitude - low / magnitude) * magnitude
        if not (np.isfinite(spread) and np.all(np.isfinite(shifted))):
            return QuadraticConsistency(
                checked=False,
                reason=("observed values are not representable on one "
                        "scale: their spread overflows"),
                **empty)
    fit_center = center
    scale = float(max(scale, np.finfo(float).tiny))
    offsets = (sample - fit_center) / scale
    design = _features(offsets, "quadratic")
    coefficients, _, rank, singular = np.linalg.lstsq(design, shifted, rcond=None)
    if rank < p:
        centroid = np.mean(sample, axis=0)
        spread_distances = np.linalg.norm(sample - centroid, axis=1)
        positive_distances = spread_distances[spread_distances > 0.0]
        centroid_scale = float(np.median(positive_distances)) if positive_distances.size else 0.0
        if np.isfinite(centroid_scale) and centroid_scale > 0.0:
            fit_center, scale = centroid, centroid_scale
            offsets = (sample - fit_center) / scale
            design = _features(offsets, "quadratic")
            coefficients, _, rank, singular = np.linalg.lstsq(design, shifted, rcond=None)
    if rank < p:
        return QuadraticConsistency(checked=False,
                                    reason=f"sample is not poised for a full quadratic (rank {rank}/{p})",
                                    **empty)
    if not np.all(np.isfinite(coefficients)):
        return QuadraticConsistency(checked=False,
                                    reason="quadratic coefficients are not representable",
                                    **empty)
    prediction = design @ coefficients
    residual = prediction - shifted
    rmse = _scale_safe_rms(residual)
    relative = rmse / spread if spread > 0 else 0.0
    # Closed-form leave-one-out through the hat matrix.
    loo_relative = None
    try:
        gram = design.T @ design
        hat = design @ np.linalg.solve(gram, design.T)
        leverage = np.clip(np.diag(hat), 0.0, 1.0 - 1e-12)
        magnitude = float(np.max(np.abs(residual))) if residual.size else 0.0
        if (spread > 0 and np.isfinite(spread) and magnitude != 0.0
                and np.isfinite(magnitude)
                and not (1e-140 < magnitude < 1e140)):
            # Extreme band: normalise by the spread BEFORE the leverage
            # division — residual/(1-h) itself overflows at |r|~1e304 with
            # a 2e5 leverage factor, before any RMS can help.
            loo_relative = _scale_safe_rms((residual / spread) / (1.0 - leverage))
        else:
            loo = residual / (1.0 - leverage)
            loo_relative = (_scale_safe_rms(loo) / spread) if spread > 0 else 0.0
    except np.linalg.LinAlgError:
        loo_relative = None
    consistent = bool(relative <= QUADRATIC_CONSISTENCY_TOLERANCE
                      and (loo_relative is None or loo_relative <= 100 * QUADRATIC_CONSISTENCY_TOLERANCE))
    # Unpack in scaled coordinates, convert to true coordinates, then
    # re-expand the quadratic at the incumbent.
    gradient_c = coefficients[1 : 1 + n] / scale
    hessian = np.zeros((n, n))
    cursor = 1 + n
    hessian[np.diag_indices(n)] = coefficients[cursor : cursor + n]
    cursor += n
    for i in range(n):
        for j in range(i + 1, n):
            hessian[i, j] = hessian[j, i] = coefficients[cursor]
            cursor += 1
    scale_squared = scale * scale
    hessian = 0.5 * hessian + 0.5 * hessian.T
    hessian = (hessian / scale_squared if np.isfinite(scale_squared) and scale_squared > 0.0
               else hessian / scale / scale)
    shift = center - fit_center
    gradient = gradient_c + hessian @ shift
    value_at_incumbent = float(np.min(f) + coefficients[0] + gradient_c @ shift + 0.5 * shift @ hessian @ shift)
    if not (np.isfinite(value_at_incumbent) and np.all(np.isfinite(gradient))
            and np.all(np.isfinite(hessian))):
        return QuadraticConsistency(checked=False,
                                    reason="quadratic in true coordinates is not representable",
                                    **empty)
    try:
        solved = newton_step(gradient, hessian)
    except np.linalg.LinAlgError:
        return QuadraticConsistency(checked=False,
                                    reason="quadratic eigendecomposition did not converge",
                                    **empty)
    e_min, e_max = solved["eigenvalue_min"], solved["eigenvalue_max"]
    positive = bool(solved["positive_definite"])
    condition = float(e_max / max(e_min, CURVATURE_RESOLUTION * e_max)) if positive else None
    newton = None
    distance = None
    predicted = None
    if positive:
        step = solved["step"]
        newton = center + step
        reference = float(radius if radius is not None and radius > 0 else scale)
        distance = float(np.linalg.norm(step) / reference)
        predicted = float(value_at_incumbent + gradient @ step + 0.5 * step @ hessian @ step)
    return QuadraticConsistency(
        gradient=gradient,
        hessian=hessian,
        value_at_incumbent=value_at_incumbent,
        regularised=bool(solved.get("regularised", False)),
        checked=True,
        reason="ok",
        sample_count=m,
        parameter_count=p,
        surplus=surplus,
        relative_residual=relative,
        loo_relative_error=loo_relative,
        consistent=consistent,
        positive_definite=positive,
        condition=condition,
        eigenvalue_min=e_min,
        eigenvalue_max=e_max,
        newton_point=newton,
        newton_distance_over_radius=distance,
        predicted_minimum=predicted,
        gradient_norm_at_incumbent=(lambda value: value if np.isfinite(value)
                                    else None)(_safe_norm(gradient)),
    )
