"""Local polynomial interpolation/regression models over the evaluated ledger.

Three model classes, all fitted in coordinates normalised by the current
sampling radius so that conditioning is judged at the scale the solver is
actually working at:

    linear               p = n + 1                 [1, d]
    diagonal_quadratic   p = 2n + 1                [1, d, d^2/2]
    quadratic            p = (n+1)(n+2)/2          [1, d, d_i^2/2, d_i d_j]

A full quadratic is 1326 coefficients at n = 50, so it is never a generic
choice under a 200-evaluation budget; ``select_model_class`` picks the richest
class the available sample actually supports.

Fitting is ridge-regularised least squares. The ridge term is what makes an
underdetermined sample usable at all: with p > m the normal equations are
singular, and the minimum-norm solution of the regularised system is the
natural small-budget analogue of a minimum-Frobenius-norm interpolation model.

Leave-one-out error is computed in closed form from the hat matrix, so model
credibility costs no objective evaluations.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

MODEL_CLASSES: tuple[str, ...] = ("linear", "diagonal_quadratic", "quadratic")


def readonly(values: np.ndarray) -> np.ndarray:
    """Hand out an array nobody can write through.

    Fits are memoised by the kernel and shared with the policy, the proposal
    tools, and the radius policy's ratio test. If a consumer could write to a
    fitted gradient in place, a tool would be able to change what the KERNEL
    later computes for that same decision -- which is exactly the influence the
    trust boundary exists to deny.
    """

    frozen = np.array(values, dtype=float, copy=True)
    frozen.flags.writeable = False
    return frozen

_CONDITION_LIMIT = 1e10


def model_classes() -> tuple[str, ...]:
    return MODEL_CLASSES


def parameter_count(model_class: str, dimension: int) -> int:
    if model_class == "linear":
        return dimension + 1
    if model_class == "diagonal_quadratic":
        return 2 * dimension + 1
    if model_class == "quadratic":
        return (dimension + 1) * (dimension + 2) // 2
    raise ValueError(f"Unknown model class: {model_class!r}")


def _features(offsets: np.ndarray, model_class: str) -> np.ndarray:
    """Design matrix rows for scaled offsets ``d`` (shape (m, n))."""

    offsets = np.atleast_2d(np.asarray(offsets, dtype=float))
    m, n = offsets.shape
    blocks = [np.ones((m, 1)), offsets]
    if model_class in ("diagonal_quadratic", "quadratic"):
        blocks.append(0.5 * offsets**2)
    if model_class == "quadratic" and n > 1:
        cross = np.column_stack(
            [offsets[:, i] * offsets[:, j] for i in range(n) for j in range(i + 1, n)]
        )
        blocks.append(cross)
    return np.column_stack(blocks)


@dataclass(frozen=True)
class PolynomialModel:
    """A local model in TRUE coordinates around ``center``."""

    center: np.ndarray
    constant: float
    gradient: np.ndarray
    hessian: np.ndarray
    model_class: str

    def value(self, x: np.ndarray) -> float:
        step = np.asarray(x, dtype=float) - self.center
        return float(
            self.constant + self.gradient @ step + 0.5 * step @ self.hessian @ step
        )

    def predicted_reduction(self, step: np.ndarray) -> float:
        """``m(center) - m(center + step)``; positive when the model expects gain."""

        step = np.asarray(step, dtype=float)
        return float(-(self.gradient @ step + 0.5 * step @ self.hessian @ step))

    def to_dict(self, *, payload_vector_limit: int = 12) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model_class": self.model_class,
            "gradient_norm": float(np.linalg.norm(self.gradient)),
        }
        if len(self.gradient) <= payload_vector_limit:
            payload["gradient"] = self.gradient.tolist()
        curvature = np.diag(self.hessian)
        if len(curvature) <= payload_vector_limit:
            payload["curvature_diagonal"] = curvature.tolist()
        if self.hessian.size and np.any(self.hessian):
            eigenvalues = np.linalg.eigvalsh(self.hessian)
            payload["hessian_eigenvalue_min"] = float(eigenvalues[0])
            payload["hessian_eigenvalue_max"] = float(eigenvalues[-1])
        return payload


@dataclass(frozen=True)
class FitReport:
    model_class: str
    sample_count: int
    parameter_count: int
    rank: int
    condition: float | None
    rmse: float
    loo_rmse: float | None
    determined: bool
    usable: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_class": self.model_class,
            "sample_count": self.sample_count,
            "parameter_count": self.parameter_count,
            "rank": self.rank,
            "condition": self.condition,
            "rmse": self.rmse,
            "loo_rmse": self.loo_rmse,
            "determined": self.determined,
            "usable": self.usable,
        }


def _unpack(coefficients: np.ndarray, dimension: int, model_class: str, scale: float):
    constant = float(coefficients[0])
    gradient = np.asarray(coefficients[1 : 1 + dimension], dtype=float) / scale
    hessian = np.zeros((dimension, dimension))
    cursor = 1 + dimension
    if model_class in ("diagonal_quadratic", "quadratic"):
        diagonal = coefficients[cursor : cursor + dimension]
        hessian[np.diag_indices(dimension)] = diagonal
        cursor += dimension
    if model_class == "quadratic" and dimension > 1:
        for i in range(dimension):
            for j in range(i + 1, dimension):
                hessian[i, j] = hessian[j, i] = coefficients[cursor]
                cursor += 1
    hessian = hessian / (scale * scale)
    return constant, gradient, hessian


def fit_model(
    points: Sequence[np.ndarray],
    values: Sequence[float],
    center: np.ndarray,
    scale: float,
    model_class: str,
    *,
    ridge: float = 1e-8,
) -> tuple[PolynomialModel | None, FitReport]:
    """Ridge least-squares fit in radius-normalised coordinates.

    Returns ``(model, report)``; ``model`` is None only when there is no usable
    sample at all. ``report.usable`` is the credibility flag callers should
    gate on — a fit can succeed numerically and still be untrustworthy.
    """

    center = np.asarray(center, dtype=float)
    dimension = len(center)
    scale = float(max(scale, np.finfo(float).eps))
    count = parameter_count(model_class, dimension)

    sample = np.atleast_2d(np.asarray(points, dtype=float))
    targets = np.asarray(values, dtype=float)
    if sample.size == 0 or sample.shape[0] < 2:
        return None, FitReport(model_class, int(sample.shape[0]), count, 0, None,
                               float("inf"), None, False, False)

    offsets = (sample - center) / scale
    design = _features(offsets, model_class)
    m, p = design.shape
    center_value = float(np.min(targets))
    shifted = targets - center_value

    gram = design.T @ design
    ridge_term = float(ridge) * max(1.0, float(np.trace(gram)) / max(p, 1))
    regularised = gram + ridge_term * np.eye(p)
    try:
        coefficients = np.linalg.solve(regularised, design.T @ shifted)
    except np.linalg.LinAlgError:
        coefficients, *_ = np.linalg.lstsq(design, shifted, rcond=None)

    prediction = design @ coefficients
    residual = prediction - shifted
    from nexteval.numerics.structure import _scale_safe_rms
    rmse = _scale_safe_rms(residual)

    singular = np.linalg.svd(design, compute_uv=False)
    tolerance = np.finfo(float).eps * max(design.shape) * (singular[0] if singular.size else 0.0)
    rank = int(np.sum(singular > tolerance))
    condition = (
        float(singular[0] / singular[rank - 1]) if rank and singular[rank - 1] > 0 else None
    )

    loo_rmse: float | None = None
    if m > p:
        try:
            hat = design @ np.linalg.solve(regularised, design.T)
            leverage = np.clip(np.diag(hat), 0.0, 1.0 - 1e-12)
            magnitude = float(np.max(np.abs(residual))) if residual.size else 0.0
            if (magnitude != 0.0 and np.isfinite(magnitude)
                    and not (1e-140 < magnitude < 1e140)):
                loo_rmse = magnitude * _scale_safe_rms(
                    (residual / magnitude) / (1.0 - leverage))
            else:
                loo_residual = residual / (1.0 - leverage)
                loo_rmse = _scale_safe_rms(loo_residual)
        except np.linalg.LinAlgError:
            loo_rmse = None

    determined = m >= p
    usable = bool(
        rank >= min(p, m)
        and condition is not None
        and condition < _CONDITION_LIMIT
        and np.all(np.isfinite(coefficients))
    )

    constant, gradient, hessian = _unpack(coefficients, dimension, model_class, scale)
    model = PolynomialModel(
        center=readonly(center),
        constant=constant + center_value,
        gradient=readonly(gradient),
        hessian=readonly(hessian),
        model_class=model_class,
    )
    report = FitReport(
        model_class=model_class,
        sample_count=m,
        parameter_count=p,
        rank=rank,
        condition=condition,
        rmse=rmse,
        loo_rmse=loo_rmse,
        determined=determined,
        usable=usable,
    )
    return model, report


def select_model_class(
    dimension: int,
    sample_count: int,
    reports: Mapping[str, FitReport] | None = None,
) -> str:
    """Richest class the sample geometry supports.

    Capacity first: a class is admissible only when the sample is at least as
    large as its parameter count. Among admissible classes take the richest one
    whose fit is numerically credible — this is standard model-based DFO
    practice, and it is the reason the exactly-determined case matters: at
    ``m == p`` the fit interpolates, no leave-one-out residual exists, and a
    rule that demanded one would silently refuse the very model the sample was
    built to support.

    Leave-one-out error only ever *demotes*: a richer class that is
    over-determined and predicts held-out points substantially worse than a
    simpler one loses to it.
    """

    admissible = [
        name
        for name in MODEL_CLASSES
        if sample_count >= parameter_count(name, dimension)
    ]
    if not admissible:
        return "linear"
    if reports is None:
        return admissible[-1]

    credible = [name for name in admissible if name in reports and reports[name].usable]
    if not credible:
        return admissible[0]
    richest = credible[-1]

    richest_loo = reports[richest].loo_rmse
    if richest_loo is None:
        return richest
    for name in credible[:-1]:
        rival = reports[name].loo_rmse
        if rival is not None and rival * 2.0 < richest_loo:
            return name
    return richest


def poised_subset(
    offsets: np.ndarray,
    model_class: str,
    count: int,
    *,
    forced: int = 0,
) -> list[int]:
    """Greedy maximum-volume subset of rows: a computable poisedness surrogate.

    Selecting the interpolation set by proximity alone is the classic trap —
    the nearest points are frequently the most nearly collinear ones, and the
    resulting model is confidently wrong. Lambda-poisedness measures exactly
    this, and the standard constructive route to it is a pivoting algorithm on
    the polynomial basis: repeatedly take the sample whose feature row has the
    largest component orthogonal to everything already chosen, which greedily
    maximises the volume (determinant) of the selected design.

    ``forced`` is an index always taken first — the incumbent, so that the
    model interpolates the point the step is measured from.
    """

    design = _features(np.atleast_2d(np.asarray(offsets, dtype=float)), model_class)
    rows = design.shape[0]
    count = int(min(max(count, 1), rows))
    residual = design.astype(float).copy()
    selected: list[int] = []
    scale = float(np.max(np.linalg.norm(residual, axis=1))) if rows else 0.0
    tolerance = max(scale, 1.0) * 1e-12

    for position in range(count):
        if position == 0 and 0 <= forced < rows:
            index = forced
        else:
            norms = np.linalg.norm(residual, axis=1)
            if selected:
                norms[selected] = -1.0
            index = int(np.argmax(norms))
            if norms[index] <= tolerance:
                break
        selected.append(index)
        pivot = residual[index]
        norm = float(np.linalg.norm(pivot))
        if norm <= tolerance:
            continue
        unit = pivot / norm
        residual = residual - np.outer(residual @ unit, unit)
    return selected
