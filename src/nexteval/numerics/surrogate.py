"""Global polynomial surrogate over the whole sample.

A least-squares polynomial in coordinates centred and scaled by the sample,
of total degree 2 or 4, whichever predicts a held-out fifth of the sample
better. Its box-constrained minimisers are candidate points: a hypothesis
about where the objective is low, to be tested by evaluation. Pure functions
of explicit arguments; numpy only.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

#: Even degrees only: a polynomial whose leading form has odd degree is
#: unbounded below, so its "minimisers" are wherever the box ends.
SURROGATE_DEGREES: tuple[int, ...] = (2, 4)
#: Candidates are evaluated only when the held-out RMSE is at most this share
#: of the value spread; a fit that does not predict values it has not seen
#: has no minimiser worth an evaluation.
PREDICTIVE_RELATIVE_ERROR = 1e-2
#: A degree is tried only while its coefficient count stays below this share
#: of the training points; least squares with fewer equations than unknowns
#: would interpolate noise.
FEATURES_PER_TRAINING_POINT = 0.8
#: Coefficient ceiling: keeps a fit and its multistart minimisation cheap
#: next to one objective evaluation in any dimension the kernel accepts.
MAX_COEFFICIENTS = 400
HOLDOUT_FRACTION = 0.2
#: Box margin around the sample, in units of the per-coordinate spread.
BOX_MARGIN = 0.5
#: A fit whose held-out error is below this share of the value spread
#: reproduces the objective (a polynomial of the fitted degree), so its
#: minimiser is trusted far outside the sample: the box widens to this margin.
EXACT_FIT_RELATIVE_ERROR = 1e-9
EXACT_FIT_BOX_MARGIN = 10.0


def monomial_powers(dimension: int, degree: int) -> np.ndarray:
    """Exponent rows of every monomial of total degree 1..degree, low degree first."""

    rows = []
    for total in range(1, degree + 1):
        for combo in itertools.combinations_with_replacement(range(dimension), total):
            row = np.zeros(dimension, dtype=int)
            for index in combo:
                row[index] += 1
            rows.append(row)
    return np.array(rows, dtype=int).reshape(-1, dimension)


def _lowered_powers(powers: np.ndarray) -> np.ndarray:
    """``out[i]`` is ``powers`` with coordinate ``i`` differentiated once (floored at 0)."""

    dimension = powers.shape[1]
    out = np.repeat(powers[None, :, :], dimension, axis=0)
    index = np.arange(dimension)
    out[index, :, index] = np.maximum(out[index, :, index] - 1, 0)
    return out


def _features(z: np.ndarray, powers: np.ndarray) -> np.ndarray:
    z = np.atleast_2d(z)
    monomials = np.prod(z[:, None, :] ** powers[None, :, :], axis=-1)
    return np.hstack([np.ones((z.shape[0], 1)), monomials])


@dataclass(frozen=True)
class GlobalSurrogate:
    center: np.ndarray
    scale: np.ndarray
    powers: np.ndarray
    coefficients: np.ndarray
    degree: int
    holdout_rmse: float
    value_spread: float
    points_used: int

    def to_z(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, dtype=float) - self.center) / self.scale

    def to_x(self, z: np.ndarray) -> np.ndarray:
        return self.center + self.scale * np.asarray(z, dtype=float)

    def value_z(self, z: np.ndarray) -> float:
        return float(_features(z, self.powers)[0] @ self.coefficients)

    def gradient_z(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        lowered = _lowered_powers(self.powers)
        derivatives = self.powers.T * np.prod(z[None, None, :] ** lowered, axis=-1)
        return derivatives @ self.coefficients[1:]

    def value(self, x: np.ndarray) -> float:
        return self.value_z(self.to_z(x))

    @property
    def relative_error(self) -> float:
        return self.holdout_rmse / self.value_spread if self.value_spread > 0 else float("inf")

    @property
    def predictive(self) -> bool:
        return self.relative_error <= PREDICTIVE_RELATIVE_ERROR

    @property
    def exact(self) -> bool:
        return self.relative_error <= EXACT_FIT_RELATIVE_ERROR

    @property
    def box_margin(self) -> float:
        return EXACT_FIT_BOX_MARGIN if self.exact else BOX_MARGIN

    def describe(self) -> dict[str, float | int | bool]:
        return {"degree": int(self.degree), "coefficients": int(self.coefficients.size),
                "points_used": int(self.points_used), "holdout_rmse": float(self.holdout_rmse),
                "value_spread": float(self.value_spread),
                "relative_error": float(self.relative_error), "exact_fit": bool(self.exact),
                "box_margin": float(self.box_margin)}


def minimum_points(dimension: int) -> int:
    """Fewest distinct valid points a fit is attempted with."""

    return 2 * dimension + 2


def fit_global_surrogate(points: np.ndarray, values: np.ndarray,
                         rng: np.random.Generator) -> GlobalSurrogate | None:
    """The holdout-selected polynomial, or None when no degree is supported."""

    points = np.asarray(points, dtype=float)
    values = np.asarray(values, dtype=float)
    keep = np.isfinite(values) & np.all(np.isfinite(points), axis=1)
    points, values = points[keep], values[keep]
    count, dimension = points.shape if points.ndim == 2 else (0, 0)
    if dimension == 0 or count < minimum_points(dimension):
        return None
    center = points.mean(axis=0)
    scale = points.std(axis=0)
    scale = np.where(scale > 1e-12 * (1.0 + np.abs(center)), scale, 1.0)
    z = (points - center) / scale
    order = rng.permutation(count)
    held = max(2, int(HOLDOUT_FRACTION * count))
    test, train = order[:held], order[held:]
    best: tuple[float, int, np.ndarray] | None = None
    for degree in SURROGATE_DEGREES:
        powers = monomial_powers(dimension, degree)
        unknowns = powers.shape[0] + 1
        if unknowns > FEATURES_PER_TRAINING_POINT * train.size or unknowns > MAX_COEFFICIENTS:
            break
        coefficients = np.linalg.lstsq(_features(z[train], powers), values[train], rcond=1e-12)[0]
        error = float(np.sqrt(np.mean((_features(z[test], powers) @ coefficients - values[test]) ** 2)))
        if not np.isfinite(error):
            continue
        if best is None or error < best[0]:
            best = (error, degree, powers)
    if best is None:
        return None
    error, degree, powers = best
    coefficients = np.linalg.lstsq(_features(z, powers), values, rcond=1e-12)[0]
    if not np.all(np.isfinite(coefficients)):
        return None
    return GlobalSurrogate(center=center, scale=scale, powers=powers, coefficients=coefficients,
                           degree=int(degree), holdout_rmse=error, value_spread=float(np.std(values)),
                           points_used=int(count))


def _box_minimise(model: GlobalSurrogate, start: np.ndarray, lower: np.ndarray, upper: np.ndarray,
                  iterations: int) -> tuple[float, np.ndarray]:
    """Projected quasi-Newton descent on the surrogate inside a box (scaled coordinates)."""

    z = np.clip(np.asarray(start, dtype=float), lower, upper)
    value = model.value_z(z)
    gradient = model.gradient_z(z)
    inverse = np.eye(z.size)
    for _ in range(iterations):
        if not (np.isfinite(value) and np.all(np.isfinite(gradient))):
            break
        direction = -inverse @ gradient
        if gradient @ direction >= 0:
            inverse = np.eye(z.size)
            direction = -gradient
        step = 1.0
        while True:
            trial = np.clip(z + step * direction, lower, upper)
            trial_value = model.value_z(trial)
            if trial_value <= value + 1e-4 * gradient @ (trial - z) or step < 1e-12:
                break
            step *= 0.5
        if not trial_value < value:
            break
        moved = trial - z
        trial_gradient = model.gradient_z(trial)
        change = trial_gradient - gradient
        curvature = float(moved @ change)
        if curvature > 1e-12 * np.linalg.norm(moved) * np.linalg.norm(change):
            rho = 1.0 / curvature
            identity = np.eye(z.size)
            inverse = ((identity - rho * np.outer(moved, change)) @ inverse
                       @ (identity - rho * np.outer(change, moved)) + rho * np.outer(moved, moved))
        z, value, gradient = trial, trial_value, trial_gradient
        if np.linalg.norm(moved) <= 1e-12 * (1.0 + np.linalg.norm(z)):
            break
    return float(value), z


def surrogate_candidates(model: GlobalSurrogate, sample: np.ndarray, evaluated: np.ndarray,
                         x_best: np.ndarray, *, count: int, starts: int, rng: np.random.Generator,
                         step_limit: float, iterations: int = 200) -> list[tuple[np.ndarray, float]]:
    """Up to ``count`` distinct, not yet evaluated surrogate minimisers, lowest prediction first.

    ``sample`` (the valid points) spans the search box, widened by
    ``model.box_margin`` spreads and cut to ``step_limit`` around the
    incumbent; ``evaluated`` (every point measured, valid or not) is never
    proposed again. Starts: the incumbent, then uniform points in the box.
    Candidates farther than ``step_limit`` from the incumbent are dropped
    (the kernel step guard would reject them).
    """

    x_best = np.asarray(x_best, dtype=float)
    sample_z = model.to_z(np.asarray(sample, dtype=float))
    reach = step_limit / model.scale
    center = model.to_z(x_best)
    lower = np.maximum(sample_z.min(axis=0) - model.box_margin, center - reach)
    upper = np.minimum(sample_z.max(axis=0) + model.box_margin, center + reach)
    found = []
    for index in range(starts):
        start = model.to_z(x_best) if index == 0 else lower + rng.random(lower.size) * (upper - lower)
        value, z = _box_minimise(model, start, lower, upper, iterations)
        if np.isfinite(value):
            found.append((value, model.to_x(z)))
    found.sort(key=lambda item: item[0])
    chosen: list[tuple[np.ndarray, float]] = []
    evaluated = np.asarray(evaluated, dtype=float).reshape(-1, x_best.size)
    for value, x in found:
        size = 1.0 + float(np.linalg.norm(x))
        if float(np.linalg.norm(x - x_best)) > step_limit:
            continue
        if evaluated.size and float(np.min(np.linalg.norm(evaluated - x, axis=1))) <= 1e-10 * size:
            continue
        if any(float(np.linalg.norm(x - other)) <= 1e-8 * size for other, _ in chosen):
            continue
        chosen.append((x, float(value)))
        if len(chosen) == count:
            break
    return chosen
