"""Directional-derivative and zeroth-order gradient estimators.

These are *interpretation* helpers: they read pairs that already exist in the
ledger and turn them into evidence. They never propose or request evaluations —
that is the job of a proposal tool, whose manual states the exact evaluation
cost of the stencil it wants.

Step-size choice is the whole game for finite differences. For a forward
difference the truncation error grows like h and the cancellation error like
eps/h, so the balanced choice is h ~ sqrt(eps); for a central difference the
truncation error is O(h^2) and the balance moves to h ~ eps^(1/3). ``eps`` here
is the *noise level of the function*, which for a deterministic objective is
machine precision times the function scale.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np


def forward_difference(value_center: float, value_plus: float, step: float) -> float:
    """(f(x + h u) - f(x)) / h — one extra evaluation, first-order accurate."""

    if step == 0.0:
        return float("nan")
    return float((value_plus - value_center) / step)


def central_difference(value_plus: float, value_minus: float, step: float) -> float:
    """(f(x + h u) - f(x - h u)) / 2h — two evaluations, second-order accurate."""

    if step == 0.0:
        return float("nan")
    return float((value_plus - value_minus) / (2.0 * step))


def three_point_difference(
    value_center: float, value_plus: float, value_minus: float,
    step_plus: float, step_minus: float,
) -> tuple[float, float]:
    """Derivatives at zero of the quadratic through ``-h_minus, 0, h_plus``.

    Both distances must be positive, and the samples must lie on the same
    line. The caller checks geometry. This reduces to central differences
    for equal distances, but does not assume equal spacing. Non-finite or
    unrepresentable estimates return NaN rather than fabricated evidence.
    """
    inputs = np.asarray([value_center, value_plus, value_minus,
                         step_plus, step_minus], dtype=float)
    if not np.all(np.isfinite(inputs)) or min(step_plus, step_minus) <= 0:
        return float("nan"), float("nan")
    center, plus, minus, hp, hm = inputs
    scale = max(hp, hm)
    total = hp / scale + hm / scale
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        forward = (plus - center) / hp
        backward = (center - minus) / hm
        first = (hm / scale / total) * forward + (hp / scale / total) * backward
        second = ((forward - backward) / scale) * (2.0 / total)
    return (float(first) if np.isfinite(first) else float("nan"),
            float(second) if np.isfinite(second) else float("nan"))


def balanced_step(noise_level: float, *, stencil: str = "forward") -> float:
    """Noise-balanced finite-difference step for a unit-scaled function."""

    noise = max(float(noise_level), np.finfo(float).tiny)
    if stencil == "central":
        return float(np.cbrt(noise))
    return float(np.sqrt(noise))


def smoothing_gradient(
    value_center: float,
    directions: Sequence[np.ndarray],
    values: Sequence[float],
    sigma: float,
) -> np.ndarray:
    """Gaussian-smoothing (random directional) gradient estimator.

    ``(1/N) sum_i ((f(x + sigma u_i) - f(x)) / sigma) u_i`` for unit directions
    ``u_i``. It is an unbiased estimator of the gradient of the smoothed
    function rather than of ``f`` itself; its variance grows with the dimension,
    which is why it is a poor substitute for an interpolation model at the
    sample sizes this solver works with, and is offered as evidence rather than
    as a step generator.
    """

    stack = np.atleast_2d(np.asarray(directions, dtype=float))
    scores = np.asarray(values, dtype=float)
    sigma = float(sigma)
    if stack.size == 0 or sigma == 0.0 or len(scores) != stack.shape[0]:
        return np.zeros(stack.shape[1] if stack.ndim == 2 and stack.size else 0)
    coefficients = (scores - float(value_center)) / sigma
    return np.asarray(coefficients @ stack / stack.shape[0], dtype=float)


def directional_curvature(
    value_center: float, value_plus: float, value_minus: float, step: float
) -> float:
    """Second central difference: (f(x+hu) - 2 f(x) + f(x-hu)) / h^2."""

    if step == 0.0:
        return float("nan")
    return float((value_plus - 2.0 * value_center + value_minus) / (step * step))
