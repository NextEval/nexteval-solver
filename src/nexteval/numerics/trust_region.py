"""Trust-region subproblem solvers for small dimension.

    minimise   g^T s + 1/2 s^T H s      subject to  ||s|| <= delta

``trust_region_step`` solves this essentially exactly through the eigen-
decomposition of ``H`` plus a safeguarded bisection on the Levenberg parameter,
which is affordable and numerically clean at the small dimensions this solver's
guidance targets (the O(n^3) eigendecomposition stays cheap well past n=50;
nothing here caps the dimension). The hard
case (``g`` orthogonal to the eigenspace of the smallest eigenvalue) is handled
by falling back to the boundary point along that eigenvector.

``cauchy_step`` is the cheap steepest-descent-to-the-boundary alternative: it is
what a policy should ask for when curvature evidence is not credible.
"""
from __future__ import annotations

import numpy as np
from math import frexp, hypot, ldexp

_TOLERANCE = 1e-11
# Iteration ceiling for the bracket-doubling and bisection loops on the
# Levenberg shift: a float-precision convergence bound, unrelated to (and
# far beyond) anything the evaluation budget or dimension could need.
_SHIFT_ITERATIONS = 200


def _norm(vector: np.ndarray) -> float:
    magnitude = float(np.max(np.abs(vector))) if vector.size else 0.0
    if 1e-140 < magnitude < 1e140:
        return float(np.linalg.norm(vector))
    return hypot(*vector)


def cauchy_step(gradient: np.ndarray, hessian: np.ndarray, delta: float) -> np.ndarray:
    """Minimiser of the model along ``-gradient`` inside the trust region."""

    gradient = np.asarray(gradient, dtype=float)
    hessian = np.asarray(hessian, dtype=float)
    if not np.isfinite(delta) or delta <= 0.0 or not (
        np.all(np.isfinite(gradient)) and np.all(np.isfinite(hessian))
    ):
        return np.zeros_like(gradient)
    magnitude = max(float(np.max(np.abs(gradient))), float(np.max(np.abs(hessian))))
    if magnitude == 0.0:
        return np.zeros_like(gradient)
    magnitude = ldexp(1.0, frexp(magnitude)[1] - 1)
    gradient = gradient / magnitude
    hessian = hessian / magnitude
    norm = _norm(gradient)
    if norm == 0.0:
        return np.zeros_like(gradient)
    direction = -gradient / norm
    curvature = float(direction @ hessian @ direction)
    if curvature <= 0.0:
        length = delta
    else:
        length = min(delta, norm / curvature)
    return length * direction


def trust_region_step(
    gradient: np.ndarray,
    hessian: np.ndarray,
    delta: float,
) -> np.ndarray:
    gradient = np.asarray(gradient, dtype=float)
    hessian = np.asarray(hessian, dtype=float)
    delta = float(delta)
    if not np.isfinite(delta) or delta <= 0.0 or not np.all(np.isfinite(gradient)) or not np.all(np.isfinite(hessian)):
        return np.zeros_like(gradient)
    # Multiplying the objective by a positive constant cannot change the
    # minimizer. Normalize before norms/eigendecomposition to avoid overflow
    # and absolute-tolerance decisions on very small objective scales.
    magnitude = max(float(np.max(np.abs(gradient))), float(np.max(np.abs(hessian))))
    if magnitude == 0.0:
        return np.zeros_like(gradient)
    # A power-of-two factor changes no mantissa bits in the ordinary band.
    magnitude = ldexp(1.0, frexp(magnitude)[1] - 1)
    gradient = gradient / magnitude
    hessian = hessian / magnitude
    if float(np.linalg.norm(gradient)) <= _TOLERANCE and not np.any(hessian):
        return np.zeros_like(gradient)

    try:
        eigenvalues, vectors = np.linalg.eigh(0.5 * hessian + 0.5 * hessian.T)
    except np.linalg.LinAlgError:
        return cauchy_step(gradient, hessian, delta)
    projected = vectors.T @ gradient

    def step_for(shift: float) -> np.ndarray:
        return -vectors @ (projected / (eigenvalues + shift))

    smallest = float(eigenvalues[0])
    if smallest > _TOLERANCE:
        interior = step_for(0.0)
        if float(np.linalg.norm(interior)) <= delta:
            return interior

    lower = max(0.0, -smallest)
    active = np.abs(projected) > _TOLERANCE * max(1.0, float(np.linalg.norm(gradient)))
    hard_case = not np.any(active & (np.abs(eigenvalues - smallest) <= _TOLERANCE))
    if hard_case and lower > 0.0:
        safe = np.abs(eigenvalues - smallest) > _TOLERANCE
        partial = np.zeros_like(gradient)
        if np.any(safe):
            contribution = np.zeros_like(projected)
            contribution[safe] = projected[safe] / (eigenvalues[safe] + lower)
            partial = -vectors @ contribution
        partial_norm = _norm(partial)
        if partial_norm <= delta:
            remaining = delta * np.sqrt(max(0.0, 1.0 - (partial_norm / delta)**2))
            return partial + remaining * vectors[:, 0]
        # Orthogonality alone is insufficient: an infeasible partial step
        # needs a larger shift, not a hard-case boundary completion.

    shift = lower + max(1e-12, 1e-12 * max(1.0, abs(smallest)))
    for _ in range(_SHIFT_ITERATIONS):
        if _norm(step_for(shift)) <= delta:
            break
        shift = 2.0 * shift + 1e-12
    high = shift
    low = lower
    for _ in range(_SHIFT_ITERATIONS):
        middle = 0.5 * (low + high)
        if middle <= lower:
            break
        if _norm(step_for(middle)) > delta:
            low = middle
        else:
            high = middle
    step = step_for(high)
    norm = _norm(step)
    if norm > delta and norm > 0.0:
        step = step * (delta / norm)
    return step
