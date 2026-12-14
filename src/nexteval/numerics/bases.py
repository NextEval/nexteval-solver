"""Poll directions and search bases for direct-search style tools.

Positive spanning sets are what make a direct-search poll meaningful: if the
poll directions positively span R^n and the incumbent is not stationary, at
least one of them is a descent direction. The two standard extremes are the
maximal positive basis ``[I, -I]`` with 2n directions and a minimal positive
basis with n+1 directions.

``orthogonal_random_basis`` uses the Householder construction: for a unit
vector q, ``I - 2 q q^T`` is orthogonal, so a single random unit vector yields a
full orthonormal basis. This is the construction behind orthogonal MADS poll
directions and keeps the whole basis a deterministic function of one scoped
random draw.
"""
from __future__ import annotations

import numpy as np


def coordinate_basis(dimension: int) -> np.ndarray:
    """The n coordinate directions, as rows."""

    return np.eye(dimension)


def maximal_positive_basis(dimension: int) -> np.ndarray:
    """``[I, -I]``: 2n directions, the standard coordinate-search poll set."""

    identity = np.eye(dimension)
    return np.vstack([identity, -identity])


def minimal_positive_basis(dimension: int) -> np.ndarray:
    """n+1 directions that positively span R^n.

    The regular-simplex construction: n orthonormal directions plus the
    normalised negative of their sum.
    """

    identity = np.eye(dimension)
    closing = -identity.sum(axis=0)
    norm = float(np.linalg.norm(closing))
    if norm > 0.0:
        closing = closing / norm
    return np.vstack([identity, closing[None, :]])


def orthogonal_random_basis(dimension: int, rng: np.random.Generator) -> np.ndarray:
    """Householder orthonormal basis from one scoped random unit vector."""

    draw = np.asarray(rng.normal(size=dimension), dtype=float)
    norm = float(np.linalg.norm(draw))
    if norm <= np.finfo(float).eps:
        return np.eye(dimension)
    unit = draw / norm
    reflection = np.eye(dimension) - 2.0 * np.outer(unit, unit)
    return reflection


def model_aligned_basis(hessian: np.ndarray, dimension: int) -> np.ndarray:
    """Eigenvector frame of the model Hessian, ordered by increasing curvature.

    Polling along the low-curvature axes first is the geometric analogue of
    following a valley: those are the directions in which the model expects the
    least penalty for a long step.
    """

    hessian = np.asarray(hessian, dtype=float)
    if hessian.shape != (dimension, dimension) or not np.all(np.isfinite(hessian)):
        return np.eye(dimension)
    if not np.any(hessian):
        return np.eye(dimension)
    eigenvalues, vectors = np.linalg.eigh(hessian)
    order = np.argsort(eigenvalues)
    return np.ascontiguousarray(vectors[:, order].T)
