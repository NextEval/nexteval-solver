"""Space-filling designs in pure numpy.

Three designs, all deterministic given the passed generator so a run replays
exactly:

``lhs``           stratified Latin hypercube: one sample per stratum per axis.
``maximin_lhs``   the best of a small number of Latin hypercube candidates by
                  the maximin criterion (maximise the minimum pairwise
                  distance).
``halton``        the deterministic Halton low-discrepancy sequence built from
                  radical inverses in the first prime bases, with a scoped
                  random offset so repeated calls do not re-sample the same
                  prefix.

Sobol' sequences are deliberately absent: a correct implementation needs
tabulated primitive-polynomial direction numbers, and pulling them in from an
optional dependency would make the action space depend on what happens to be
installed. Making design availability environment-dependent is a reproducibility
bug, so the catalog exposes only designs this package implements itself.

Under a 50-evaluation total budget a space-filling design is a *small* opening
investment, not a global search: covering even the corners of a box costs 2^n
points. The tools cap batches at three points and the manuals say so.
"""
from __future__ import annotations

import numpy as np

_PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67,
           71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139,
           149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223,
           227, 229)


def _radical_inverse(index: int, base: int) -> float:
    result = 0.0
    fraction = 1.0 / base
    while index > 0:
        result += (index % base) * fraction
        index //= base
        fraction /= base
    return result


def _halton(count: int, dimension: int, offset: int) -> np.ndarray:
    bases = _PRIMES[:dimension]
    return np.array(
        [
            [_radical_inverse(offset + i + 1, base) for base in bases]
            for i in range(count)
        ],
        dtype=float,
    )


def _lhs(count: int, dimension: int, rng: np.random.Generator) -> np.ndarray:
    cut = (np.arange(count, dtype=float)[:, None] + rng.random((count, dimension))) / count
    for axis in range(dimension):
        cut[:, axis] = cut[rng.permutation(count), axis]
    return cut


def _min_distance(points: np.ndarray) -> float:
    if len(points) < 2:
        return float("inf")
    differences = points[:, None, :] - points[None, :, :]
    distances = np.linalg.norm(differences, axis=-1)
    np.fill_diagonal(distances, np.inf)
    return float(distances.min())


def design_points(
    design: str,
    count: int,
    dimension: int,
    rng: np.random.Generator,
    *,
    candidates: int = 8,
    offset: int = 0,
) -> np.ndarray:
    """Return ``count`` points in the unit cube ``[0, 1]^dimension``."""

    count = max(1, int(count))
    if design == "lhs":
        unit = _lhs(count, dimension, rng)
    elif design == "maximin_lhs":
        best = None
        best_score = -np.inf
        for _ in range(max(1, int(candidates))):
            trial = _lhs(count, dimension, rng)
            score = _min_distance(trial)
            if score > best_score:
                best, best_score = trial, score
        unit = best if best is not None else _lhs(count, dimension, rng)
    elif design == "halton":
        unit = _halton(count, dimension, offset)
    else:
        raise ValueError(f"Unknown design: {design!r}")
    return np.clip(unit, 0.0, 1.0)
