"""Covariance / subspace estimate derived from the evaluated ledger.

This is the ES-style adaptive state of the catalog tools, and it is deliberately *stateless*:
it is recomputed from the immutable ledger every decision rather than carried in
a mutable optimizer object. A weighted recombination over the best ``mu``
distinct points, with logarithmic weights, is the rank-mu ingredient of CMA-ES
without the evolution path.

Under the budgets this solver targets (order 50 evaluations) the raw sample
covariance is badly under-determined — with m points the sample covariance has
rank at most m-1, and m is frequently below n. The estimate is therefore shrunk
toward a scaled identity by a factor driven by the effective sample size, and
reported with an explicit ``reliable`` flag so a policy is never invited to
trust a shape it does not have the data to support.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .model import readonly


@dataclass(frozen=True)
class CovarianceEstimate:
    mean: np.ndarray
    shape: np.ndarray  # normalised so that trace(shape)/n == 1
    axes: np.ndarray  # columns are principal axes
    scales: np.ndarray  # per-axis standard deviations of ``shape``
    sample_count: int
    effective_sample_size: float
    shrinkage: float
    condition: float | None
    reliable: bool

    def sample(self, rng: np.random.Generator, sigma: float, count: int) -> np.ndarray:
        """Draw ``count`` points: ``mean + sigma * B diag(scales) z``."""

        dimension = len(self.mean)
        draws = np.asarray(rng.normal(size=(count, dimension)), dtype=float)
        return self.mean[None, :] + sigma * (draws * self.scales[None, :]) @ self.axes.T

    def to_dict(self, *, payload_vector_limit: int = 12) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "sample_count": self.sample_count,
            "effective_sample_size": self.effective_sample_size,
            "shrinkage": self.shrinkage,
            "condition": self.condition,
            "reliable": self.reliable,
            "axis_scales": self.scales.tolist() if len(self.scales) <= payload_vector_limit else None,
        }
        if len(self.mean) <= payload_vector_limit:
            payload["mean"] = self.mean.tolist()
            payload["principal_axis"] = self.axes[:, -1].tolist()
        return payload


def _log_weights(count: int) -> np.ndarray:
    ranks = np.arange(1, count + 1, dtype=float)
    weights = np.log(count + 0.5) - np.log(ranks)
    weights = np.clip(weights, 0.0, None)
    total = float(weights.sum())
    if total <= 0.0:
        return np.full(count, 1.0 / count)
    return weights / total


def estimate_covariance(
    points: Sequence[np.ndarray],
    values: Sequence[float],
    dimension: int,
    *,
    mu: int | None = None,
    center: np.ndarray | None = None,
) -> CovarianceEstimate:
    sample = np.atleast_2d(np.asarray(points, dtype=float)) if len(points) else np.empty((0, dimension))
    scores = np.asarray(values, dtype=float)
    identity_axes = np.eye(dimension)
    if sample.shape[0] < 2:
        mean = (
            np.asarray(center, dtype=float).copy()
            if center is not None
            else (sample[0].copy() if sample.shape[0] else np.zeros(dimension))
        )
        return CovarianceEstimate(
            mean=readonly(mean),
            shape=readonly(np.eye(dimension)),
            axes=readonly(identity_axes),
            scales=readonly(np.ones(dimension)),
            sample_count=int(sample.shape[0]),
            effective_sample_size=float(sample.shape[0]),
            shrinkage=1.0,
            condition=1.0,
            reliable=False,
        )

    order = np.argsort(scores)
    selected = order if mu is None else order[: max(2, int(mu))]
    if mu is None:
        selected = order[: max(2, sample.shape[0] // 2)]
    chosen = sample[selected]
    weights = _log_weights(len(selected))
    mean = weights @ chosen
    reference = np.asarray(center, dtype=float) if center is not None else mean

    deviations = chosen - reference[None, :]
    covariance = (deviations * weights[:, None]).T @ deviations
    effective = float(1.0 / np.sum(weights**2))

    trace = float(np.trace(covariance))
    if not np.isfinite(trace) or trace <= 0.0:
        normalised = np.eye(dimension)
    else:
        normalised = covariance * (dimension / trace)

    # Shrink toward the identity: full shrinkage when the effective sample size
    # is at or below the dimension, vanishing once it comfortably exceeds it.
    ratio = effective / max(float(dimension), 1.0)
    shrinkage = float(np.clip(1.0 / (1.0 + ratio), 0.0, 1.0))
    shape = (1.0 - shrinkage) * normalised + shrinkage * np.eye(dimension)
    shape = 0.5 * (shape + shape.T)

    eigenvalues, axes = np.linalg.eigh(shape)
    eigenvalues = np.clip(eigenvalues, 1e-12, None)
    condition = float(eigenvalues[-1] / eigenvalues[0])
    scales = np.sqrt(eigenvalues)

    return CovarianceEstimate(
        mean=readonly(mean),
        shape=readonly(shape),
        axes=readonly(axes),
        scales=readonly(scales),
        sample_count=int(sample.shape[0]),
        effective_sample_size=effective,
        shrinkage=shrinkage,
        condition=condition,
        reliable=bool(effective > dimension and sample.shape[0] >= dimension + 2),
    )
