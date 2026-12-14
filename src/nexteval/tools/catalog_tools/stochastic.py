"""Stochastic zeroth-order, evolution-strategy, and finite-difference tools."""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from nexteval.catalog.manuals import (
    DIRECTIONAL_PROBE,
    ES_SAMPLE,
    SCALE_RESTART,
    STOCHASTIC_PROBE,
)
from nexteval.engine.snapshot import SolverSnapshot
from nexteval.numerics.bases import model_aligned_basis
from nexteval.tools.types import BatchProposal

from .base import CatalogTool


def _unit_sphere(dimension: int, count: int, rng: np.random.Generator) -> np.ndarray:
    draws = np.asarray(rng.normal(size=(count, dimension)), dtype=float)
    norms = np.linalg.norm(draws, axis=1, keepdims=True)
    norms[norms < np.finfo(float).tiny] = 1.0
    return draws / norms


class StochasticProbeTool(CatalogTool):
    """Random exploration with an agent-chosen law, scale, shape, and subspace."""

    def __init__(self) -> None:
        super().__init__(STOCHASTIC_PROBE)

    def _shape(
        self, snapshot: SolverSnapshot, anisotropy: str
    ) -> tuple[np.ndarray, np.ndarray, str]:
        """Return (axes, scales, effective_anisotropy)."""

        dimension = snapshot.dimension
        identity = (np.eye(dimension), np.ones(dimension))
        if anisotropy == "covariance":
            estimate = snapshot.covariance()
            if not estimate.reliable:
                return (*identity, "isotropic (covariance unreliable)")
            return estimate.axes, estimate.scales, "covariance"
        if anisotropy == "model_scaled":
            fit = snapshot.model_fit("auto")
            if not fit.usable or fit.model is None or not np.any(fit.model.hessian):
                return (*identity, "isotropic (no curvature evidence)")
            eigenvalues = np.linalg.eigvalsh(fit.model.hessian)
            axes = model_aligned_basis(fit.model.hessian, dimension).T
            positive = np.clip(np.abs(np.sort(eigenvalues)), 1e-12, None)
            scales = 1.0 / np.sqrt(positive)
            scales = scales / float(np.mean(scales))
            return axes, scales, "model_scaled"
        return (*identity, "isotropic")

    def _subspace(
        self,
        snapshot: SolverSnapshot,
        subspace: str,
        dimension: int,
        axes: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, str]:
        """Return (axes, mask, note) for the requested subspace restriction.

        A mask only means something relative to a frame. Asking for the two
        lowest-curvature directions while the draw is shaped by the identity
        would silently restrict to coordinates 0 and 1, which is not what the
        parameter says, so each subspace supplies the frame it is defined in.
        """

        mask = np.ones(dimension)
        if dimension <= 2 or subspace == "full":
            return axes, mask, "full"

        mask = np.zeros(dimension)
        if subspace == "principal_2":
            estimate = snapshot.covariance()
            if not estimate.reliable:
                return axes, np.ones(dimension), "full (covariance unreliable)"
            # eigh orders eigenvalues ascending, so the last two axes are the
            # highest-variance ones.
            mask[-2:] = 1.0
            return estimate.axes, mask, "principal_2"

        fit = snapshot.model_fit("auto")
        if not fit.usable or fit.model is None or not np.any(fit.model.hessian):
            return axes, np.ones(dimension), "full (no curvature evidence)"
        frame = model_aligned_basis(fit.model.hessian, dimension).T
        mask[:2] = 1.0  # model_aligned_basis orders by increasing curvature
        return frame, mask, "model_low_curvature"

    def propose_batch(
        self,
        snapshot: SolverSnapshot,
        parameters: Mapping[str, Any],
        rng: np.random.Generator,
    ) -> BatchProposal:
        resolved = self.resolve(parameters)
        dimension = snapshot.dimension
        count = self.batch_size(resolved)
        scale = float(resolved["scale"]) * snapshot.radius
        distribution = resolved["distribution"]

        axes, scales, effective = self._shape(snapshot, resolved["anisotropy"])
        axes, mask, subspace_note = self._subspace(
            snapshot, resolved["subspace"], dimension, axes
        )

        if distribution == "gaussian":
            draws = np.asarray(rng.normal(size=(count, dimension)), dtype=float)
        elif distribution == "uniform_sphere":
            draws = _unit_sphere(dimension, count, rng)
        else:  # uniform_ball
            directions = _unit_sphere(dimension, count, rng)
            radii = np.asarray(rng.random(count), dtype=float) ** (1.0 / dimension)
            draws = directions * radii[:, None]

        shaped = (draws * (scales * mask)[None, :]) @ axes.T
        norms = np.linalg.norm(shaped, axis=1, keepdims=True)
        if distribution == "uniform_sphere":
            norms[norms < np.finfo(float).tiny] = 1.0
            shaped = shaped / norms
        candidates = tuple(snapshot.x_best + scale * row for row in shaped)
        return BatchProposal(
            candidates=candidates,
            source_tool=self.name,
            annotations={
                "distribution": distribution,
                "requested_anisotropy": resolved["anisotropy"],
                "effective_anisotropy": effective,
                "requested_subspace": resolved["subspace"],
                "effective_subspace": subspace_note,
                "count": len(candidates),
                "scale": scale,
            },
        )


class ESSampleTool(CatalogTool):
    """Weighted-recombination offspring: the rank-mu ingredient, stateless."""

    def __init__(self) -> None:
        super().__init__(ES_SAMPLE)

    def propose_batch(
        self,
        snapshot: SolverSnapshot,
        parameters: Mapping[str, Any],
        rng: np.random.Generator,
    ) -> BatchProposal:
        resolved = self.resolve(parameters)
        estimate = snapshot.covariance()
        count = self.batch_size(resolved)
        sigma = float(resolved["sigma"]) * snapshot.radius

        requested = resolved["covariance"]
        effective = requested
        axes = estimate.axes
        scales = estimate.scales
        if requested == "identity":
            axes, scales = np.eye(snapshot.dimension), np.ones(snapshot.dimension)
        elif requested == "diagonal":
            diagonal = np.clip(np.diag(estimate.shape), 1e-12, None)
            axes = np.eye(snapshot.dimension)
            scales = np.sqrt(diagonal)
        elif not estimate.reliable:
            diagonal = np.clip(np.diag(estimate.shape), 1e-12, None)
            axes = np.eye(snapshot.dimension)
            scales = np.sqrt(diagonal)
            effective = "diagonal (estimate unreliable)"

        if resolved["mean"] == "incumbent" or not np.all(np.isfinite(estimate.mean)):
            center = np.asarray(snapshot.x_best, dtype=float)
            mean_source = "incumbent"
        else:
            center = np.asarray(estimate.mean, dtype=float)
            mean_source = "weighted_recombination"

        draws = np.asarray(rng.normal(size=(count, snapshot.dimension)), dtype=float)
        offsets = (draws * scales[None, :]) @ axes.T
        candidates = tuple(center + sigma * row for row in offsets)
        return BatchProposal(
            candidates=candidates,
            source_tool=self.name,
            annotations={
                "count": len(candidates),
                "sigma": sigma,
                "mean": mean_source,
                "requested_covariance": requested,
                "effective_covariance": effective,
                "effective_sample_size": estimate.effective_sample_size,
                "shrinkage": estimate.shrinkage,
                "reliable": estimate.reliable,
            },
        )


class DirectionalProbeTool(CatalogTool):
    """An explicit finite-difference stencil with a documented evaluation cost."""

    def __init__(self) -> None:
        super().__init__(DIRECTIONAL_PROBE)

    def _direction(
        self, snapshot: SolverSnapshot, resolved: Mapping[str, Any]
    ) -> np.ndarray:
        reference = resolved["reference"]
        dimension = snapshot.dimension
        if reference == "custom":
            if "direction" not in resolved:
                raise ValueError("reference='custom' requires a 'direction' vector")
            return self.unit(resolved["direction"], dimension)
        if reference == "coordinate":
            direction = np.zeros(dimension)
            direction[int(resolved["index"]) % dimension] = 1.0
            return direction
        if reference == "principal_axis":
            return self.unit(
                snapshot.covariance().axes[:, -1], dimension, what="principal axis"
            )
        if reference == "model_descent":
            fit = snapshot.model_fit("auto")
            if not fit.usable or fit.model is None:
                raise ValueError(
                    "No usable local model for reference='model_descent'"
                )
            # Descent orientation, consistent with direction_step: a forward
            # stencil probes the downhill side; central measures both sides.
            return self.unit(-fit.model.gradient, dimension, what="model descent")
        # Never a silent fallthrough: an unrecognized reference is a
        # schema/execution drift bug and must surface, not misroute.
        raise ValueError(f"Unknown probe reference: {reference!r}")

    def propose_batch(
        self,
        snapshot: SolverSnapshot,
        parameters: Mapping[str, Any],
        rng: np.random.Generator,
    ) -> BatchProposal:
        resolved = self.resolve(parameters)
        direction = self._direction(snapshot, resolved)
        step = float(resolved["h"]) * snapshot.radius
        stencil = resolved["stencil"]
        forward = snapshot.x_best + step * direction
        if stencil == "central":
            candidates = (forward, snapshot.x_best - step * direction)
        else:
            candidates = (forward,)
        return BatchProposal(
            candidates=candidates,
            source_tool=self.name,
            annotations={
                "stencil": stencil,
                "reference": resolved["reference"],
                "step": step,
                "evaluation_cost": len(candidates),
                "accuracy_order": 2 if stencil == "central" else 1,
            },
        )


class ScaleRestartTool(CatalogTool):
    """Deliberate escape from a collapsed search scale.

    One evaluation at ``factor * <reference scale>`` in a scoped-random
    direction; the RADIUS POLICY (never this tool) then resets the kernel
    radius to the executed step distance, bounded like every other radius
    transition. A trusted engineering escape inspired by restart practice —
    IPOP restarts at an enlarged scale after stagnation (Auger & Hansen
    2005) and multistart re-seeds a fresh region (Audet & Hare 2017) — with
    no convergence guarantee borrowed from either.
    """

    def __init__(self) -> None:
        super().__init__(SCALE_RESTART)

    def _reference_scale(self, snapshot: SolverSnapshot, reference: str) -> float:
        if reference == "current_radius":
            return float(snapshot.radius)
        if reference == "history_spread":
            spread = 0.0
            x_best = np.asarray(snapshot.x_best, dtype=float)
            for view in snapshot.history.records():
                if not view.valid:
                    continue
                distance = float(
                    np.linalg.norm(np.asarray(view.x, dtype=float) - x_best)
                )
                spread = max(spread, distance)
            # Documented fallback: with no other sampled point the spread is
            # undefined, so the initial radius anchors the escape.
            return spread if spread > 0.0 else float(snapshot.initial_radius)
        if reference == "initial_radius":
            return float(snapshot.initial_radius)
        raise ValueError(f"Unknown restart reference: {reference!r}")

    def propose_batch(
        self,
        snapshot: SolverSnapshot,
        parameters: Mapping[str, Any],
        rng: np.random.Generator,
    ) -> BatchProposal:
        resolved = self.resolve(parameters)
        factor = float(resolved["factor"])
        reference = str(resolved["reference"])
        scale_reference = self._reference_scale(snapshot, reference)
        direction = rng.normal(size=snapshot.dimension)
        norm = float(np.linalg.norm(direction))
        if norm <= 1e-14:  # pragma: no cover - measure-zero draw
            direction = np.zeros(snapshot.dimension)
            direction[0] = 1.0
            norm = 1.0
        direction = direction / norm
        step = factor * scale_reference
        return BatchProposal(
            candidates=(snapshot.x_best + step * direction,),
            source_tool=self.name,
            annotations={
                "factor": factor,
                "reference": reference,
                "reference_scale": scale_reference,
                "requested_step": step,
                "old_radius": float(snapshot.radius),
            },
        )
