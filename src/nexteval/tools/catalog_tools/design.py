"""Experimental-design capability and explicit hypothesis points."""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from nexteval.catalog.manuals import DESIGN_BATCH, EXPLICIT_POINTS
from nexteval.engine.snapshot import SolverSnapshot
from nexteval.numerics.design import design_points
from nexteval.tools.types import BatchProposal

from .base import CatalogTool


class DesignBatchTool(CatalogTool):
    """Space-filling points over a region the policy chooses."""

    def __init__(self) -> None:
        super().__init__(DESIGN_BATCH)

    def _region(
        self, snapshot: SolverSnapshot, region: str, scale: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (lower, upper) corners of the design box."""

        half = scale * snapshot.radius
        center = np.asarray(snapshot.x_best, dtype=float)
        if region == "history_box":
            points, _ = snapshot.numerics.sample()
            if len(points) >= 2:
                lower = points.min(axis=0)
                upper = points.max(axis=0)
                width = np.maximum(upper - lower, 2.0 * half)
                middle = 0.5 * (lower + upper)
                # Keep the box centred on the incumbent so the kernel step-norm
                # guard stays satisfiable regardless of where history wandered.
                middle = 0.5 * (middle + center)
                return middle - 0.5 * width, middle + 0.5 * width
        return center - half, center + half

    def propose_batch(
        self,
        snapshot: SolverSnapshot,
        parameters: Mapping[str, Any],
        rng: np.random.Generator,
    ) -> BatchProposal:
        resolved = self.resolve(parameters)
        count = self.batch_size(resolved)
        lower, upper = self._region(
            snapshot, resolved["region"], float(resolved["scale"])
        )
        unit = design_points(
            resolved["design"],
            count,
            snapshot.dimension,
            rng,
            offset=snapshot.decision_id * count,
        )
        candidates = tuple(lower + row * (upper - lower) for row in unit)
        return BatchProposal(
            candidates=candidates,
            source_tool=self.name,
            annotations={
                "design": resolved["design"],
                "region": resolved["region"],
                "count": len(candidates),
                "scale": float(resolved["scale"]),
                "box_width": float(np.max(upper - lower)),
            },
        )


class ExplicitPointsTool(CatalogTool):
    """One to three agent-named hypothesis points."""

    def __init__(self) -> None:
        super().__init__(EXPLICIT_POINTS)

    def propose_batch(
        self,
        snapshot: SolverSnapshot,
        parameters: Mapping[str, Any],
        rng: np.random.Generator,
    ) -> BatchProposal:
        points = []
        for key in ("point", "point_2", "point_3"):
            if parameters.get(key) is None:
                continue
            point = np.asarray(parameters[key], dtype=float).ravel()
            if point.shape != (snapshot.dimension,):
                raise ValueError(
                    f"explicit_points {key} requires {snapshot.dimension} coordinates, "
                    f"got {point.shape[0]}"
                )
            points.append(point)
        return BatchProposal(
            candidates=tuple(points),
            source_tool=self.name,
            annotations={"explicit": True, "points": len(points)},
        )
