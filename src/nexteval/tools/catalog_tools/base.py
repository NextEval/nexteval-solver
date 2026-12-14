"""Base class binding a tool implementation to its catalog manual.

Every catalog tool derives its validator schema, its batch cap, and its
policy-facing text from the manual it is constructed with. The class cannot
declare a parameter the manual does not document, because it has no schema of
its own to declare it in.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from nexteval.catalog import ToolManual
from nexteval.engine.snapshot import SolverSnapshot
from nexteval.tools.types import BatchProposal, CandidateProposal


class CatalogTool:
    """A proposal tool whose entire contract comes from a :class:`ToolManual`."""

    def __init__(self, manual: ToolManual) -> None:
        self.manual = manual
        self.name = manual.tool_id

    @property
    def parameters_schema(self) -> Mapping[str, Any]:
        return self.manual.json_schema()

    @property
    def max_batch(self) -> int:
        return self.manual.max_batch

    # -- parameter handling -------------------------------------------------
    def resolve(self, parameters: Mapping[str, Any]) -> dict[str, Any]:
        """Apply documented defaults and clip numerics into documented bounds.

        The kernel has already rejected out-of-schema parameters; clipping here
        is a second belt against a bound that a future schema change relaxes.
        Applies the catalog's single resolution rule — the kernel applies
        the same function to the manual directly and never asks the tool.
        """

        from nexteval.catalog.spec import resolve_parameters_from_manual

        return resolve_parameters_from_manual(self.manual, parameters)

    def batch_size(self, resolved: Mapping[str, Any], key: str = "count") -> int:
        requested = int(resolved.get(key, 1))
        return max(1, min(requested, self.max_batch))

    # -- the two entry points ----------------------------------------------
    def propose_batch(
        self,
        snapshot: SolverSnapshot,
        parameters: Mapping[str, Any],
        rng: np.random.Generator,
    ) -> BatchProposal:
        raise NotImplementedError

    def propose(
        self,
        snapshot: SolverSnapshot,
        parameters: Mapping[str, Any],
        rng: np.random.Generator,
    ) -> CandidateProposal:
        """Single-candidate view, so a batch tool also satisfies ProposalTool."""

        batch = self.propose_batch(snapshot, parameters, rng)
        return CandidateProposal(
            x=batch.candidates[0],
            source_tool=batch.source_tool,
            annotations=batch.annotations,
        )

    # -- shared helpers -----------------------------------------------------
    @staticmethod
    def unit(direction: np.ndarray, dimension: int, *, what: str = "direction") -> np.ndarray:
        vector = np.asarray(direction, dtype=float).ravel()
        if vector.shape != (dimension,):
            raise ValueError(
                f"{what} must have {dimension} components, got {vector.shape[0]}"
            )
        if not np.all(np.isfinite(vector)):
            raise ValueError(f"{what} contains non-finite components")
        norm = float(np.linalg.norm(vector))
        if norm <= 1e-14:
            raise ValueError(f"{what} has zero length")
        return vector / norm

    @staticmethod
    def sign_of(value: str) -> float:
        return -1.0 if value == "negative" else 1.0
