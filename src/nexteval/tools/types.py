"""Tool protocols: pure readers and inert candidate producers.

Observation tools are pure functions of an immutable snapshot. Proposal tools
receive the snapshot, kernel-validated parameters, and a scoped child RNG, and
return a :class:`CandidateProposal` carrying no objective value and no control
authority — ``annotations`` are logged by the kernel and never branched on.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, runtime_checkable

import numpy as np

from nexteval.engine.snapshot import SolverSnapshot


@dataclass(frozen=True)
class CandidateProposal:
    x: np.ndarray
    source_tool: str
    annotations: Mapping[str, Any] = field(default_factory=dict)


@runtime_checkable
class ObservationTool(Protocol):
    name: str
    eager: bool

    def observe(self, snapshot: SolverSnapshot) -> Mapping[str, Any]:
        ...


@runtime_checkable
class ProposalTool(Protocol):
    name: str
    parameters_schema: Mapping[str, Any]

    def propose(
        self,
        snapshot: SolverSnapshot,
        parameters: Mapping[str, Any],
        rng: np.random.Generator,
    ) -> CandidateProposal:
        ...


@dataclass(frozen=True)
class BatchProposal:
    """An ordered batch of unevaluated candidates from one decision.

    Order is the tool's only influence on sequencing: the kernel decides
    whether and when each candidate is actually evaluated, truncates the batch
    to the remaining budget, and rejects the batch as a unit if any candidate
    fails validation.
    """

    candidates: tuple[np.ndarray, ...]
    source_tool: str
    annotations: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.candidates:
            raise ValueError(f"{self.source_tool} produced an empty batch")


@runtime_checkable
class MultiProposalTool(Protocol):
    name: str
    parameters_schema: Mapping[str, Any]
    max_batch: int

    def propose_batch(
        self,
        snapshot: SolverSnapshot,
        parameters: Mapping[str, Any],
        rng: np.random.Generator,
    ) -> BatchProposal:
        ...
