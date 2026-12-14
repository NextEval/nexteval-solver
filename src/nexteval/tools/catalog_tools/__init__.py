"""The catalog-backed tools of nexteval.toolset/1.

Each tool is constructed from its :class:`~nexteval.catalog.spec.ToolManual`, so
its validator schema, its batch cap, and the text the policy reads all come from
one place.
"""
from .base import CatalogTool
from .design import DesignBatchTool, ExplicitPointsTool
from .direct import DirectionStepTool, PollSetTool
from .model import GeometryRepairTool, ModelStepTool
from .observe import (
    CatalogObserver,
    CovarianceStateObserver,
    DecisionLogObserver,
    DirectionalEvidenceObserver,
    DispersionObserver,
    GeometryObserver,
    HistoryDigestObserver,
    LocalModelObserver,
    NoiseEvidenceObserver,
    ProgressObserver,
    StructureObserver,
    TrustRegionObserver,
    observers,
)
from .stochastic import (
    DirectionalProbeTool,
    ESSampleTool,
    ScaleRestartTool,
    StochasticProbeTool,
)


def proposal_tools() -> list[CatalogTool]:
    """The single-step catalog actions of nexteval.toolset/1, in catalog order."""

    return [
        ModelStepTool(),
        GeometryRepairTool(),
        DirectionStepTool(),
        PollSetTool(),
        StochasticProbeTool(),
        ESSampleTool(),
        DirectionalProbeTool(),
        DesignBatchTool(),
        ScaleRestartTool(),
        ExplicitPointsTool(),
    ]


__all__ = [
    "CatalogObserver",
    "CatalogTool",
    "CovarianceStateObserver",
    "DecisionLogObserver",
    "DesignBatchTool",
    "DirectionStepTool",
    "DirectionalEvidenceObserver",
    "DirectionalProbeTool",
    "DispersionObserver",
    "ESSampleTool",
    "ExplicitPointsTool",
    "GeometryObserver",
    "GeometryRepairTool",
    "HistoryDigestObserver",
    "LocalModelObserver",
    "ModelStepTool",
    "NoiseEvidenceObserver",
    "PollSetTool",
    "ProgressObserver",
    "ScaleRestartTool",
    "StochasticProbeTool",
    "StructureObserver",
    "TrustRegionObserver",
    "observers",
    "proposal_tools",
]
