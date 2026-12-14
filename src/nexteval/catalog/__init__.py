"""Versioned tool catalog: one specification, many derived artifacts.

``toolset_catalog()`` is the catalog of the nexteval.toolset/1 toolset: the single-step
catalog actions, the observations and the method tools, with the
``run_analysis`` manual that names the predefined helpers (1.0) or not
(1.0-nohelpers).
"""
from __future__ import annotations

from .catalog import ToolCatalog, unused_citations
from .citations import CITATIONS, Citation, citation, render_bibliography
from .manuals import (
    OBSERVATION_MANUALS,
    SITUATION,
    STRUCTURE,
    TOOLSET_CAMPAIGN_MANUALS,
    TOOLSET_CATALOG_VERSION,
    TOOLSET_NO_HELPERS_CAMPAIGN_MANUALS,
    TOOLSET_NO_HELPERS_CATALOG_VERSION,
    TOOLSET_OBSERVATION_MANUALS,
)
from .manuals import (
    DESIGN_BATCH,
    DIRECTION_STEP,
    DIRECTIONAL_PROBE,
    ES_SAMPLE,
    EXPLICIT_POINTS,
    GEOMETRY_REPAIR,
    MODEL_STEP,
    POLL_SET,
    SCALE_RESTART,
    STOCHASTIC_PROBE,
)
from .spec import (
    ConditionalRequirement,
    Example,
    ObservationManual,
    ParamSpec,
    Regime,
    ToolManual,
)

#: The single-step catalog actions of nexteval.toolset/1, in catalog order.
TOOL_MANUALS: tuple[ToolManual, ...] = (
    MODEL_STEP,
    GEOMETRY_REPAIR,
    DIRECTION_STEP,
    POLL_SET,
    STOCHASTIC_PROBE,
    ES_SAMPLE,
    DIRECTIONAL_PROBE,
    DESIGN_BATCH,
    SCALE_RESTART,
    EXPLICIT_POINTS,
)


def toolset_catalog(analysis_helpers: bool = True) -> ToolCatalog:
    """The catalog of nexteval.toolset/1; ``analysis_helpers=False`` gives 1.0-nohelpers."""

    return ToolCatalog(
        version=TOOLSET_CATALOG_VERSION if analysis_helpers else TOOLSET_NO_HELPERS_CATALOG_VERSION,
        tools=TOOL_MANUALS,
        observations=TOOLSET_OBSERVATION_MANUALS,
        campaigns=TOOLSET_CAMPAIGN_MANUALS if analysis_helpers else TOOLSET_NO_HELPERS_CAMPAIGN_MANUALS,
    )


__all__ = [
    "CITATIONS",
    "Citation",
    "ConditionalRequirement",
    "Example",
    "ObservationManual",
    "OBSERVATION_MANUALS",
    "ParamSpec",
    "Regime",
    "SITUATION",
    "STRUCTURE",
    "TOOL_MANUALS",
    "ToolCatalog",
    "ToolManual",
    "TOOLSET_CAMPAIGN_MANUALS",
    "TOOLSET_CATALOG_VERSION",
    "TOOLSET_NO_HELPERS_CAMPAIGN_MANUALS",
    "TOOLSET_NO_HELPERS_CATALOG_VERSION",
    "TOOLSET_OBSERVATION_MANUALS",
    "citation",
    "render_bibliography",
    "unused_citations",
    "toolset_catalog",
]
