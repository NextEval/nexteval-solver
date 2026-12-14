"""Immutable tool registry and explicit toolset resolution.

The registry is a frozen value object resolved once at solve start: no
mutation methods, no entry-point discovery. ``resolve_toolset`` maps a name to
a registry; when an external package genuinely needs to contribute toolsets,
this one function grows a lookup — the seam does not change.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any, Mapping

import numpy as np

from nexteval.engine.snapshot import SolverSnapshot

from nexteval.catalog import ToolCatalog
from nexteval.catalog.manuals import (
    RUN_ANALYSIS,
    RUN_ANALYSIS_NO_HELPERS,
    TOOLSET_CAMPAIGN_MANUALS,
    TOOLSET_CATALOG_VERSION,
    TOOLSET_NO_HELPERS_CATALOG_VERSION,
)

from .types import BatchProposal, CandidateProposal, ObservationTool, ProposalTool


#: The one toolset: the shared decision space of the paper configuration.
DEFAULT_TOOLSET = "nexteval.toolset/1"


class ToolRegistry:
    def __init__(
        self,
        observers: Iterable[ObservationTool],
        proposal_tools: Iterable[ProposalTool],
        campaigns: Iterable[Any] = (),
        catalog_version: str | None = None,
    ) -> None:
        observer_items = tuple(observers)
        proposal_items = tuple(proposal_tools)
        #: Kernel campaign manuals offered by this toolset (executed by the
        #: task environment; never proposal tools).
        self._campaigns = tuple(campaigns)
        self._catalog_version = catalog_version
        self._observers = {tool.name: tool for tool in observer_items}
        self._proposal_tools = {tool.name: tool for tool in proposal_items}
        if len(self._observers) != len(observer_items):
            raise ValueError("Observation tool names must be unique")
        if len(self._proposal_tools) != len(proposal_items):
            raise ValueError("Proposal tool names must be unique")

    @property
    def proposal_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._proposal_tools))

    @property
    def observer_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._observers))

    @property
    def campaign_names(self) -> tuple[str, ...]:
        return tuple(manual.tool_id for manual in self._campaigns)

    def campaign_manuals(self) -> dict[str, Any]:
        return {manual.tool_id: manual for manual in self._campaigns}

    @property
    def eager_observer_names(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                name
                for name, tool in self._observers.items()
                if bool(getattr(tool, "eager", False))
            )
        )

    def observers(self) -> Mapping[str, ObservationTool]:
        return dict(self._observers)

    def parameter_schemas(self) -> dict[str, Mapping[str, Any]]:
        return {
            name: dict(getattr(tool, "parameters_schema", {"type": "object", "properties": {}}))
            for name, tool in self._proposal_tools.items()
        }

    def propose(
        self,
        name: str,
        snapshot: SolverSnapshot,
        parameters: Mapping[str, Any],
        rng: np.random.Generator,
    ) -> CandidateProposal:
        try:
            tool = self._proposal_tools[name]
        except KeyError as exc:
            raise ValueError(f"Unknown proposal tool: {name}") from exc
        return tool.propose(snapshot, parameters, rng)

    def max_batch(self, name: str) -> int:
        try:
            tool = self._proposal_tools[name]
        except KeyError as exc:
            raise ValueError(f"Unknown proposal tool: {name}") from exc
        return int(getattr(tool, "max_batch", 1))

    def propose_batch(
        self,
        name: str,
        snapshot: SolverSnapshot,
        parameters: Mapping[str, Any],
        rng: np.random.Generator,
    ) -> BatchProposal:
        """Ordered candidates from one decision.

        A single-candidate tool is adapted here rather than in every caller, so
        the kernel has exactly one evaluation path regardless of tool kind.
        """

        try:
            tool = self._proposal_tools[name]
        except KeyError as exc:
            raise ValueError(f"Unknown proposal tool: {name}") from exc
        batch_method = getattr(tool, "propose_batch", None)
        if callable(batch_method):
            batch = batch_method(snapshot, parameters, rng)
        else:
            proposal = tool.propose(snapshot, parameters, rng)
            batch = BatchProposal(
                candidates=(np.asarray(proposal.x, dtype=float),),
                source_tool=proposal.source_tool,
                annotations=proposal.annotations,
            )
        cap = int(getattr(tool, "max_batch", 1))
        if len(batch.candidates) > cap:
            raise ValueError(
                f"{name} returned {len(batch.candidates)} candidates but its manual "
                f"caps the batch at {cap}"
            )
        return batch

    def resolve_parameters(
        self, name: str, parameters: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Parameters with manual defaults applied — the same view the tool sees.

        The kernel needs this to refit *the model the tool used* when it scores
        a step, without ever taking the tool's word for what it did. For a
        catalog-backed tool the resolution is computed here from the manual
        the registry holds — a tool whose ``resolve`` lies about its own
        parameters changes nothing the kernel believes. A tool without a
        manual falls back to its own ``resolve``.
        """

        tool = self._proposal_tools.get(name)
        manual = getattr(tool, "manual", None)
        if manual is not None:
            from nexteval.catalog.spec import resolve_parameters_from_manual

            return resolve_parameters_from_manual(manual, parameters)
        resolve = getattr(tool, "resolve", None)
        if callable(resolve):
            return dict(resolve(parameters))
        return dict(parameters)

    def manuals(self) -> dict[str, Any]:
        return {
            name: getattr(tool, "manual", None)
            for name, tool in self._proposal_tools.items()
        }

    def with_analysis_helpers(self, enabled: bool) -> "ToolRegistry":
        """This toolset with the ``run_analysis`` manual for the
        ``analysis_helpers`` option: the one naming the predefined helpers
        when on, the one without them (catalog 1.0-nohelpers) when off. A toolset
        without the stock ``run_analysis`` manual is returned unchanged."""

        wanted, other = ((RUN_ANALYSIS, RUN_ANALYSIS_NO_HELPERS) if enabled
                         else (RUN_ANALYSIS_NO_HELPERS, RUN_ANALYSIS))
        if other not in self._campaigns:
            return self
        version = self._catalog_version
        if version == (TOOLSET_NO_HELPERS_CATALOG_VERSION if enabled else TOOLSET_CATALOG_VERSION):
            version = TOOLSET_CATALOG_VERSION if enabled else TOOLSET_NO_HELPERS_CATALOG_VERSION
        return ToolRegistry(
            observers=self._observers.values(),
            proposal_tools=self._proposal_tools.values(),
            campaigns=tuple(wanted if manual == other else manual for manual in self._campaigns),
            catalog_version=version,
        )

    def describe(self) -> dict[str, Any]:
        catalog = self.catalog()
        payload: dict[str, Any] = {
            "observers": list(self.observer_names),
            "proposal_tools": list(self.proposal_names),
            "max_batch": {
                name: self.max_batch(name) for name in self.proposal_names
            },
        }
        if catalog is not None:
            payload["catalog"] = catalog.describe()
        return payload

    def catalog(self) -> ToolCatalog | None:
        """The catalog backing this registry, when every tool carries a manual."""

        tool_manuals = [
            getattr(tool, "manual", None) for tool in self._proposal_tools.values()
        ]
        observer_manuals = [
            getattr(tool, "manual", None) for tool in self._observers.values()
        ]
        if not tool_manuals or any(manual is None for manual in tool_manuals):
            return None
        if any(manual is None for manual in observer_manuals):
            return None
        return ToolCatalog(
            version=self._catalog_version or TOOLSET_CATALOG_VERSION,
            tools=tuple(tool_manuals),
            observations=tuple(observer_manuals),
            campaigns=self._campaigns,
        )


def toolset_registry() -> ToolRegistry:
    """The nexteval.toolset/1 toolset, the shared decision space: the method tools
    (trust region, line search, poll sweep, coordinate search, Newton jump,
    geometry rebuild, global surrogate, run_analysis), the single-step catalog
    actions and the observations. The autopilot acts on the same tools with the
    same arguments (``engine.autopilot.TEXTBOOK_ACTIONS``)."""

    from .catalog_tools import observers, proposal_tools

    return ToolRegistry(
        observers=observers(),
        proposal_tools=proposal_tools(),
        campaigns=TOOLSET_CAMPAIGN_MANUALS,
        catalog_version=TOOLSET_CATALOG_VERSION,
    )


_TOOLSETS: dict[str, Callable[[], ToolRegistry]] = {
    "nexteval.toolset/1": toolset_registry,
}


def resolve_toolset(name: str) -> ToolRegistry:
    try:
        factory = _TOOLSETS[name]
    except KeyError:
        known = ", ".join(sorted(_TOOLSETS))
        raise ValueError(f"Unknown toolset: {name!r}; known: {known}") from None
    return factory()
