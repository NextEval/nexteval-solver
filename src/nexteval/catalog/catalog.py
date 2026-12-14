"""The versioned tool catalog: selection, fingerprinting, rendering."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from .citations import CITATIONS, citation, render_bibliography
from nexteval.agent.contracts import unknown_id_message

from .spec import CATEGORIES, ObservationManual, ToolManual



@dataclass(frozen=True)
class ToolCatalog:
    version: str
    tools: tuple[ToolManual, ...]
    observations: tuple[ObservationManual, ...]
    #: Kernel method campaigns (output_kind "campaign"): executed by the task
    #: environment, never by a proposal tool.
    campaigns: tuple[ToolManual, ...] = ()

    def __post_init__(self) -> None:
        ids = [manual.tool_id for manual in self.tools] + [
            manual.tool_id for manual in self.campaigns
        ]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate tool ids in catalog")
        for manual in self.campaigns:
            if manual.output_kind != "campaign":
                raise ValueError(f"{manual.tool_id} is not a campaign manual")
        observed = [manual.tool_id for manual in self.observations]
        if len(set(observed)) != len(observed):
            raise ValueError("Duplicate observation ids in catalog")
        known = set(observed)
        for manual in self.tools:
            missing = set(manual.requires_observations) - known
            if missing:
                raise ValueError(
                    f"{manual.tool_id} requires unknown observation(s): {sorted(missing)}"
                )
            for key in manual.provenance:
                citation(key)  # raises on an unverified/unknown key
        for manual in self.observations:
            for key in manual.provenance:
                citation(key)
        for manual in self.campaigns:
            for key in manual.provenance:
                citation(key)

    # -- lookup -------------------------------------------------------------
    def tool_ids(self) -> tuple[str, ...]:
        """Every readable manual id: proposal tools, then campaigns."""

        return tuple(manual.tool_id for manual in self.tools) + self.campaign_ids()

    def proposal_ids(self) -> tuple[str, ...]:
        return tuple(manual.tool_id for manual in self.tools)

    def campaign_ids(self) -> tuple[str, ...]:
        return tuple(manual.tool_id for manual in self.campaigns)

    def observation_ids(self) -> tuple[str, ...]:
        return tuple(manual.tool_id for manual in self.observations)

    def tool(self, tool_id: str) -> ToolManual:
        for manual in self.tools + self.campaigns:
            if manual.tool_id == tool_id:
                return manual
        raise KeyError(unknown_id_message("tool id", tool_id, self.tool_ids()))

    def observation(self, tool_id: str) -> ObservationManual:
        for manual in self.observations:
            if manual.tool_id == tool_id:
                return manual
        raise KeyError(
            unknown_id_message("observation id", tool_id, self.observation_ids())
        )

    def by_category(self) -> dict[str, tuple[ToolManual, ...]]:
        grouped: dict[str, list[ToolManual]] = {name: [] for name in CATEGORIES}
        for manual in self.tools:
            grouped[manual.category].append(manual)
        return {name: tuple(items) for name, items in grouped.items() if items}

    def schemas(self) -> dict[str, dict[str, Any]]:
        return {manual.tool_id: manual.json_schema() for manual in self.tools}

    def campaign_schemas(self) -> dict[str, dict[str, Any]]:
        return {manual.tool_id: manual.json_schema() for manual in self.campaigns}

    def subset(self, tool_ids: Iterable[str]) -> "ToolCatalog":
        wanted = tuple(tool_ids)
        selected = tuple(self.tool(name) for name in wanted)
        needed = {name for manual in selected for name in manual.requires_observations}
        observations = tuple(
            manual for manual in self.observations if manual.tool_id in needed
        ) or self.observations
        return ToolCatalog(version=self.version, tools=selected, observations=observations)

    # -- freeze evidence ----------------------------------------------------
    def canonical_json(self) -> str:
        payload = {
            "catalog_version": self.version,
            "tools": [manual.to_dict() for manual in self.tools],
            "observations": [manual.to_dict() for manual in self.observations],
        }
        if self.campaigns:
            payload["campaigns"] = [manual.to_dict() for manual in self.campaigns]
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)

    def fingerprint(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    def describe(self) -> dict[str, Any]:
        return {
            "catalog_version": self.version,
            "fingerprint": self.fingerprint(),
            "tools": list(self.proposal_ids()),
            "campaigns": list(self.campaign_ids()),
            "observations": list(self.observation_ids()),
        }

    # -- rendering ----------------------------------------------------------
    def render_manuals(
        self,
        tool_ids: Iterable[str],
        *,
        detail: Mapping[str, str] | None = None,
        default_detail: str = "brief",
    ) -> str:
        detail = detail or {}
        blocks = []
        for name in tool_ids:
            manual = self.tool(name)
            blocks.append(manual.render(detail.get(name, default_detail)))
        return "\n\n".join(blocks)

    def render_markdown(self) -> str:
        lines = [
            "# Tool catalog",
            "",
            "<!-- GENERATED FILE — do not edit by hand.",
            "     Source: src/nexteval/catalog/manuals.py",
            "     Regenerate: python -m nexteval.catalog.render > docs/tool-catalog.md",
            "     tests/test_catalog.py fails if this file drifts from the source. -->",
            "",
            f"- catalog version: `{self.version}`",
            f"- fingerprint: `{self.fingerprint()}`",
            f"- proposal tools: {len(self.tools)}",
            f"- observation tools: {len(self.observations)}",
            "",
            "The same `ToolManual` objects rendered below generate the JSON-Schema the kernel",
            "validates actions against and the bounded manual text shown to the policy, so a",
            "schema and its documentation cannot disagree.",
            "",
            "## Observation tools",
            "",
        ]
        for manual in self.observations:
            lines.append(manual.render("full"))
            lines.append("")
        titles = {
            "local-model": "Local-model capabilities",
            "direct-search": "Direct-search capabilities",
            "stochastic-zo-es": "Stochastic zeroth-order / evolution-strategy capabilities",
            "experimental-design": "Experimental-design capabilities",
            "noisy-simulation": "Noisy-simulation capabilities",
            "gp-bo": "Gaussian-process / Bayesian-optimization capabilities",
            "escape-hatch": "Escape hatches",
            "campaign": "Kernel method campaigns",
        }
        grouped = self.by_category()
        if self.campaigns:
            grouped["campaign"] = tuple(self.campaigns)
        for category, manuals in grouped.items():
            lines.append(f"## {titles.get(category, category)}")
            lines.append("")
            for manual in manuals:
                lines.append(manual.render("full"))
                references = ", ".join(f"`{key}`" for key in manual.provenance)
                if references:
                    lines.append(f"- provenance: {references}")
                for equation in manual.equations:
                    lines.append(f"- equation: {equation}")
                lines.append("")
        used = sorted(
            {key for manual in self.tools for key in manual.provenance}
            | {key for manual in self.observations for key in manual.provenance}
            | {key for manual in self.campaigns for key in manual.provenance}
        )
        lines.append("## References")
        lines.append("")
        lines.append(render_bibliography(tuple(used)))
        lines.append("")
        return "\n".join(lines)


def unused_citations(catalog: ToolCatalog) -> tuple[str, ...]:
    used = {key for manual in catalog.tools for key in manual.provenance}
    used |= {key for manual in catalog.observations for key in manual.provenance}
    return tuple(sorted(set(CITATIONS) - used))
