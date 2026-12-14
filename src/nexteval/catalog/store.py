"""Bounded, traced access to tool manuals for a policy.

Manuals are part of the runtime agent design, not developer documentation, so
reading one is a capability with a budget — exactly like knowledge cards. Every
read is recorded, which is what makes "trace which manuals influenced this
action" answerable after the fact rather than a guess.
"""
from __future__ import annotations

from typing import Any, Mapping

from .catalog import ToolCatalog


class ManualReadExhausted(RuntimeError):
    pass


class BoundedManualStore:
    """Manual capability with a hard read cap and a text budget."""

    def __init__(
        self,
        catalog: ToolCatalog,
        *,
        max_reads: int | None = None,
        max_chars: int | None = None,
        style: str | None = None,
    ) -> None:
        self._catalog = catalog
        #: Presentation only; see ToolManual.CARD_STYLES.
        self._style = style
        #: How much card text this store actually DELIVERED: cards are a
        #: treatment only if they reach the model, so exposure is a recorded
        #: number, not an assumption.
        self._delivered_chars = 0
        # The default budget must cover ONE full pass over the catalog's
        # tool manuals: a fixed number silently drops whichever manual
        # sorts last the day a tool is added, which is exactly the kind of
        # invisible cap this store exists to avoid.
        tool_count = len(tuple(catalog.tools))
        self._max_reads = (
            max_reads if max_reads is not None else max(8, tool_count)
        )
        self._max_chars = (
            max_chars
            if max_chars is not None
            else max(6000, 800 * max(8, tool_count))
        )
        self._reads: list[str] = []

    @property
    def reads(self) -> tuple[str, ...]:
        return tuple(self._reads)

    @property
    def remaining_reads(self) -> int:
        return max(0, self._max_reads - len(self._reads))

    def ids(self) -> tuple[str, ...]:
        return self._catalog.tool_ids()

    def summaries(self) -> dict[str, str]:
        """One line per tool. Free: this is the index, not the content."""

        return {
            manual.tool_id: manual.summary for manual in self._catalog.tools
        }

    def _truncate(self, text: str) -> str:
        if len(text) <= self._max_chars:
            return text
        return text[: self._max_chars] + "\n[truncated]"

    def read(self, tool_id: str, detail: str = "full") -> str:
        if self.remaining_reads <= 0:
            raise ManualReadExhausted(
                f"Manual read budget of {self._max_reads} per decision is exhausted"
            )
        manual = self._catalog.tool(tool_id)
        self._reads.append(tool_id)
        rendered = self._truncate(manual.render(detail, self._style))
        self._delivered_chars += len(rendered)
        return rendered

    def exposure(self) -> dict:
        """What this store actually delivered, for the trace and the row."""

        return {
            "style": self._style or "default",
            "cards_read": len(self._reads),
            "distinct_tools_read": len(set(self._reads)),
            "card_chars_delivered": self._delivered_chars,
        }

    def read_many(
        self, tool_ids: tuple[str, ...], detail: str = "full"
    ) -> dict[str, str]:
        rendered: dict[str, str] = {}
        for tool_id in tool_ids:
            if self.remaining_reads <= 0:
                break
            try:
                rendered[tool_id] = self.read(tool_id, detail)
            except KeyError:
                continue
        return rendered

    def describe(self) -> Mapping[str, Any]:
        return {
            "catalog_version": self._catalog.version,
            "fingerprint": self._catalog.fingerprint(),
            "max_reads": self._max_reads,
            "max_chars": self._max_chars,
        }
