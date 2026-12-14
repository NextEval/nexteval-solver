"""Markdown knowledge cards and the stable knowledge-access seam.

:class:`KnowledgeStore` is the protocol future knowledge bases implement.
:class:`BoundedKnowledgeStore` is the capability a task episode serves
through ``search_knowledge``: it caps reads and truncates card text so an
agent consumes knowledge under an explicit, recorded budget. No vector
database, no embeddings — keyword scoring over three markdown files.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class KnowledgeCard:
    card_id: str
    text: str


@runtime_checkable
class KnowledgeStore(Protocol):
    def ids(self) -> tuple[str, ...]:
        ...

    def get(self, card_id: str) -> KnowledgeCard:
        ...

    def search(self, query: str, *, limit: int = 3) -> tuple[KnowledgeCard, ...]:
        ...


class KnowledgeCatalog:
    def __init__(self) -> None:
        root = files("nexteval.knowledge").joinpath("cards")
        self._cards = {
            item.name.removesuffix(".md"): KnowledgeCard(
                item.name.removesuffix(".md"), item.read_text(encoding="utf-8")
            )
            for item in root.iterdir()
            if item.name.endswith(".md")
        }

    def ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._cards))

    def describe(self) -> dict:
        """What this catalogue contains, for summaries and config blocks.

        Recorded so that a summary states what was offered: without it a
        reader cannot tell an unused catalogue from an empty one.
        The fingerprint covers card ids and text, so a changed pack is
        visible without shipping the pack into the summary.
        """

        import hashlib

        payload = "\n".join(
            f"{card_id}:{self._cards[card_id].text}" for card_id in sorted(self._cards)
        )
        return {
            "entries": len(self._cards),
            "ids": list(sorted(self._cards)),
            "chars": sum(len(card.text) for card in self._cards.values()),
            "fingerprint": hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16],
        }

    def get(self, card_id: str) -> KnowledgeCard:
        return self._cards[card_id]

    def search(self, query: str, *, limit: int = 3) -> tuple[KnowledgeCard, ...]:
        terms = [term.lower() for term in query.split() if term]
        scored: list[tuple[int, KnowledgeCard]] = []
        for card in self._cards.values():
            haystack = f"{card.card_id}\n{card.text}".lower()
            score = sum(haystack.count(term) for term in terms)
            if score:
                scored.append((score, card))
        scored.sort(key=lambda item: (-item[0], item[1].card_id))
        return tuple(card for _, card in scored[:limit])


class KnowledgeReadExhausted(RuntimeError):
    pass


class BoundedKnowledgeStore:
    """Per-decision knowledge capability with a hard read cap and text budget."""

    def __init__(self, inner: KnowledgeStore, *, max_reads: int = 6, max_chars: int = 4000) -> None:
        self._inner = inner
        self._max_reads = max_reads
        self._max_chars = max_chars
        self._reads: list[str] = []

    @property
    def reads(self) -> tuple[str, ...]:
        return tuple(self._reads)

    @property
    def remaining_reads(self) -> int:
        return max(0, self._max_reads - len(self._reads))

    def _truncate(self, card: KnowledgeCard) -> KnowledgeCard:
        if len(card.text) <= self._max_chars:
            return card
        return KnowledgeCard(card.card_id, card.text[: self._max_chars] + "\n[truncated]")

    def _charge(self, card_id: str) -> None:
        if len(self._reads) >= self._max_reads:
            raise KnowledgeReadExhausted(
                f"Knowledge read budget of {self._max_reads} per decision is exhausted"
            )
        self._reads.append(card_id)

    def ids(self) -> tuple[str, ...]:
        return self._inner.ids()

    def get(self, card_id: str) -> KnowledgeCard:
        self._charge(card_id)
        return self._truncate(self._inner.get(card_id))

    def search(self, query: str, *, limit: int = 3) -> tuple[KnowledgeCard, ...]:
        cards = self._inner.search(query, limit=limit)
        selected = []
        for card in cards:
            if self.remaining_reads <= 0:
                break
            self._charge(card.card_id)
            selected.append(self._truncate(card))
        return tuple(selected)
