"""Bounded agent memory: the one store an agent may write, and all it may write.

``AgentMemoryStore`` is the kernel-owned planning notebook that persists
across decisions within a single solve. It exists so a session-capable
policy can carry judgements forward ("the quadratic model over-promised
twice near x_best", "explore after the next repair") without smuggling them
through prompt re-injection, and so that everything it carries is visible
in the trace.

Security contract, stated once:

- It is **agent-private state, never kernel input**: the kernel does not
  read memory to make any decision — not validation, not budgets, not the
  ratio test. An agent that writes lies into memory can only mislead
  itself.
- It is **not the evaluation ledger** and cannot touch it: entries are
  plain bounded text; there is no way to record, alter, or forge an
  ``(x, f(x))`` event here.
- Every operation is dispatched by the kernel through the metered session
  (:class:`~nexteval.agent.session.DecisionSession`), so writes and reads
  are charged and traced exactly like any other session attempt — failed
  and rejected operations included.
- Budgets are hard: per-entry characters, total characters, and entry
  count. A rejected write is a structured error the agent sees, never an
  exception and never a silent truncation (silently truncated notes would
  be read back later as if the agent had written them).

The store is deliberately append/delete only. There is no in-place edit:
replacing a note is delete + write, which keeps note identity stable — a
``note_id`` either means exactly what was written under it or no longer
exists.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class MemoryBudget:
    max_entries: int = 16
    max_chars: int = 4000
    max_entry_chars: int = 500

    def to_dict(self) -> dict[str, int]:
        return {
            "max_entries": self.max_entries,
            "max_chars": self.max_chars,
            "max_entry_chars": self.max_entry_chars,
        }


class MemoryRejected(ValueError):
    """A memory operation the budgets or arguments do not allow.

    Raised (never propagated to the agent as an exception) so the session
    dispatch can convert it into its standard structured error — one code
    path for every way a session attempt can fail.
    """


class AgentMemoryStore:
    """Append/delete note store with hard character and entry budgets."""

    def __init__(self, budget: MemoryBudget | None = None) -> None:
        self._budget = budget or MemoryBudget()
        self._entries: dict[int, dict[str, Any]] = {}
        self._next_id = 1
        self._writes = 0
        self._deletes = 0

    # ------------------------------------------------------------ accounting
    @property
    def budget(self) -> MemoryBudget:
        return self._budget

    @property
    def chars_used(self) -> int:
        return sum(len(entry["text"]) for entry in self._entries.values())

    @property
    def writes(self) -> int:
        return self._writes

    @property
    def deletes(self) -> int:
        return self._deletes

    def __len__(self) -> int:
        return len(self._entries)

    # ------------------------------------------------------------ operations
    def write(self, text: str, *, decision_id: int) -> dict[str, Any]:
        if not isinstance(text, str):
            raise MemoryRejected("memory note text must be a string")
        note = text.strip()
        if not note:
            raise MemoryRejected("memory note text must be non-empty")
        if len(note) > self._budget.max_entry_chars:
            raise MemoryRejected(
                f"note of {len(note)} chars exceeds the per-entry cap "
                f"({self._budget.max_entry_chars}); shorten it — notes are "
                "never silently truncated"
            )
        if len(self._entries) >= self._budget.max_entries:
            raise MemoryRejected(
                f"memory is full ({self._budget.max_entries} entries); "
                "delete a note before writing another"
            )
        if self.chars_used + len(note) > self._budget.max_chars:
            raise MemoryRejected(
                f"note of {len(note)} chars would exceed the total memory "
                f"budget ({self.chars_used}/{self._budget.max_chars} used); "
                "delete a note or shorten this one"
            )
        note_id = self._next_id
        self._next_id += 1
        self._entries[note_id] = {
            "note_id": note_id,
            "decision_id": int(decision_id),
            "text": note,
        }
        self._writes += 1
        return dict(self._entries[note_id])

    def delete(self, note_id: Any) -> dict[str, Any]:
        if isinstance(note_id, bool) or not isinstance(note_id, int):
            raise MemoryRejected("note_id must be an integer")
        entry = self._entries.pop(note_id, None)
        if entry is None:
            raise MemoryRejected(f"no memory note with note_id {note_id}")
        self._deletes += 1
        return {"deleted": note_id}

    def entries(self) -> list[dict[str, Any]]:
        """All notes, oldest first, JSON-safe copies."""

        return [dict(self._entries[key]) for key in sorted(self._entries)]

    def to_dict(self) -> dict[str, Any]:
        """Bounded snapshot for traces and summaries."""

        return {
            "budget": self._budget.to_dict(),
            "entries": self.entries(),
            "chars_used": self.chars_used,
            "writes": self._writes,
            "deletes": self._deletes,
        }
