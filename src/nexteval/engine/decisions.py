"""Bounded in-memory decision record — separate from the evaluation ledger.

The evaluation ledger stays exactly what it is: mechanical ``(x, observed f,
status, attribution)`` facts, one record per real objective call, owned by the
kernel transaction. This module records the DECISION stream next to it: which
resolved action ran, who decided it, what was rejected on the way, which
evaluation ids it produced, and what the kernel concluded (improvement, ratio,
radius transition). It lets an agent ask "what did I just try and how did it
end" without replaying the persistent trace, which agents cannot read.

Boundaries, by construction:

- appended only by the kernel solve loop, after the decision fully settled;
- content is validated-action fields plus kernel-derived facts — never raw
  provider text, hidden reasoning, credentials, problem identity, optimum, or
  clean values (the observed values it references live in the ledger the
  policy already sees);
- bounded (``maxlen``) and in-memory: trace-off runs keep it, persistence
  remains the trace writer's separately configured job;
- exposed to policies only as deep-frozen JSON-safe dicts on the snapshot.
"""
from __future__ import annotations

from collections import deque
from typing import Any, Iterable, Mapping

#: Enough for any small-budget run to keep every decision, small enough to be
#: an obviously bounded memory. Not configurable from the agent side.
DEFAULT_MAXLEN = 512

_TEXT_LIMIT = 200


def _clip(text: str) -> str:
    text = str(text)
    return text if len(text) <= _TEXT_LIMIT else text[: _TEXT_LIMIT - 1] + "…"


class DecisionMemory:
    """Kernel-owned bounded record of settled decisions."""

    def __init__(self, maxlen: int = DEFAULT_MAXLEN) -> None:
        self._records: deque[dict[str, Any]] = deque(maxlen=int(maxlen))
        self.total = 0
        self.rejected_total = 0

    def append(
        self,
        *,
        decision_id: int,
        decided_by: str,
        fallback_kind: str | None,
        tool: str,
        parameters: Mapping[str, Any],
        purpose: str,
        rationale: str,
        errors: Iterable[Mapping[str, str]],
        eval_ids: Iterable[int],
        cache_hits: int,
        improved: bool,
        ratio: float | None,
        radius_reason: str,
        radius_after: float,
        model_class: str | None = None,
    ) -> None:
        error_list = [
            {"source": str(e.get("source", "")), "error": _clip(e.get("error", ""))}
            for e in errors
        ]
        rejected = bool(error_list) or fallback_kind is not None
        if rejected:
            self.rejected_total += 1
        self.total += 1
        self._records.append(
            {
                "decision_id": int(decision_id),
                "decided_by": str(decided_by),
                "fallback_kind": fallback_kind,
                "tool": str(tool),
                "parameters": dict(parameters),
                "purpose": str(purpose),
                "rationale": _clip(rationale),
                "rejected_attempts": error_list,
                "eval_ids": [int(i) for i in eval_ids],
                "cache_hits": int(cache_hits),
                "improved": bool(improved),
                "ratio": None if ratio is None else float(ratio),
                # KERNEL-REALIZED model class of a scored model move (None
                # otherwise): what the kernel actually fitted at settlement,
                # persisted so later views never re-attribute "auto".
                "model_class": None if model_class is None else str(model_class),
                "radius_reason": str(radius_reason),
                "radius_after": float(radius_after),
            }
        )

    def view(self, count: int = 10) -> dict[str, Any]:
        """Bounded JSON-safe summary for the snapshot/observer surface."""

        recent = list(self._records)[-max(0, int(count)):]
        by_tool: dict[str, int] = {}
        for record in self._records:
            by_tool[record["tool"]] = by_tool.get(record["tool"], 0) + 1
        last_rejected = None
        for record in reversed(self._records):
            if record["rejected_attempts"] or record["fallback_kind"]:
                last_rejected = record
                break
        return {
            "total_decisions": self.total,
            "window": len(self._records),
            "rejected_decisions": self.rejected_total,
            "by_tool": by_tool,
            "recent": recent,
            "last_rejected": last_rejected,
        }
