"""Kernel-owned evaluation consistency boundary.

``fun`` invocation, budget reservation, ledger append, and evaluation trace
emission happen inside one :meth:`EvaluationTransaction.commit` call and
nowhere else. The guarantees:

- exactly one ledger record per real objective call, in call order;
- ``nfev == len(ledger)`` at every boundary outside this method;
- a duplicate-cache hit neither consumes budget nor appends a record (it may
  emit a separate ``cache_hit`` trace event);
- an objective exception or non-finite return still committed a real call, so
  an ordered record with the attempted ``x`` and error metadata is appended;
- a ``BaseException`` (KeyboardInterrupt, SystemExit, ...) raised by the
  objective is recorded as ``status="interrupted"`` and re-raised only after
  the record and its trace event are committed.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any, Callable

import numpy as np

from .budget import BudgetLedger
from .history import EvaluationRecord, OptimizationHistory
from .objective import ObjectiveInvoker




def _safe_exception_text(exc: BaseException) -> str:
    """Format an objective exception without ever raising during accounting."""
    name = type(exc).__name__
    try:
        detail = str(exc)
    except Exception:
        detail = "<unprintable exception>"
    return f"{name}: {detail}" if detail else name


@dataclass(frozen=True)
class CommitOutcome:
    record: EvaluationRecord
    cache_hit: bool


class EvaluationTransaction:
    """The only component that consumes budget or appends to the ledger."""

    def __init__(
        self,
        invoker: ObjectiveInvoker,
        budget: BudgetLedger,
        ledger: OptimizationHistory,
        emit_event: Callable[[str, dict[str, Any]], None],
        *,
        cache_evaluations: bool,
        cache_invalid_evaluations: bool = False,
    ) -> None:
        self._invoker = invoker
        self._budget = budget
        self._ledger = ledger
        self._emit = emit_event
        self._cache_evaluations = cache_evaluations
        self._cache_invalid_evaluations = cache_invalid_evaluations

    def commit(self, x: np.ndarray, *, decision_id: int, source_tool: str) -> CommitOutcome:
        point = np.array(x, dtype=float, copy=True)
        if point.shape != (self._invoker.dimension,):
            raise ValueError(
                f"Candidate must have shape ({self._invoker.dimension},), got {point.shape}"
            )
        if not np.all(np.isfinite(point)):
            raise ValueError("Candidate contains non-finite coordinates")

        if self._cache_evaluations:
            cached = self._ledger.find_cached(point)
            if cached is not None:
                self._emit(
                    "cache_hit",
                    {
                        "decision_id": decision_id,
                        "source_tool": source_tool,
                        "x": point.tolist(),
                        "value": cached.value,
                        "cached_eval_id": cached.eval_id,
                    },
                )
                return CommitOutcome(record=cached, cache_hit=True)

        eval_id = self._budget.consume()
        start = perf_counter()
        value: float | None = None
        status = "ok"
        error: str | None = None
        interrupt: BaseException | None = None
        try:
            raw = self._invoker.call(point)
            value = float(raw)
            if not np.isfinite(value):
                status = "invalid"
                error = f"Objective returned a non-finite value: {value!r}"
        except Exception as exc:  # Objective failures are data; the call still happened.
            value = None
            status = "invalid"
            error = _safe_exception_text(exc)
        except BaseException as exc:  # Interrupts commit the record first, then propagate.
            value = None
            status = "interrupted"
            error = _safe_exception_text(exc)
            interrupt = exc
        wall_time = perf_counter() - start

        record = EvaluationRecord(
            eval_id=eval_id,
            decision_id=decision_id,
            x=point,
            value=value,
            status=status,
            source_tool=source_tool,
            wall_time=wall_time,
            error=error,
        )
        self._ledger.append(record)
        if (
            self._cache_evaluations
            and self._cache_invalid_evaluations
            and status == "invalid"
        ):
            self._ledger.cache_failure(record)
        self._emit("evaluation", {**record.to_dict(), "ledger_index": len(self._ledger)})
        if len(self._ledger) != self._budget.nfev:
            raise RuntimeError(
                "Ledger invariant violated: "
                f"nfev={self._budget.nfev} but ledger holds {len(self._ledger)} records"
            )
        if interrupt is not None:
            raise interrupt
        return CommitOutcome(record=record, cache_hit=False)
