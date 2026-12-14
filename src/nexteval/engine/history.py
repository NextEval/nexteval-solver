"""The evaluated ledger: a mechanical, chronological record of real calls.

Exactly one :class:`EvaluationRecord` exists per actual invocation of the user
objective, appended in call order by :class:`~nexteval.engine.transaction.
EvaluationTransaction` and by nothing else. Duplicate-cache lookups never
append. The incumbent is derived from this ledger; there is no separately
mutable best.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Iterator

import numpy as np


@dataclass(frozen=True)
class EvaluationRecord:
    """One real objective invocation, including failed and interrupted ones.

    The committed point is mechanical evidence: construction stores an
    independent ``writeable=False`` copy of ``x``, so no later kernel, helper,
    or test reference can rewrite a canonical record in place.
    """

    eval_id: int
    decision_id: int
    x: np.ndarray
    value: float | None
    status: str  # "ok" | "invalid" | "interrupted"
    source_tool: str
    wall_time: float
    error: str | None = None

    def __post_init__(self) -> None:
        frozen = np.array(self.x, dtype=float, copy=True)
        frozen.flags.writeable = False
        object.__setattr__(self, "x", frozen)

    @property
    def valid(self) -> bool:
        return self.status == "ok" and self.value is not None and np.isfinite(self.value)

    def to_dict(self) -> dict[str, Any]:
        return {
            "eval_id": self.eval_id,
            "decision_id": self.decision_id,
            "x": self.x.tolist(),
            "value": self.value,
            "status": self.status,
            "source_tool": self.source_tool,
            "wall_time": self.wall_time,
            "error": self.error,
        }


class OptimizationHistory:
    """Append-only ledger of real evaluations plus a duplicate-point cache."""

    def __init__(self) -> None:
        self._records: list[EvaluationRecord] = []
        self._cache: dict[bytes, EvaluationRecord] = {}

    def __len__(self) -> int:
        return len(self._records)

    def __iter__(self) -> Iterator[EvaluationRecord]:
        return iter(self._records)

    @property
    def records(self) -> tuple[EvaluationRecord, ...]:
        return tuple(self._records)

    @staticmethod
    def key(x: np.ndarray) -> bytes:
        return np.ascontiguousarray(x, dtype=np.float64).tobytes()

    def find_cached(self, x: np.ndarray) -> EvaluationRecord | None:
        return self._cache.get(self.key(x))

    def append(self, record: EvaluationRecord) -> None:
        """Kernel-internal: only EvaluationTransaction may call this."""

        self._records.append(record)
        if record.valid:
            self._cache.setdefault(self.key(record.x), record)

    def cache_failure(self, record: EvaluationRecord) -> None:
        """Cache an INVALID record so its point is never re-evaluated.

        Kernel-internal, called by EvaluationTransaction only when the
        ``cache_invalid_evaluations`` option opted in: re-submitting a point
        that already returned NaN/Inf or raised re-learns nothing on a
        deterministic objective, and when only valid records were cached,
        every deterministic re-proposal of a known-bad point burned a real
        objective call and a slot of the invalid-evaluation limit (measured:
        one NaN point evaluated ten times, then termination with 13 of 150
        evaluations spent). Interrupted records are never cached: the value
        never existed and the interrupt, not the objective, is what happened
        there. The ledger itself is untouched — this only affects whether a
        later identical submission calls the objective again.
        """

        if record.status == "invalid":
            self._cache.setdefault(self.key(record.x), record)

    def valid_records(self, *, unique: bool = True) -> list[EvaluationRecord]:
        records = [record for record in self._records if record.valid]
        if not unique:
            return records
        seen: set[bytes] = set()
        result: list[EvaluationRecord] = []
        for record in records:
            key = self.key(record.x)
            if key not in seen:
                result.append(record)
                seen.add(key)
        return result

    def best(self) -> EvaluationRecord:
        records = self.valid_records(unique=False)
        if not records:
            raise RuntimeError("No valid objective evaluation is available")
        return min(records, key=lambda record: float(record.value))

    def recent(self, count: int = 12) -> list[EvaluationRecord]:
        return self._records[-count:]


@dataclass(frozen=True)
class NonfiniteEvidence:
    """What re-measurements have shown about the run's non-finite values.

    ``transient``: points measured non-finite AND finite -- the failure was
    a property of the call, not of the point. ``persistent``: points
    measured non-finite at least twice and never finite. ``finite_keys``:
    every point with at least one finite measurement. A run with no
    re-measured failure has zero of both and no evidence either way.
    """

    transient: int
    persistent: int
    finite_keys: frozenset

    @property
    def retry_allowed(self) -> bool:
        """Re-measure a fresh non-finite value while the run's own
        re-measurements have not shown failures to be persistent more often
        than transient. The first failure is always re-measured once: on a
        deterministic domain edge that costs one evaluation per run, after
        which the evidence stops further retries."""

        return self.persistent <= self.transient


def nonfinite_evidence(records: Iterable[Any]) -> NonfiniteEvidence:
    """The evidence in ``records``: ledger records or snapshot record views,
    anything with ``x`` and ``valid``. One rule for every entry point that
    re-measures (trust-region campaigns and single-step actions alike)."""

    finite: dict[bytes, int] = {}
    failed: dict[bytes, int] = {}
    for record in records:
        key = OptimizationHistory.key(np.asarray(record.x, dtype=np.float64))
        target = finite if record.valid else failed
        target[key] = target.get(key, 0) + 1
    transient = sum(1 for key in failed if key in finite)
    persistent = sum(1 for key, count in failed.items() if count >= 2 and key not in finite)
    return NonfiniteEvidence(transient, persistent, frozenset(finite))
