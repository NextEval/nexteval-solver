"""Snapshot surface handed to tools and policies.

Arrays are copies with ``writeable=False``, mappings are ``MappingProxyType``
views over dicts nothing else references, and sequences are tuples. The kernel
builds one :class:`SolverSnapshot` per decision; tools and policies can inspect
it but cannot reach the live ledger, budget, trace writer, or root RNG.

**What these wrappers are and are not.** They are bug containment against
fallible first-party code, not a sandbox. Nothing in one Python process can
stop determined introspection: ``flags.writeable`` can be set back to True on
an array that owns its data, ``object.__setattr__`` writes through a frozen
dataclass, and a ``MappingProxyType`` can be reached through its referents. The
guarantee the kernel actually enforces is stronger and does not depend on any
of that: **the kernel never reads back a value it handed across the boundary.**
Control-flow inputs -- the incumbent and radius used for validation, the model
scored by the ratio test, the last-resort point -- are all recomputed from
kernel-owned state. See ``docs/architecture.md``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from nexteval.serialization import jsonable_copy

__all__ = [
    "DiagnosticsProvider",
    "EvalView",
    "LedgerView",
    "SolverSnapshot",
    "build_ledger_view",
    "deep_freeze",
    "freeze_array",
    "jsonable_copy",
]


def freeze_array(values: Any) -> np.ndarray:
    """Return an independent float64 copy that cannot be written in place."""

    frozen = np.array(values, dtype=float, copy=True)
    frozen.flags.writeable = False
    return frozen


def deep_freeze(value: Any) -> Any:
    """Recursively convert a structure into an immutable equivalent."""

    if isinstance(value, np.ndarray):
        return freeze_array(value)
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): deep_freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(deep_freeze(item) for item in value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value




@dataclass(frozen=True)
class EvalView:
    """One committed evaluation as agent-facing read-only data.

    ``wall_time`` is deliberately absent: timing stays in the trace and never
    reaches policy- or tool-facing surfaces.
    """

    eval_id: int
    decision_id: int
    x: np.ndarray
    value: float | None
    status: str
    source_tool: str

    @property
    def valid(self) -> bool:
        return self.status == "ok" and self.value is not None and np.isfinite(self.value)

    def to_dict(self) -> dict[str, Any]:
        value = self.value
        if value is not None and not np.isfinite(value):
            value = None
        return {
            "eval_id": self.eval_id,
            "decision_id": self.decision_id,
            "x": self.x.tolist(),
            "value": value,
            "status": self.status,
            "source_tool": self.source_tool,
        }


class LedgerView:
    """Read-only, bounded window onto the evaluated ledger.

    There is no ``append`` and no cache handle; every array is a frozen copy.
    """

    def __init__(self, views: tuple[EvalView, ...]) -> None:
        self._views = views

    def __len__(self) -> int:
        return len(self._views)

    def records(self) -> tuple[EvalView, ...]:
        return self._views

    def recent(self, count: int = 12) -> tuple[EvalView, ...]:
        if count <= 0:
            return ()
        return self._views[-count:]

    def valid(self, *, unique: bool = True) -> tuple[EvalView, ...]:
        views = tuple(view for view in self._views if view.valid)
        if not unique:
            return views
        seen: set[bytes] = set()
        result: list[EvalView] = []
        for view in views:
            key = np.ascontiguousarray(view.x, dtype=np.float64).tobytes()
            if key not in seen:
                seen.add(key)
                result.append(view)
        return tuple(result)

    def distinct(self) -> tuple[EvalView, ...]:
        """One valid measurement per distinct point, in first-measured order.

        ``valid(unique=True)`` with one difference: the incumbent represents
        its own point. A point measured again keeps its first valid
        measurement, unless a later one is the incumbent -- the lowest valid
        value over ALL measurements (:meth:`best`), which under observation
        noise can be a re-measurement. A sample that kept the first
        measurement there would hold a value other than ``f_best`` at
        ``x_best`` and would not contain the incumbent's id. Nothing is
        averaged and nothing leaves the ledger; without such a re-measurement
        the two views are identical.
        """

        views = self.valid(unique=True)
        if not views:
            return views
        best = self.best()
        if any(view.eval_id == best.eval_id for view in views):
            return views
        key = np.ascontiguousarray(best.x, dtype=np.float64).tobytes()
        return tuple(
            best if np.ascontiguousarray(view.x, dtype=np.float64).tobytes() == key else view
            for view in views
        )

    def best(self) -> EvalView:
        views = self.valid(unique=False)
        if not views:
            raise RuntimeError("No valid objective evaluation is available")
        return min(views, key=lambda view: float(view.value))


class DiagnosticsProvider:
    """Kernel-owned lazy diagnostics: compute once per decision, hand out copies.

    Each consumer gets an independent deep-frozen copy. Sharing one object was
    the obvious design and it was wrong: the read-only wrappers are defeatable
    in-process, so one consumer could edit a cached diagnostic and the next
    consumer -- including the deterministic autopilot -- would read the forgery. Copying costs a few small dict allocations per
    decision and removes the channel.
    """

    def __init__(self, observers: Mapping[str, Any]) -> None:
        self._observers = dict(observers)
        self._snapshot: "SolverSnapshot | None" = None
        self._cache: dict[str, Mapping[str, Any]] = {}

    def bind(self, snapshot: "SolverSnapshot") -> None:
        if self._snapshot is not None:
            raise RuntimeError("DiagnosticsProvider is already bound")
        self._snapshot = snapshot

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._observers))

    def computed(self) -> tuple[str, ...]:
        return tuple(sorted(self._cache))

    def get(self, name: str) -> Mapping[str, Any]:
        if name not in self._observers:
            known = ", ".join(self.names())
            raise KeyError(f"Unknown observation tool: {name!r}; known: {known}")
        if name not in self._cache:
            if self._snapshot is None:
                raise RuntimeError("DiagnosticsProvider is not bound to a snapshot")
            try:
                raw = dict(self._observers[name].observe(self._snapshot))
            except Exception as exc:  # A broken observer must not abort the decision.
                raw = {"error": f"{type(exc).__name__}: {exc}"}
            self._cache[name] = jsonable_copy(raw)
        # A fresh structure per caller: observers run once, consumers share nothing.
        return deep_freeze(jsonable_copy(self._cache[name]))


@dataclass(frozen=True)
class SolverSnapshot:
    """Frozen, run-local view of the solve at one decision boundary."""

    run_id: str
    dimension: int
    decision_id: int
    nfev: int
    maxfev: int
    remaining: int
    radius: float
    initial_radius: float
    x_best: np.ndarray
    f_best: float
    history: LedgerView
    diagnostics: DiagnosticsProvider = field(repr=False)
    numerics: Any = field(default=None, repr=False)
    trust_region_state: Mapping[str, Any] = field(default_factory=dict)
    #: Bounded, deep-frozen view of the kernel's decision memory (see
    #: engine/decisions.py). Separate from ``history``, which stays the
    #: mechanical evaluation ledger.
    decisions: Mapping[str, Any] = field(default_factory=dict)
    #: Bounded, deep-frozen view of the kernel's method book (per-family
    #: continuation state written by campaigns; see engine/method_book.py).
    method_book: Mapping[str, Any] = field(default_factory=dict)
    #: Whether this run answers a re-proposed point from the ledger
    #: (``SolverOptions.resolved_evaluation_cache()``), so diagnostics can say
    #: whether repeats in the ledger are real re-measurements. ``None`` when
    #: the builder did not say.
    evaluation_cache: bool | None = None

    def diagnostic(self, name: str) -> Mapping[str, Any]:
        return self.diagnostics.get(name)

    def diagnostic_names(self) -> tuple[str, ...]:
        return self.diagnostics.names()

    def model_fit(
        self,
        model_class: str = "auto",
        *,
        sample: str = "minimal",
        ridge: float = 1e-8,
    ) -> Any:
        """Kernel-fitted local model, for tools and observers.

        The radius policy deliberately does **not** score against this object:
        it refits from kernel-owned state, so a consumer of this fit cannot
        influence the ratio test.
        """

        if self.numerics is None:
            raise RuntimeError("This snapshot carries no numerics provider")
        return self.numerics.fit(model_class, sample=sample, ridge=ridge)

    def covariance(self) -> Any:
        if self.numerics is None:
            raise RuntimeError("This snapshot carries no numerics provider")
        return self.numerics.covariance()


def build_ledger_view(records: Any) -> LedgerView:
    """Freeze kernel ledger records into agent-facing views."""

    views = []
    for record in records:
        value = record.value
        if value is not None and not np.isfinite(value):
            value = None
        views.append(
            EvalView(
                eval_id=record.eval_id,
                decision_id=record.decision_id,
                x=freeze_array(record.x),
                value=value,
                status=record.status,
                source_tool=record.source_tool,
            )
        )
    return LedgerView(tuple(views))
