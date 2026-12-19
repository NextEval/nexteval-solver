"""Incrementally synced read-only workspace ledger over the trusted host history."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from nexteval.runtime.client import BridgeClient
from nexteval.runtime.telemetry import record_call


@dataclass(frozen=True)
class LedgerSnapshot:
    """Consistent, immutable snapshot of all committed evaluations so far."""

    X: np.ndarray
    F: np.ndarray
    valid: np.ndarray
    eval_ids: np.ndarray
    sources: tuple[str, ...]
    x0: np.ndarray
    maxfun: int
    n_used: int
    remaining: int
    ledger_version: int
    observation_policy: dict[str, Any]

    @property
    def dimension(self) -> int:
        return int(self.x0.shape[0])

    def best(self) -> tuple[np.ndarray, float]:
        """Return ``(x_best, f_best)`` over all valid evaluations (first-minimum tie rule)."""
        idx = np.flatnonzero(self.valid & np.isfinite(self.F))
        if idx.size == 0:
            raise RuntimeError("No valid objective evaluation is available")
        best_pos = int(idx[int(np.argmin(self.F[idx]))])
        return self.X[best_pos].copy(), float(self.F[best_pos])

    def best_or_none(self) -> tuple[np.ndarray, float] | None:
        idx = np.flatnonzero(self.valid & np.isfinite(self.F))
        if idx.size == 0:
            return None
        best_pos = int(idx[int(np.argmin(self.F[idx]))])
        return self.X[best_pos].copy(), float(self.F[best_pos])

    def distinct_valid(self, *, aggregate: str = "mean") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Group valid evaluations by exact site key -> ``(X_u, F_u, counts)``."""
        ok = self.valid & np.isfinite(self.F)
        if not np.any(ok):
            n = self.dimension
            return np.zeros((0, n), dtype=float), np.zeros(0, dtype=float), np.zeros(0, dtype=int)
        X_ok = self.X[ok]
        F_ok = self.F[ok]
        groups: dict[bytes, list[int]] = {}
        order: list[bytes] = []
        for i in range(X_ok.shape[0]):
            key = np.ascontiguousarray(X_ok[i], dtype=np.float64).tobytes()
            if key not in groups:
                groups[key] = [i]
                order.append(key)
            else:
                groups[key].append(i)
        m = len(order)
        n = self.dimension
        Xu = np.empty((m, n), dtype=float)
        Fu = np.empty(m, dtype=float)
        counts = np.empty(m, dtype=int)
        for row, key in enumerate(order):
            idxs = groups[key]
            Xu[row] = X_ok[idxs[0]]
            vals = F_ok[idxs]
            counts[row] = len(idxs)
            if aggregate == "first":
                Fu[row] = float(vals[0])
            elif aggregate == "min":
                Fu[row] = float(np.min(vals))
            elif aggregate == "median":
                Fu[row] = float(np.median(vals))
            else:
                Fu[row] = float(np.mean(vals))
        return Xu, Fu, counts


class Ledger:
    """Incrementally synchronized workspace handle onto the trusted host ledger."""

    def __init__(self, client: BridgeClient) -> None:
        self._client = client
        self._records: list[dict[str, Any]] = []
        self._last_eval_id: int = 0
        self._ledger_version: int = 0
        self._n_used: int = 0
        self._remaining: int = client.maxfun

    def _sync(self) -> None:
        while True:
            page = self._client.history_page(after_eval_id=self._last_eval_id, limit=2048)
            recs = page.get("records") or []
            if recs:
                self._records.extend(recs)
                self._last_eval_id = int(recs[-1]["eval_id"])
            self._ledger_version = int(page.get("ledger_version", self._ledger_version))
            self._n_used = int(page.get("nfev", len(self._records)))
            self._remaining = int(page.get("remaining", max(0, self._client.maxfun - self._n_used)))
            if not page.get("has_more"):
                break

    def snapshot(self) -> LedgerSnapshot:
        """Return a fresh consistent snapshot synced incrementally from the host."""
        record_call("ledger.snapshot")
        self._sync()
        hello = self._client.hello()
        n = int(hello["dimension"])
        x0 = np.array(hello["x0"], dtype=float)
        x0.flags.writeable = False
        m = len(self._records)
        if m == 0:
            X = np.zeros((0, n), dtype=float)
            F = np.zeros(0, dtype=float)
            valid = np.zeros(0, dtype=bool)
            eval_ids = np.zeros(0, dtype=int)
            sources: tuple[str, ...] = ()
        else:
            X = np.array([r["x"] for r in self._records], dtype=float).reshape(m, n)
            F = np.array(
                [math.nan if (not r["valid"] or r["value"] is None) else float(r["value"]) for r in self._records],
                dtype=float,
            )
            valid = np.array([bool(r["valid"]) for r in self._records], dtype=bool)
            eval_ids = np.array([int(r["eval_id"]) for r in self._records], dtype=int)
            sources = tuple(str(r.get("source", "")) for r in self._records)
        X.flags.writeable = False
        F.flags.writeable = False
        valid.flags.writeable = False
        eval_ids.flags.writeable = False
        return LedgerSnapshot(
            X=X,
            F=F,
            valid=valid,
            eval_ids=eval_ids,
            sources=sources,
            x0=x0,
            maxfun=int(hello["maxfev"]),
            n_used=self._n_used,
            remaining=self._remaining,
            ledger_version=self._ledger_version,
            observation_policy=dict(hello.get("observation_policy") or {}),
        )

    def best(self) -> tuple[np.ndarray, float]:
        record_call("ledger.best")
        return self.snapshot().best()

    @property
    def n_used(self) -> int:
        st = self._client.state()
        return int(st["nfev"])

    @property
    def remaining(self) -> int:
        st = self._client.state()
        return int(st["remaining"])

    @property
    def X(self) -> np.ndarray:
        return self.snapshot().X

    @property
    def F(self) -> np.ndarray:
        return self.snapshot().F

    @property
    def valid(self) -> np.ndarray:
        return self.snapshot().valid
