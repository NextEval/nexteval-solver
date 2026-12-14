"""Shared helpers for behavioral tests."""
from __future__ import annotations

import numpy as np

from nexteval.engine.budget import BudgetLedger
from nexteval.engine.history import EvaluationRecord, OptimizationHistory
from nexteval.engine.snapshot import (
    DiagnosticsProvider,
    SolverSnapshot,
    build_ledger_view,
    freeze_array,
)
from nexteval.tools import toolset_registry


def make_history(points_values: list[tuple[np.ndarray, float]]) -> OptimizationHistory:
    history = OptimizationHistory()
    for index, (point, value) in enumerate(points_values, start=1):
        history.append(
            EvaluationRecord(
                eval_id=index,
                decision_id=index - 1,
                x=np.asarray(point, dtype=float),
                value=float(value),
                status="ok",
                source_tool="test",
                wall_time=0.0,
            )
        )
    return history


def make_snapshot(
    history: OptimizationHistory | None = None,
    *,
    dimension: int = 2,
    decision_id: int = 3,
    radius: float = 1.0,
    registry=None,
) -> SolverSnapshot:
    if history is None:
        history = make_history(
            [
                (np.zeros(2), 0.0),
                (np.array([1.0, 0.0]), 1.0),
                (np.array([0.0, 1.0]), 1.0),
            ]
        )
    registry = registry or toolset_registry()
    best = history.best()
    budget = BudgetLedger(maxfev=100, nfev=len(history))
    provider = DiagnosticsProvider(registry.observers())
    snapshot = SolverSnapshot(
        run_id="test-run",
        dimension=dimension,
        decision_id=decision_id,
        nfev=budget.nfev,
        maxfev=budget.maxfev,
        remaining=budget.remaining,
        radius=radius,
        initial_radius=radius,
        x_best=freeze_array(best.x),
        f_best=float(best.value),
        history=build_ledger_view(history.records),
        diagnostics=provider,
    )
    provider.bind(snapshot)
    return snapshot
