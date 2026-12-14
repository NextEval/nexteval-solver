from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .budget import BudgetLedger
from .history import OptimizationHistory


@dataclass
class OptimizationState:
    run_id: str
    dimension: int
    history: OptimizationHistory
    budget: BudgetLedger
    radius: float
    initial_radius: float
    decision_id: int = 0
    agent_calls: int = 0
    invalid_evaluations: int = 0

    @property
    def best_x(self) -> np.ndarray:
        return self.history.best().x.copy()

    @property
    def best_value(self) -> float:
        return float(self.history.best().value)
