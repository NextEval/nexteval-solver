from __future__ import annotations

from dataclasses import dataclass


class BudgetExhausted(RuntimeError):
    pass


@dataclass
class BudgetLedger:
    maxfev: int
    nfev: int = 0

    @property
    def remaining(self) -> int:
        return self.maxfev - self.nfev

    @property
    def exhausted(self) -> bool:
        return self.remaining <= 0

    def consume(self) -> int:
        if self.exhausted:
            raise BudgetExhausted("Objective evaluation budget exhausted")
        self.nfev += 1
        return self.nfev
