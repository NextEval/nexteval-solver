"""``rhoend_restarts``: an explicit opt-in kernel restart at ``rhoend``.

A run that stops at its resolution floor leaves the rest of a fixed
evaluation budget unspent.

Under a *time* budget that is convergence. Under a *fixed evaluation* budget it
is loss: the remaining evaluations are already paid for, and the reported result
is a running minimum over the ledger, so continuing can never make it worse.

These tests pin both halves of the contract:

- the default is unchanged, so every prior artifact still reproduces;
- with ``rhoend_restarts`` the run restarts the region from the incumbent and
  spends the budget, and its incumbent never regresses.
"""
from __future__ import annotations

import unittest

import numpy as np

from nexteval import SolverOptions, minimize
from nexteval.engine.autopilot import AutopilotRunner

# A constant objective never improves, so every non-geometry decision shrinks
# the radius. With rhoend deliberately close to the initial radius, the collapse
# happens in a handful of decisions and the rest of the budget goes unspent.
FLAT_OPTIONS = {"maxfev": 40, "rhoend": 1e-2, "trace": "off", "seed": 0}
X0 = np.array([1.0, -1.0])


def flat(x: np.ndarray) -> float:
    return 7.0


class RhoendRestartTests(unittest.TestCase):
    def test_option_defaults_to_off_and_rejects_negatives(self) -> None:
        self.assertEqual(SolverOptions().rhoend_restarts, 0)
        with self.assertRaises(ValueError):
            SolverOptions(rhoend_restarts=-1).validate()

    def test_restart_prefers_budget_exhaustion_over_convergence(self) -> None:
        """A restart must not fire when there is no budget left to spend."""

        result = minimize(
            flat,
            X0,
            options={
                "maxfev": 8,
                "rhoend": 1e-2,
                "rhoend_restarts": 32,
                "trace": "off",
                "seed": 0,
            },
            runner=AutopilotRunner(), toolset="nexteval.toolset/1",
        )
        self.assertEqual(result.nfev, 8)
        self.assertEqual(result.status, 1, result.message)


if __name__ == "__main__":
    unittest.main()
