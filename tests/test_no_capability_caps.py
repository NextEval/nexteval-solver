"""Scope numbers are guidance, not capability caps.

Scope numbers in the documentation are guidance, not limits: the public API
and the tool path accept high dimensions, indices, and budgets.
"""
from __future__ import annotations

import unittest

import numpy as np

from nexteval import minimize
from nexteval.agent.action_schema import validate_parameters
from nexteval.catalog.manuals import DIRECTION_STEP, DIRECTIONAL_PROBE, POLL_SET
from nexteval.catalog.spec import resolve_parameters_from_manual
from nexteval.engine.autopilot import AutopilotRunner


class PublicApiHighDimensionTests(unittest.TestCase):
    def test_minimize_at_n64_runs_with_exact_accounting(self) -> None:
        calls = {"count": 0}

        def fun(x: np.ndarray) -> float:
            calls["count"] += 1
            return float(x @ x)

        result = minimize(
            fun,
            np.full(64, 0.5),
            options={"maxfev": 12, "trace": "off"},
            runner=AutopilotRunner(), toolset="nexteval.toolset/1",
        )
        self.assertEqual(result.x.shape, (64,))
        # The budget/ledger invariant must hold unchanged at high dimension:
        # reported nfev is exactly the number of true objective calls.
        self.assertEqual(result.nfev, calls["count"])
        self.assertLessEqual(result.nfev, 12)

    def test_maxfev_above_200_is_accepted_and_fully_usable(self) -> None:
        calls = {"count": 0}

        def rosenbrock(x: np.ndarray) -> float:
            calls["count"] += 1
            return float(100.0 * (x[1] - x[0] ** 2) ** 2 + (1.0 - x[0]) ** 2)

        result = minimize(
            rosenbrock,
            np.array([-1.2, 1.0]),
            # rhoend far below reach so the run can only stop on the budget.
            options={"maxfev": 230, "rhoend": 1e-300, "trace": "off"},
            runner=AutopilotRunner(), toolset="nexteval.toolset/1",
        )
        # 200 is a default, not a ceiling: the run must cross it and spend
        # the whole explicit budget.
        self.assertEqual(result.nfev, 230)
        self.assertEqual(calls["count"], 230)


class ToolPathHighDimensionTests(unittest.TestCase):

    def test_integer_index_parameters_are_not_clipped_to_49(self) -> None:
        # Before this regression test, resolve_parameters_from_manual clipped
        # `index` into the documented [0, 49] bound, silently probing the
        # wrong axis for any n > 50.
        resolved = resolve_parameters_from_manual(
            DIRECTIONAL_PROBE, {"reference": "coordinate", "index": 70}
        )
        self.assertEqual(resolved["index"], 70)
        resolved = resolve_parameters_from_manual(POLL_SET, {"start_index": 60})
        self.assertEqual(resolved["start_index"], 60)

    def test_direction_vectors_longer_than_50_validate(self) -> None:
        schema = DIRECTION_STEP.json_schema()
        error = validate_parameters(
            {"reference": "custom", "direction": [1.0] * 64}, schema
        )
        self.assertIsNone(error)

if __name__ == "__main__":
    unittest.main()
