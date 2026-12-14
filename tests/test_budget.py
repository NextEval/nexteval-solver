import unittest

import numpy as np

from tests.reference_controllers import reference_minimize


class BudgetTests(unittest.TestCase):
    def test_hard_budget_counts_initial_point(self) -> None:
        calls = 0

        def objective(x: np.ndarray) -> float:
            nonlocal calls
            calls += 1
            return float(x @ x)

        result = reference_minimize(
            objective,
            np.array([2.0, -1.0]),
            options={"maxfev": 17, "trace": "off"},
        )
        self.assertEqual(calls, result.nfev)
        self.assertEqual(result.nfev, 17)
        self.assertEqual(result.ledger_length, 17)

    def test_failed_objective_call_consumes_budget(self) -> None:
        calls = 0

        def objective(x: np.ndarray) -> float:
            nonlocal calls
            calls += 1
            if calls > 1:
                raise RuntimeError("synthetic failure")
            return float(x @ x)

        result = reference_minimize(
            objective,
            np.array([1.0, 1.0]),
            options={"maxfev": 5, "invalid_eval_limit": 3, "trace": "off"},
        )
        self.assertEqual(calls, result.nfev)
        self.assertEqual(result.status, 4)
        self.assertEqual(result.ledger_length, result.nfev)

    def test_sporadic_failures_do_not_end_a_run_by_default(self) -> None:
        # One call in six fails: with a fixed default of ten invalid calls
        # the run ended at about sixty evaluations whatever the budget.
        from tests.reference_controllers import reference_solve

        calls = 0

        def objective(x: np.ndarray) -> float:
            nonlocal calls
            calls += 1
            if calls % 6 == 0:
                return float("nan")
            return float(x @ x) + 1.0

        result = reference_solve(objective, np.array([1.0, -0.5]), {"maxfev": 120, "seed": 0})
        self.assertEqual(result.status, 1)
        self.assertEqual(result.nfev, 120)

    def test_an_objective_that_mostly_fails_still_ends_at_half_the_budget(self) -> None:
        from nexteval.options import SolverOptions

        self.assertEqual(SolverOptions(maxfev=120).invalid_limit(), 60)
        self.assertEqual(SolverOptions(maxfev=8).invalid_limit(), 10)
        self.assertEqual(SolverOptions(maxfev=120, invalid_eval_limit=3).invalid_limit(), 3)
        calls = 0

        def objective(x: np.ndarray) -> float:
            nonlocal calls
            calls += 1
            if calls > 1:
                raise RuntimeError("synthetic failure")
            return float(x @ x)

        from tests.reference_controllers import reference_solve

        result = reference_solve(objective, np.array([1.0, 1.0]), {"maxfev": 60, "seed": 0})
        self.assertEqual(result.status, 4)
        self.assertEqual(result.nfev, 31)

if __name__ == "__main__":
    unittest.main()
