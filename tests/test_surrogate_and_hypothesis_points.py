"""The global polynomial surrogate campaign, explicit hypothesis points and
their radius hold. Offline and deterministic."""
from __future__ import annotations

import pathlib
import unittest

import numpy as np

from nexteval.engine.episode import DFOTaskEnvironment
from nexteval.numerics.surrogate import (
    fit_global_surrogate,
    minimum_points,
    monomial_powers,
    surrogate_candidates,
)
from nexteval.options import SolverOptions
from nexteval.tools.registry import resolve_toolset

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _rosenbrock(x):
    x = np.asarray(x, dtype=float)
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2))


def _bowl(x):
    x = np.asarray(x, dtype=float)
    return float((x[0] - 1.0) ** 2 + 3.0 * (x[1] + 0.5) ** 2 + (x[2] - 2.0) ** 2)


def _environment(fun, x0, *, toolset="nexteval.toolset/1", maxfev=120):
    env = DFOTaskEnvironment(fun, np.asarray(x0, dtype=float),
                             options=SolverOptions.from_mapping(
                                 {"maxfev": maxfev, "seed": 3, "trace": "off",
                                  "objective_noise": "unknown"}),
                             registry=resolve_toolset(toolset), toolset_source=toolset)
    env.initialize()
    return env


class SurrogateNumerics(unittest.TestCase):
    def test_monomial_counts_follow_the_binomial_formula(self):
        self.assertEqual(monomial_powers(3, 2).shape, (9, 3))
        self.assertEqual(monomial_powers(2, 4).shape, (14, 2))
        self.assertTrue(np.all(monomial_powers(4, 3).sum(axis=1) >= 1))

    def test_a_quadratic_is_recovered_and_its_minimiser_proposed(self):
        rng = np.random.default_rng(0)
        points = rng.uniform(-2.0, 3.0, size=(40, 3))
        values = np.array([_bowl(x) for x in points])
        model = fit_global_surrogate(points, values, np.random.default_rng(1))
        self.assertIsNotNone(model)
        self.assertLess(model.holdout_rmse, 1e-8)
        best = points[int(np.argmin(values))]
        candidates = surrogate_candidates(model, points, points, best, count=2, starts=10,
                                          rng=np.random.default_rng(2), step_limit=100.0)
        np.testing.assert_allclose(candidates[0][0], [1.0, -0.5, 2.0], atol=1e-6)
        self.assertAlmostEqual(candidates[0][1], 0.0, places=8)

    def test_too_few_points_support_no_fit(self):
        points = np.random.default_rng(0).normal(size=(minimum_points(3) - 1, 3))
        self.assertIsNone(fit_global_surrogate(points, np.ones(len(points)),
                                               np.random.default_rng(0)))

    def test_evaluated_and_distant_minimisers_are_never_proposed(self):
        rng = np.random.default_rng(0)
        points = rng.uniform(-2.0, 3.0, size=(40, 3))
        values = np.array([_bowl(x) for x in points])
        model = fit_global_surrogate(points, values, np.random.default_rng(1))
        evaluated = np.vstack([points, [[1.0, -0.5, 2.0]]])
        best = points[int(np.argmin(values))]
        for x, _ in surrogate_candidates(model, points, evaluated, best, count=3, starts=10,
                                         rng=np.random.default_rng(2), step_limit=100.0):
            self.assertGreater(np.min(np.linalg.norm(evaluated - x, axis=1)), 1e-12)
        far = surrogate_candidates(model, points, points, np.array([30.0, 30.0, 30.0]),
                                   count=3, starts=10, rng=np.random.default_rng(2),
                                   step_limit=1.0)
        self.assertEqual(far, [])


class GlobalSurrogateCampaign(unittest.TestCase):
    def test_a_thin_sample_is_refused_at_no_cost(self):
        env = _environment(_bowl, np.zeros(3))
        before = env._state.budget.nfev
        out = env.call_tool("run_global_surrogate", {})
        self.assertFalse(out["ok"])
        self.assertEqual(out["rejection_category"], "precondition")
        self.assertIn("distinct valid points", out["error"])
        self.assertEqual(env._state.budget.nfev, before)

    def test_a_fit_that_does_not_predict_is_refused_at_no_cost(self):
        rng = np.random.default_rng(5)

        def rugged(x):
            return float(np.sum(np.asarray(x) ** 2) + np.sin(40.0 * np.sum(x)) + rng.normal())

        env = _environment(rugged, np.zeros(3))
        env.call_tool("run_trust_region", {"max_evaluations": 40})
        before = env._state.budget.nfev
        out = env.call_tool("run_global_surrogate", {})
        self.assertFalse(out["ok"])
        self.assertEqual(out["rejection_category"], "precondition")
        self.assertIn("does not predict held-out values", out["error"])
        self.assertEqual(env._state.budget.nfev, before)

    def test_a_quartic_minimum_is_found_and_the_radius_is_held(self):
        env = _environment(_rosenbrock, np.array([-1.2, 1.0]), maxfev=200)
        env.call_tool("run_trust_region", {"max_evaluations": 30})
        radius = env._state.radius
        f_before = env._best_value()
        out = env.call_tool("run_global_surrogate", {"max_evaluations": 3})
        self.assertTrue(out["ok"], out)
        self.assertLessEqual(out["evaluations"], 3)
        self.assertLess(out["f_best_after"], min(f_before, 1e-10))
        self.assertEqual(env._state.radius, radius)
        self.assertTrue(all(step["radius_reason"] == "method_hold" for step in out["steps"]))
        summary = out["summary"]
        self.assertEqual(summary["degree"], 4)
        self.assertEqual(summary["tested"], out["evaluations"])
        self.assertIn("global_surrogate", env._book.view())


class ExplicitPoints(unittest.TestCase):
    def test_points_are_evaluated_in_order_and_the_radius_is_held(self):
        env = _environment(_bowl, np.zeros(3))
        env.call_tool("run_trust_region", {"max_evaluations": 10})
        radius = env._state.radius
        out = env.call_tool("execute_action", {
            "tool": "explicit_points",
            "parameters": {"point": [1.0, -0.5, 2.0], "point_2": [0.5, 0.5, 0.5]},
            "purpose": "explore", "rationale": "test"})
        self.assertTrue(out["ok"], out)
        self.assertEqual([item["x"] for item in out["evaluations"]],
                         [[1.0, -0.5, 2.0], [0.5, 0.5, 0.5]])
        self.assertEqual(out["f_best"], 0.0)
        self.assertEqual(out["search_scale"]["reason"], "hypothesis_hold")
        self.assertEqual(env._state.radius, radius)

    def test_a_wrong_length_rejects_the_batch_at_no_cost(self):
        env = _environment(_bowl, np.zeros(3))
        before = env._state.budget.nfev
        out = env.call_tool("execute_action", {
            "tool": "explicit_points",
            "parameters": {"point": [1.0, -0.5, 2.0], "point_2": [0.5, 0.5]},
            "purpose": "explore", "rationale": "test"})
        self.assertFalse(out["ok"])
        self.assertEqual(env._state.budget.nfev, before)

if __name__ == "__main__":
    unittest.main()
