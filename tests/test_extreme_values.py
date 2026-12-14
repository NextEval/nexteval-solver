"""Extreme-dynamic-range hygiene of the trust-region campaign.

A value that deviates from the set's best by many orders (a step onto an
exponential wall, a barrier, a steep penalty) must not enter the interpolation
set like any other point: the determined quadratic would then describe only the
excursion, every recovery would cost a dozen evaluations, and deterministic repair
directions could live-lock on cached points. These tests pin the three
containment rules (guarded placement, extreme-first eviction, carried-Hessian
guard), the fresh-placement invariant, the resolution ride, and — just as
important — that none of it fires on tame objectives.

Offline and deterministic; no provider, no network.
"""
from __future__ import annotations

import json
import pathlib
import types
import unittest

import numpy as np

from nexteval.engine.methods import (
    EXTREME_DEVIATION_FACTOR,
    MethodContext,
    TrustRegionMethod,
    _extreme_mask,
    _robust_deviation_scale,
)
from nexteval.numerics.model import PolynomialModel, readonly
from tests.reference_controllers import reference_solve


def _campaign_events(result) -> list[dict]:
    path = pathlib.Path(result.trace_path) / "events.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [e["payload"] for e in events if e.get("type") == "campaign"]


def _wall_objective(n: int = 2, k: float = 20.0):
    """Generic exp-wall beside a nearly flat quadratic valley (strictly convex)."""

    def f(x):
        x = np.asarray(x, dtype=float)
        wall = float(np.exp(k * x[0]) - x[0])
        pin = 1e-4 * float(np.sum((x - 3.0) ** 2))
        return wall + pin

    # Minimiser: coordinates 2..n at 3; x0 solves k e^{k t} = 1 + 2e-4 (3 - t).
    t = -np.log(k) / k
    for _ in range(60):
        g = k * np.exp(k * t) - 1.0 - 2e-4 * (3.0 - t)
        h = k * k * np.exp(k * t) + 2e-4
        t -= g / h
    x_star = np.full(n, 3.0)
    x_star[0] = t
    x0 = np.zeros(n)
    return f, x0, f(x_star)


class RobustScale(unittest.TestCase):
    def test_tame_sets_have_no_extreme_points(self):
        # A determined quadratic over a spree trail: distances spanning three
        # decades give deviation ratios ~ (distance ratio)^2, still far below
        # the extreme threshold.
        distances = np.logspace(-3, 0.5, 7)
        values = 1.0 + distances**2
        self.assertFalse(_extreme_mask(values).any())

    def test_wall_value_is_extreme(self):
        values = np.array([1.0949, 1.0950, 1.0952, 1.0961, 1.888, 3.2e13])
        mask = _extreme_mask(values)
        self.assertTrue(mask[-1])
        self.assertEqual(int(mask.sum()), 1)

    def test_degenerate_inputs(self):
        self.assertEqual(_robust_deviation_scale(np.array([1.0])), 0.0)
        self.assertEqual(_robust_deviation_scale(np.array([2.0, 2.0, 2.0])), 0.0)
        self.assertFalse(_extreme_mask(np.array([5.0, 5.0])).any())


def _bare_method(dimension: int = 2, rho: float = 1e-3) -> TrustRegionMethod:
    method = TrustRegionMethod.__new__(TrustRegionMethod)
    method.params = {}
    method.context = MethodContext(
        dimension=dimension, rhoend=1e-12, initial_radius=1.0,
        max_step_multiplier=100.0, rng=np.random.default_rng(0),
    )
    method.rho = rho
    method.guarded_placements = 0
    method._last_model = None
    method.h_prev = None
    return method


def _screaming_model(center: np.ndarray, f_best: float, curvature: float) -> PolynomialModel:
    n = len(center)
    return PolynomialModel(
        center=readonly(np.asarray(center, dtype=float)),
        constant=float(f_best),
        gradient=readonly(np.zeros(n)),
        hessian=readonly(np.eye(n) * curvature),
        model_class="quadratic",
    )


class GuardedPlacement(unittest.TestCase):
    def test_no_model_leaves_placement_alone(self):
        method = _bare_method()
        center = np.zeros(2)
        point = np.array([1.0, 0.0])
        placed, note = method._guard_placement(center, point, np.array([1.0, 1.1, 1.2]))
        np.testing.assert_array_equal(placed, point)
        self.assertIsNone(note)
        self.assertEqual(method.guarded_placements, 0)

    def test_sane_prediction_leaves_placement_alone(self):
        method = _bare_method()
        center = np.zeros(2)
        method._last_model = _screaming_model(center, 1.0, curvature=1.0)
        point = np.array([1.0, 0.0])
        placed, note = method._guard_placement(center, point, np.array([1.0, 1.1, 1.2]))
        np.testing.assert_array_equal(placed, point)
        self.assertIsNone(note)

    def test_extreme_prediction_shrinks_along_direction(self):
        method = _bare_method()
        center = np.zeros(2)
        # Curvature 1e13 over a set whose spread is 0.1: predictions at radius
        # 1 exceed best + 1e6 * spread by orders; the placement must come in.
        method._last_model = _screaming_model(center, 1.0, curvature=1e13)
        point = np.array([1.0, 0.0])
        values = np.array([1.0, 1.05, 1.1])
        placed, note = method._guard_placement(center, point, values)
        self.assertTrue(note and note.get("placement_guarded"))
        radius = float(np.linalg.norm(placed))
        self.assertLess(radius, 0.05)
        self.assertGreaterEqual(radius, method.rho * (1.0 - 1e-12))
        # Direction preserved.
        self.assertAlmostEqual(float(placed[1]), 0.0)
        self.assertGreater(float(placed[0]), 0.0)
        self.assertEqual(method.guarded_placements, 1)

    def test_carried_hessian_serves_when_no_model_exists(self):
        method = _bare_method()
        center = np.zeros(2)
        method.h_prev = np.eye(2) * 1e13
        placed, note = method._guard_placement(
            center, np.array([0.0, 1.0]), np.array([1.0, 1.05, 1.1]))
        self.assertTrue(note and note.get("placement_guarded"))
        self.assertLess(float(np.linalg.norm(placed)), 0.05)


class FreshPlacement(unittest.TestCase):
    def _snapshot(self, points: list[np.ndarray]):
        views = [types.SimpleNamespace(eval_id=i, x=np.asarray(p, dtype=float),
                                       value=1.0 + i, valid=True)
                 for i, p in enumerate(points)]
        history = types.SimpleNamespace(valid=lambda unique=True: list(views),
                                        records=lambda: tuple(views))
        return types.SimpleNamespace(history=history)

    def test_duplicate_moves_along_direction(self):
        method = _bare_method()
        center = np.zeros(2)
        proposal = np.array([1.0, 0.0])
        snapshot = self._snapshot([np.zeros(2), proposal])
        placed = method._fresh_placement(snapshot, center, proposal, np.array([1.0, 1.1]))
        self.assertIsNotNone(placed)
        point, note = placed
        self.assertTrue(note.get("placement_deduplicated"))
        np.testing.assert_allclose(point, [0.5, 0.0])

    def test_fresh_point_passes_through(self):
        method = _bare_method()
        center = np.zeros(2)
        proposal = np.array([1.0, 0.0])
        snapshot = self._snapshot([np.zeros(2)])
        placed = method._fresh_placement(snapshot, center, proposal, np.array([1.0, 1.1]))
        point, note = placed
        np.testing.assert_array_equal(point, proposal)
        self.assertNotIn("placement_deduplicated", note)


class WallEndToEnd(unittest.TestCase):
    def test_autopilot_contains_the_wall(self):
        fun, x0, f_star = _wall_objective(2)
        f0 = fun(x0)
        result = reference_solve(fun, x0, {"maxfev": 100, "rhoend": 1e-12,
                                 "rhoend_restarts": 3, "max_evals_per_method_call": 40,
                                 "seed": 0, "trace": "trajectory"})
        gap = (result.fun - f_star) / (f0 - f_star)
        # The pre-round kernel stalled near 1e-7 on wall objectives and lost
        # a dozen evaluations per wall excursion; containment must at least
        # keep the endgame running. Loose bound on purpose: this pins
        # "the wall does not defeat the campaign", not a benchmark score.
        self.assertLess(gap, 1e-6)
        campaigns = [c for c in _campaign_events(result) if c["kind"] == "run_trust_region"]
        self.assertTrue(campaigns)
        # No astronomic value may survive in a fit: every recorded model step
        # whose set contained the wall either evicted it or never absorbed it.
        summaries = [c.get("summary") or {} for c in campaigns]
        self.assertTrue(any(s.get("extreme_evictions", 0) > 0 or
                            s.get("guarded_placements", 0) > 0 for s in summaries))
        for c in campaigns:
            self.assertNotEqual(c.get("stop_reason"), "no_progress",
                                "a campaign live-locked on cached points")

    def test_summary_reports_counters(self):
        fun, x0, f_star = _wall_objective(2)
        result = reference_solve(fun, x0, {"maxfev": 60, "rhoend": 1e-12,
                                 "seed": 0, "trace": "trajectory"})
        for c in _campaign_events(result):
            if c["kind"] != "run_trust_region":
                continue
            summary = c.get("summary") or {}
            self.assertIn("guarded_placements", summary)
            self.assertIn("extreme_evictions", summary)


class TameNoOp(unittest.TestCase):

    def test_rosenbrock_never_triggers_containment(self):
        def fun(x):
            x = np.asarray(x, dtype=float)
            return float(100.0 * (x[1] - x[0] ** 2) ** 2 + (1.0 - x[0]) ** 2)

        result = reference_solve(fun, np.array([-1.2, 1.0]),
                       {"maxfev": 80, "rhoend": 1e-12,
                        "rhoend_restarts": 3, "seed": 0, "trace": "trajectory"})
        for c in _campaign_events(result):
            if c["kind"] != "run_trust_region":
                continue
            summary = c.get("summary") or {}
            self.assertEqual(summary.get("guarded_placements", 0), 0)
            self.assertEqual(summary.get("extreme_evictions", 0), 0)


class SituationLandscape(unittest.TestCase):
    def test_extreme_threshold_is_stable(self):
        # The manual and the situation block quote this constant; a change
        # must be a deliberate, documented decision.
        self.assertEqual(EXTREME_DEVIATION_FACTOR, 1e6)


if __name__ == "__main__":
    unittest.main()
