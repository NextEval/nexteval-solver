"""Minimum-Frobenius-norm models, Lagrange polynomials, line search, structure."""
from __future__ import annotations

import unittest

import numpy as np

from nexteval.numerics.linesearch import LineSearch
from nexteval.numerics.mfn import MFNSystem, poisedness_over_ball
from nexteval.numerics.structure import quadratic_consistency


def _quadratic(n: int, seed: int):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n))
    hessian = a @ a.T + np.eye(n)
    gradient = rng.normal(size=n)

    def f(x):
        x = np.asarray(x, dtype=float)
        return 3.0 + gradient @ x + 0.5 * x @ hessian @ x

    return f, gradient, hessian, rng


class MFNTests(unittest.TestCase):
    def test_interpolates_exactly_when_underdetermined(self) -> None:
        f, _, _, rng = _quadratic(4, 0)
        center = rng.normal(size=4)
        points = [center] + [center + 0.5 * rng.normal(size=4) for _ in range(8)]
        system = MFNSystem(points, center, 0.5)
        model, report = system.fit([f(p) for p in points])
        self.assertTrue(report.usable)
        self.assertLess(report.residual_rmse, 1e-9)
        for point in points:
            self.assertAlmostEqual(model.value(point), f(point), places=8)

    def test_determined_set_recovers_the_true_quadratic(self) -> None:
        f, gradient, hessian, rng = _quadratic(3, 1)
        center = rng.normal(size=3)
        points = [center] + [center + 0.7 * rng.normal(size=3) for _ in range(9)]
        model, report = MFNSystem(points, center, 0.7).fit([f(p) for p in points])
        self.assertTrue(report.usable)
        np.testing.assert_allclose(model.hessian, hessian, atol=1e-8)
        np.testing.assert_allclose(model.gradient, gradient + hessian @ center, atol=1e-8)

    def test_carried_hessian_accumulates_curvature(self) -> None:
        f, _, hessian, rng = _quadratic(4, 2)
        center = rng.normal(size=4)
        carried = None
        errors = []
        for _ in range(8):
            points = [center] + [center + 0.5 * rng.normal(size=4) for _ in range(8)]
            model, _ = MFNSystem(points, center, 0.5).fit([f(p) for p in points], hessian_prev=carried)
            carried = model.hessian
            errors.append(float(np.linalg.norm(carried - hessian)))
        self.assertLess(errors[-1], 0.5 * errors[0])

    def test_lagrange_polynomials_are_a_dual_basis(self) -> None:
        rng = np.random.default_rng(3)
        center = np.zeros(3)
        points = [center] + [rng.normal(size=3) for _ in range(6)]
        system = MFNSystem(points, center, 1.0)
        values = system.lagrange_values_many(np.array(points))
        np.testing.assert_allclose(values, np.eye(7), atol=1e-9)

    def test_degenerate_set_is_reported_unusable(self) -> None:
        center = np.zeros(3)
        points = [center, np.array([1.0, 0.0, 0.0]), np.array([2.0, 0.0, 0.0])]
        model, report = MFNSystem(points, center, 1.0).fit([0.0, 1.0, 4.0])
        self.assertFalse(report.usable)
        self.assertFalse(report.determined_affine)

    def test_poisedness_estimate_never_names_the_protected_point(self) -> None:
        rng = np.random.default_rng(4)
        center = np.zeros(2)
        points = [center] + [rng.normal(size=2) for _ in range(4)]
        system = MFNSystem(points, center, 1.0)
        estimate, worst, maximiser = poisedness_over_ball(system, center, 1.0, rng, protected=[0])
        self.assertGreaterEqual(estimate, 1.0 - 1e-9)
        self.assertNotEqual(worst, 0)
        self.assertAlmostEqual(float(np.linalg.norm(maximiser - center)), 1.0, places=6)


class LineSearchTests(unittest.TestCase):
    def _drive(self, f, initial=0.5, cap=10):
        search = LineSearch(initial_step=initial, max_step=64.0, min_step=1e-4)
        search.observe(0.0, f(0.0))
        used = 0
        while used < cap:
            t = search.propose()
            if t is None:
                break
            search.observe(t, f(t))
            used += 1
        return search, used

    def test_finds_a_forward_minimum(self) -> None:
        search, used = self._drive(lambda t: (t - 3.3) ** 2 + 1.0)
        self.assertAlmostEqual(search.best()[0], 3.3, places=4)
        self.assertLessEqual(used, 10)

    def test_tries_the_other_side_when_the_first_step_fails(self) -> None:
        search, _ = self._drive(lambda t: (t + 1.7) ** 2 + 1.0)
        self.assertAlmostEqual(search.best()[0], -1.7, places=4)

    def test_stops_when_no_descent_exists(self) -> None:
        search, used = self._drive(lambda t: t * t)
        self.assertEqual(search.best()[0], 0.0)
        self.assertIsNotNone(search.stop_reason)
        self.assertLessEqual(used, 3)


class StructureTests(unittest.TestCase):
    def test_true_quadratic_is_consistent_with_an_exact_newton_point(self) -> None:
        f, gradient, hessian, rng = _quadratic(3, 5)
        points = [rng.normal(size=3) for _ in range(14)]
        analysis = quadratic_consistency(points, [f(p) for p in points], points[0], 0.5)
        self.assertTrue(analysis.checked)
        self.assertTrue(analysis.consistent)
        self.assertTrue(analysis.positive_definite)
        np.testing.assert_allclose(analysis.newton_point, -np.linalg.solve(hessian, gradient), atol=1e-8)

    def test_non_quadratic_is_not_consistent(self) -> None:
        f, _, _, rng = _quadratic(3, 6)
        points = [rng.normal(size=3) for _ in range(14)]
        values = [f(p) + 0.05 * np.sin(4.0 * p[0]) for p in points]
        analysis = quadratic_consistency(points, values, points[0], 0.5)
        self.assertTrue(analysis.checked)
        self.assertFalse(analysis.consistent)

    def test_too_few_points_is_reported_not_guessed(self) -> None:
        rng = np.random.default_rng(7)
        points = [rng.normal(size=3) for _ in range(5)]
        analysis = quadratic_consistency(points, [0.0] * 5, points[0], 1.0)
        self.assertFalse(analysis.checked)
        self.assertIsNone(analysis.newton_point)


if __name__ == "__main__":
    unittest.main()
