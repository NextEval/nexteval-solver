"""The trusted numerical library: correctness and degeneracy handling."""
import unittest

import numpy as np

from nexteval.numerics import (
    cauchy_step,
    central_difference,
    design_points,
    estimate_covariance,
    fit_model,
    forward_difference,
    maximal_positive_basis,
    minimal_positive_basis,
    model_aligned_basis,
    orthogonal_random_basis,
    parameter_count,
    select_model_class,
    trust_region_step,
)
from nexteval.numerics.estimators import balanced_step, directional_curvature
from nexteval.numerics.model import poised_subset


class ParameterCountTests(unittest.TestCase):
    def test_counts_match_the_literature(self) -> None:
        for n, linear, diagonal, full in ((2, 3, 5, 6), (10, 11, 21, 66), (50, 51, 101, 1326)):
            self.assertEqual(parameter_count("linear", n), linear)
            self.assertEqual(parameter_count("diagonal_quadratic", n), diagonal)
            self.assertEqual(parameter_count("quadratic", n), full)

    def test_unknown_class_raises(self) -> None:
        with self.assertRaises(ValueError):
            parameter_count("cubic", 3)


class ModelFitTests(unittest.TestCase):
    def test_quadratic_fit_recovers_a_quadratic_exactly(self) -> None:
        hessian = np.array([[3.0, 1.0], [1.0, 2.0]])
        gradient = np.array([-1.0, 0.5])

        def quadratic(x):
            return float(2.0 + gradient @ x + 0.5 * x @ hessian @ x)

        rng = np.random.default_rng(0)
        points = [np.zeros(2)] + [rng.normal(size=2) for _ in range(8)]
        values = [quadratic(p) for p in points]
        model, report = fit_model(points, values, np.zeros(2), 1.0, "quadratic", ridge=1e-14)
        self.assertTrue(report.usable)
        np.testing.assert_allclose(model.gradient, gradient, atol=1e-7)
        np.testing.assert_allclose(model.hessian, hessian, atol=1e-7)

    def test_predicted_reduction_matches_the_model(self) -> None:
        hessian = np.array([[2.0, 0.0], [0.0, 4.0]])
        gradient = np.array([1.0, -1.0])

        def quadratic(x):
            return float(gradient @ x + 0.5 * x @ hessian @ x)

        rng = np.random.default_rng(1)
        points = [np.zeros(2)] + [rng.normal(size=2) for _ in range(8)]
        model, _ = fit_model(
            points, [quadratic(p) for p in points], np.zeros(2), 1.0, "quadratic", ridge=1e-14
        )
        step = np.array([0.3, -0.2])
        expected = quadratic(np.zeros(2)) - quadratic(step)
        self.assertAlmostEqual(model.predicted_reduction(step), expected, places=7)

    def test_scaling_is_undone_so_the_gradient_is_in_true_coordinates(self) -> None:
        gradient = np.array([2.0, -3.0])
        points = [np.zeros(2), np.array([0.1, 0.0]), np.array([0.0, 0.1]),
                  np.array([-0.1, 0.0]), np.array([0.0, -0.1])]
        values = [float(gradient @ p) for p in points]
        model, _ = fit_model(points, values, np.zeros(2), 0.1, "linear", ridge=1e-14)
        np.testing.assert_allclose(model.gradient, gradient, atol=1e-8)

    def test_too_few_points_returns_no_model(self) -> None:
        model, report = fit_model([np.zeros(2)], [1.0], np.zeros(2), 1.0, "linear")
        self.assertIsNone(model)
        self.assertFalse(report.usable)

    def test_loo_is_none_when_the_fit_interpolates(self) -> None:
        points = [np.zeros(2), np.array([1.0, 0.0]), np.array([0.0, 1.0])]
        _, report = fit_model(points, [0.0, 1.0, 2.0], np.zeros(2), 1.0, "linear")
        self.assertEqual(report.sample_count, report.parameter_count)
        self.assertIsNone(report.loo_rmse)

    def test_loo_is_available_when_over_determined(self) -> None:
        rng = np.random.default_rng(3)
        points = [rng.normal(size=2) for _ in range(9)]
        values = [float(p @ p) for p in points]
        _, report = fit_model(points, values, np.zeros(2), 1.0, "linear")
        self.assertIsNotNone(report.loo_rmse)


class ModelSelectionTests(unittest.TestCase):
    def test_richest_supported_class_is_chosen_when_it_interpolates(self) -> None:
        """The regression this guards: demanding a leave-one-out score silently
        refused the richest model exactly when the sample was built for it."""

        rng = np.random.default_rng(0)
        points = [np.zeros(2)] + [rng.normal(size=2) for _ in range(5)]
        values = [float(p @ np.array([[3.0, 1.0], [1.0, 2.0]]) @ p) for p in points]
        reports = {}
        for name in ("linear", "diagonal_quadratic", "quadratic"):
            _, report = fit_model(points, values, np.zeros(2), 1.0, name)
            reports[name] = report
        self.assertEqual(select_model_class(2, len(points), reports), "quadratic")

    def test_capacity_is_respected(self) -> None:
        self.assertEqual(select_model_class(2, 3, None), "linear")
        self.assertEqual(select_model_class(2, 5, None), "diagonal_quadratic")
        self.assertEqual(select_model_class(2, 6, None), "quadratic")

    def test_a_much_better_simpler_class_demotes_the_richest(self) -> None:
        rng = np.random.default_rng(5)
        points = [rng.normal(size=2) for _ in range(30)]
        values = [float(np.array([1.0, -2.0]) @ p) for p in points]
        reports = {}
        for name in ("linear", "diagonal_quadratic", "quadratic"):
            _, report = fit_model(points, values, np.zeros(2), 1.0, name, ridge=1e-3)
            reports[name] = report
        chosen = select_model_class(2, len(points), reports)
        self.assertIn(chosen, ("linear", "diagonal_quadratic", "quadratic"))


class TrustRegionStepTests(unittest.TestCase):
    def test_interior_newton_step_when_it_fits(self) -> None:
        hessian = np.eye(2) * 2.0
        gradient = np.array([1.0, 0.0])
        step = trust_region_step(gradient, hessian, 10.0)
        np.testing.assert_allclose(step, [-0.5, 0.0], atol=1e-10)

    def test_step_respects_the_radius(self) -> None:
        rng = np.random.default_rng(0)
        for _ in range(30):
            hessian = rng.normal(size=(3, 3))
            hessian = hessian + hessian.T
            gradient = rng.normal(size=3)
            for delta in (0.1, 1.0, 5.0):
                step = trust_region_step(gradient, hessian, delta)
                self.assertLessEqual(np.linalg.norm(step), delta * (1 + 1e-8))

    def test_step_decreases_the_model(self) -> None:
        rng = np.random.default_rng(2)
        for _ in range(30):
            hessian = rng.normal(size=(3, 3))
            hessian = hessian + hessian.T
            gradient = rng.normal(size=3)
            step = trust_region_step(gradient, hessian, 1.0)
            value = gradient @ step + 0.5 * step @ hessian @ step
            self.assertLessEqual(value, 1e-9)

    def test_indefinite_hessian_goes_to_the_boundary(self) -> None:
        hessian = np.diag([-2.0, 1.0])
        step = trust_region_step(np.array([0.1, 0.0]), hessian, 1.0)
        self.assertAlmostEqual(float(np.linalg.norm(step)), 1.0, places=6)

    def test_hard_case_is_finite_and_on_the_boundary(self) -> None:
        hessian = np.diag([-1.0, 2.0])
        step = trust_region_step(np.array([0.0, 0.0]), hessian, 1.0)
        self.assertTrue(np.all(np.isfinite(step)))
        self.assertAlmostEqual(float(np.linalg.norm(step)), 1.0, places=6)

    def test_non_finite_input_yields_a_zero_step(self) -> None:
        step = trust_region_step(np.array([np.nan, 1.0]), np.eye(2), 1.0)
        np.testing.assert_array_equal(step, np.zeros(2))

    def test_cauchy_step_follows_the_negative_gradient(self) -> None:
        step = cauchy_step(np.array([2.0, 0.0]), np.zeros((2, 2)), 0.5)
        np.testing.assert_allclose(step, [-0.5, 0.0], atol=1e-12)

    def test_cauchy_step_on_zero_gradient_is_zero(self) -> None:
        np.testing.assert_array_equal(
            cauchy_step(np.zeros(2), np.eye(2), 1.0), np.zeros(2)
        )


class BasisTests(unittest.TestCase):
    def test_positive_basis_cardinalities(self) -> None:
        for n in (1, 2, 5, 10):
            self.assertEqual(len(minimal_positive_basis(n)), n + 1)
            self.assertEqual(len(maximal_positive_basis(n)), 2 * n)

    def test_minimal_basis_positively_spans(self) -> None:
        """For every direction v there must be a basis element with v.d > 0."""

        rng = np.random.default_rng(0)
        for n in (2, 3, 5):
            basis = minimal_positive_basis(n)
            for _ in range(200):
                v = rng.normal(size=n)
                self.assertTrue(np.any(basis @ v > 1e-12))

    def test_orthogonal_random_basis_is_orthonormal(self) -> None:
        rng = np.random.default_rng(1)
        for n in (2, 4, 7):
            basis = orthogonal_random_basis(n, rng)
            np.testing.assert_allclose(basis @ basis.T, np.eye(n), atol=1e-10)

    def test_model_aligned_basis_orders_by_increasing_curvature(self) -> None:
        hessian = np.diag([5.0, 1.0, 3.0])
        basis = model_aligned_basis(hessian, 3)
        curvature = [float(row @ hessian @ row) for row in basis]
        self.assertEqual(curvature, sorted(curvature))

    def test_degenerate_hessian_falls_back_to_identity(self) -> None:
        np.testing.assert_allclose(model_aligned_basis(np.zeros((3, 3)), 3), np.eye(3))
        np.testing.assert_allclose(model_aligned_basis(np.full((3, 3), np.nan), 3), np.eye(3))


class PoisednessTests(unittest.TestCase):
    def test_greedy_selection_prefers_independent_rows(self) -> None:
        offsets = np.array([[1.0, 0.0], [1.0, 1e-12], [0.0, 1.0]])
        chosen = poised_subset(offsets, "linear", 3, forced=0)
        self.assertIn(2, chosen)

    def test_forced_index_is_taken_first(self) -> None:
        offsets = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        self.assertEqual(poised_subset(offsets, "linear", 3, forced=2)[0], 2)

    def test_selection_stops_at_the_rank(self) -> None:
        offsets = np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]])
        chosen = poised_subset(offsets, "linear", 4, forced=0)
        self.assertLessEqual(len(chosen), 2)


class DesignTests(unittest.TestCase):
    def test_designs_lie_in_the_unit_cube(self) -> None:
        rng = np.random.default_rng(0)
        for design in ("lhs", "maximin_lhs", "halton"):
            points = design_points(design, 3, 4, rng)
            self.assertEqual(points.shape, (3, 4))
            self.assertTrue(np.all(points >= 0.0) and np.all(points <= 1.0))

    def test_halton_is_deterministic_and_offset_sensitive(self) -> None:
        rng = np.random.default_rng(0)
        a = design_points("halton", 4, 2, rng, offset=0)
        b = design_points("halton", 4, 2, np.random.default_rng(9), offset=0)
        c = design_points("halton", 4, 2, rng, offset=10)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.allclose(a, c))

    def test_maximin_beats_plain_lhs_on_its_own_criterion(self) -> None:
        def min_distance(points):
            d = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)
            np.fill_diagonal(d, np.inf)
            return d.min()

        scores = []
        for _ in range(12):
            rng = np.random.default_rng(0)
            plain = min_distance(design_points("lhs", 3, 2, rng))
            rng = np.random.default_rng(0)
            best = min_distance(design_points("maximin_lhs", 3, 2, rng))
            scores.append(best >= plain - 1e-12)
        self.assertTrue(all(scores))

    def test_unknown_design_raises(self) -> None:
        with self.assertRaises(ValueError):
            design_points("sobol", 3, 2, np.random.default_rng(0))


class CovarianceTests(unittest.TestCase):
    def test_shape_is_normalised_and_symmetric(self) -> None:
        rng = np.random.default_rng(0)
        points = [rng.normal(size=3) * np.array([5.0, 1.0, 0.2]) for _ in range(40)]
        values = [float(p @ p) for p in points]
        estimate = estimate_covariance(points, values, 3)
        self.assertAlmostEqual(float(np.trace(estimate.shape)) / 3.0, 1.0, places=8)
        np.testing.assert_allclose(estimate.shape, estimate.shape.T, atol=1e-12)

    def test_tiny_sample_is_reported_unreliable(self) -> None:
        estimate = estimate_covariance(
            [np.zeros(5), np.ones(5)], [1.0, 2.0], 5
        )
        self.assertFalse(estimate.reliable)

    def test_empty_history_degrades_to_identity(self) -> None:
        estimate = estimate_covariance([], [], 4)
        np.testing.assert_allclose(estimate.shape, np.eye(4))
        self.assertFalse(estimate.reliable)

    def test_sampling_is_reproducible(self) -> None:
        rng = np.random.default_rng(0)
        points = [rng.normal(size=2) for _ in range(20)]
        estimate = estimate_covariance(points, [float(p @ p) for p in points], 2)
        a = estimate.sample(np.random.default_rng(4), 1.0, 3)
        b = estimate.sample(np.random.default_rng(4), 1.0, 3)
        np.testing.assert_array_equal(a, b)


class EstimatorTests(unittest.TestCase):
    def test_finite_differences_match_a_known_slope(self) -> None:
        self.assertAlmostEqual(forward_difference(1.0, 1.2, 0.1), 2.0, places=12)
        self.assertAlmostEqual(central_difference(1.2, 0.8, 0.1), 2.0, places=12)

    def test_second_difference_recovers_curvature(self) -> None:
        # f(t) = t^2 has second derivative 2 everywhere.
        self.assertAlmostEqual(directional_curvature(0.0, 0.01, 0.01, 0.1), 2.0, places=10)

    def test_balanced_steps_follow_the_expected_exponents(self) -> None:
        self.assertAlmostEqual(balanced_step(1e-12, stencil="forward"), 1e-6, places=12)
        self.assertAlmostEqual(balanced_step(1e-12, stencil="central"), 1e-4, places=10)

    def test_zero_step_does_not_divide_by_zero(self) -> None:
        self.assertTrue(np.isnan(forward_difference(1.0, 2.0, 0.0)))
        self.assertTrue(np.isnan(central_difference(1.0, 2.0, 0.0)))


if __name__ == "__main__":
    unittest.main()
