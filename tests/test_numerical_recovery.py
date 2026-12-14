"""Large finite observations must not bypass numerical safety contracts."""
import unittest
from unittest.mock import patch

import numpy as np

from nexteval.numerics.mfn import MFNSystem
from nexteval.numerics.structure import quadratic_consistency
from nexteval.numerics.trust_region import cauchy_step, trust_region_step
from nexteval import minimize


class NumericalRecoveryTests(unittest.TestCase):
    def test_orthogonal_gradient_is_not_automatically_a_hard_case(self):
        for factor in (1.0, 1e155, 1e-155):
            with self.subTest(factor=factor):
                gradient = factor * np.array([0.0, 4.0])
                hessian = factor * np.diag([-1.0, 1.0])
                step = trust_region_step(gradient, hessian, 1.0)
                np.testing.assert_allclose(step, [0.0, -1.0], atol=1e-9)
                self.assertLessEqual(np.linalg.norm(step), 1.0 + 1e-12)

    def test_cauchy_step_does_not_zero_a_large_finite_gradient(self):
        step = cauchy_step(np.array([1e200, 0.0]), np.eye(2), 2.0)
        np.testing.assert_allclose(step, [-2.0, 0.0])

    def test_cauchy_step_preserves_a_small_representable_minimizer(self):
        step = cauchy_step(np.array([1., 0.]), 1e200 * np.eye(2), 2.)
        np.testing.assert_allclose(step / 1e-200, [-1., 0.])

    def test_mfn_does_not_expose_overflowed_true_coordinate_coefficients(self):
        points = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.], [-1., 0.]]) * 1e-100
        with np.errstate(over="ignore", invalid="ignore"):
            model, report = MFNSystem(points, np.zeros(2), 1e-100).fit(
                [0., 1e200, 1e200, 2e200, 1e200])
        self.assertFalse(report.usable)
        self.assertIsNone(model)

    def test_mfn_large_finite_values_have_finite_residual_and_change(self):
        points = np.array([[0., 0.], [1., 0.], [0., 1.], [-1., 0.], [0., -1.]])
        model, report = MFNSystem(points, np.zeros(2), 1.).fit(
            [0., 1e200, 2e200, 1e200, 2e200])
        self.assertTrue(report.usable)
        self.assertTrue(np.isfinite(report.residual_rmse))
        self.assertTrue(np.isfinite(report.hessian_change_frobenius))
        np.testing.assert_allclose(model.hessian / 1e200, np.diag([2., 4.]), atol=1e-12)

    def test_mfn_reserves_headroom_for_curvature_consumers(self):
        points = np.vstack([np.zeros(3), np.eye(3), -np.eye(3)]) * 1e-3
        model, report = MFNSystem(points, np.zeros(3), 1e-3).fit(
            np.zeros(7), hessian_prev=np.full((3, 3), 1.2e308))
        self.assertFalse(report.usable)
        self.assertIsNone(model)

    def test_tiny_linear_objective_still_has_a_boundary_minimizer(self):
        step = trust_region_step(np.array([1e-200, 0.]), np.zeros((2, 2)), 1.)
        np.testing.assert_allclose(step, [-1., 0.])

    def test_quadratic_consistency_rejects_unrepresentable_curvature(self):
        points = np.random.default_rng(3).normal(size=(12, 2)) * 0.01
        values = 1e307 * np.sum((points / 0.01)**2, axis=1)
        with np.errstate(all="ignore"):
            report = quadratic_consistency(points, values, np.zeros(2), 1.0)
        self.assertFalse(report.checked)
        self.assertFalse(report.consistent)
        self.assertIsNone(report.newton_point)

    def test_quadratic_analysis_eigen_failure_is_unavailable(self):
        points = np.random.default_rng(4).normal(size=(12, 2))
        with patch.object(np.linalg, "eigh", side_effect=np.linalg.LinAlgError(
                "Eigenvalues did not converge")):
            report = quadratic_consistency(points, np.sum(points**2, axis=1), np.zeros(2), 1.0)
        self.assertFalse(report.checked)
        self.assertIsNone(report.newton_point)

    def test_situation_survives_optional_linear_algebra_failures(self):
        class Reader:
            def describe(self):
                return {"harness_id": "numerical-failure-probe", "harness_version": "1"}

            def run(self, task, gateway):
                gateway.begin_turn()
                gateway.call("run_trust_region", {"max_evaluations": 12})
                self.responses = []
                for name in ("eigh", "eigvalsh", "svd"):
                    gateway.begin_turn()
                    with patch.object(np.linalg, name, side_effect=np.linalg.LinAlgError(
                            "forced numerical failure")):
                        self.responses.append(gateway.call("get_situation", {}))
                gateway.begin_turn()
                with patch.object(np.linalg, "eigh", side_effect=np.linalg.LinAlgError(
                        "forced numerical failure")):
                    self.preview = gateway.call("preview_model", {"model": "mfn_quadratic"})
                    self.quadratic_preview = gateway.call("preview_model", {"model": "auto"})
                return {}

        calls = []

        def objective(x):
            calls.append(np.array(x))
            return float(x @ x)

        reader = Reader()
        result = minimize(objective, np.array([1., 2.]), runner=reader, toolset="nexteval.toolset/1",
                          options={"maxfev": 30, "objective_noise": "none"})
        self.assertNotEqual(result.status, 9)
        self.assertEqual(len(reader.responses), 3)
        self.assertTrue(all(reply["ok"] for reply in reader.responses))
        self.assertEqual(len({reply["data"]["budget"]["used"] for reply in reader.responses}), 1)
        self.assertEqual(result.nfev, len(calls))
        self.assertEqual(result.nfev, reader.responses[-1]["data"]["budget"]["used"])
        self.assertFalse(reader.preview["ok"])
        self.assertIn("numerically unavailable", reader.preview["error"])
        self.assertTrue(reader.quadratic_preview["ok"])
        self.assertFalse(reader.quadratic_preview["newton"]["available"])
