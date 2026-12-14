"""Geometry regressions for the zero-evaluation directional observer."""

from types import SimpleNamespace
import itertools
import json
import unittest

import numpy as np

from nexteval import minimize
from nexteval.numerics.estimators import three_point_difference
from nexteval.tools.catalog_tools.observe import DirectionalEvidenceObserver, NoiseEvidenceObserver
from tests.test_objective_noise import Script
from tests.test_catalog_tools import make_catalog_snapshot


def snapshot(points, values, center, value):
    return SimpleNamespace(
        x_best=np.asarray(center, dtype=float), f_best=float(value),
        numerics=SimpleNamespace(sample=lambda: (
            np.asarray(points, dtype=float), np.asarray(values, dtype=float))),
        history=SimpleNamespace(records=lambda: []),
        model_fit=lambda _: SimpleNamespace(usable=False, model=None),
    )


class DirectionalEvidenceGeometryTests(unittest.TestCase):
    def test_unequal_opposite_distances_reproduce_quadratic(self):
        for backward in (1.0, 2.0):
            with self.subTest(backward=backward):
                state = snapshot([[0.0], [1.0], [-backward]],
                                 [0.0, 1.0, backward**2], [0.0], 0.0)
                result = DirectionalEvidenceObserver().observe(state)
                estimate = result["directions"][0]
                self.assertAlmostEqual(estimate["central_derivative"], 0.0)
                self.assertAlmostEqual(estimate["second_difference"], 2.0)

    def test_nearly_opposite_points_do_not_define_one_line(self):
        state = snapshot([[0., 0.], [1., 0.], [-2., 0.02]],
                         [0., 1., 4.0004], [0., 0.], 0.)
        result = DirectionalEvidenceObserver().observe(state)
        for entry in result["directions"]:
            self.assertNotIn("central_derivative", entry)
            self.assertNotIn("second_difference", entry)
        noise = NoiseEvidenceObserver().observe(state)
        self.assertEqual(noise["collinear_triples"], 0)
        self.assertIsNone(noise["second_difference_scale"])

    def test_nearest_opposite_sample_is_independent_of_history_order(self):
        for points in itertools.permutations([[1.], [-1.], [-3.]]):
            points = np.array([[0.], *points])
            state = snapshot(points, points[:, 0]**4, [0.], 0.)
            result = DirectionalEvidenceObserver().observe(state)
            entry = next(item for item in result["directions"] if item["direction"] == [1.])
            self.assertEqual(entry["opposite_step"], 1.)
            self.assertAlmostEqual(entry["central_derivative"], 0.)
            self.assertAlmostEqual(entry["second_difference"], 2.)

    def test_rotated_shifted_quadratic_and_nonzero_derivative(self):
        rng = np.random.default_rng(721)
        for dimension in (1, 2, 5, 13):
            unit = rng.normal(size=dimension)
            unit /= np.linalg.norm(unit)
            center = rng.normal(size=dimension)
            for hp, hm in ((1., 2.), (0.02, 0.07), (100., 0.25)):
                points = [center, center + hp*unit, center - hm*unit]
                values = [5., 5. + .25*hp + 1.5*hp**2,
                          5. - .25*hm + 1.5*hm**2]
                result = DirectionalEvidenceObserver().observe(snapshot(points, values, center, 5.))
                for entry in result["directions"]:
                    sign = 1 if np.isclose(entry["step"], hp) else -1
                    self.assertAlmostEqual(entry["central_derivative"], .25*sign, places=9)
                    self.assertAlmostEqual(entry["second_difference"], 3., places=9)

    def test_new_incumbent_rebuilds_geometry_instead_of_reusing_old_center(self):
        points = [[0.], [1.], [-2.]]
        values = [0., 1., 4.]
        at_zero = DirectionalEvidenceObserver().observe(snapshot(points, values, [0.], 0.))
        at_one = DirectionalEvidenceObserver().observe(snapshot(points, values, [1.], 1.))
        self.assertTrue(all("central_derivative" in item for item in at_zero["directions"]))
        self.assertTrue(all("central_derivative" not in item for item in at_one["directions"]))
        self.assertEqual(at_one["center"], [1.])

    def test_bad_values_and_overflow_are_not_reported_as_numeric_evidence(self):
        cases = [
            snapshot([[0.], [1.], [-2.], [3.], [np.inf]],
                     [0., 1., 4., np.nan, 1.], [0.], 0.),
            snapshot([[0.], [1.], [-2.]], [np.inf, 1., 4.], [0.], np.inf),
            snapshot([[0.], [1e-13], [-1e-13]], [0., 1e308, 1e308], [0.], 0.),
        ]
        for state in cases:
            for observer in (DirectionalEvidenceObserver(), NoiseEvidenceObserver()):
                json.dumps(observer.observe(state), allow_nan=False)
        good = DirectionalEvidenceObserver().observe(cases[0])
        self.assertEqual(len(good["directions"]), 2)
        self.assertAlmostEqual(good["directions"][0]["second_difference"], 2.)
        self.assertEqual(DirectionalEvidenceObserver().observe(cases[1])["directions"], [])

    def test_partial_stencil_costs_nothing_and_makes_no_two_sided_claim(self):
        state, _ = make_catalog_snapshot([(np.array([0.]), 0.), (np.array([1.]), 1.)], dimension=1)
        points, values = state.numerics.sample()
        before = (points.copy(), values.copy(), state.nfev, len(state.history))
        result = state.diagnostic("directional_evidence")
        self.assertEqual(len(result["directions"]), 1)
        self.assertNotIn("central_derivative", result["directions"][0])
        self.assertNotIn("second_difference", result["directions"][0])
        self.assertEqual((state.nfev, len(state.history)), before[2:])
        np.testing.assert_array_equal(points, before[0])
        np.testing.assert_array_equal(values, before[1])
        self.assertFalse(points.flags.writeable)

    def test_noise_observer_uses_unequal_spacing_without_claiming_a_noise_level(self):
        state = snapshot([[0.], [1.], [-2.]], [0., 1., 4.], [0.], 0.)
        result = NoiseEvidenceObserver().observe(state)
        self.assertEqual(result["collinear_triples"], 1)
        self.assertAlmostEqual(result["second_difference_scale"], 2.)
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertIn("not a noise-level estimate", result["note"])

    def test_noisy_estimates_are_of_observed_values_and_not_denoised(self):
        state = snapshot([[0.], [1.], [-2.]], [0.1, 1.2, 3.8], [0.], .1)
        result = DirectionalEvidenceObserver().observe(state)
        entry = next(item for item in result["directions"] if item["direction"] == [1.])
        expected = three_point_difference(.1, 1.2, 3.8, 1., 2.)
        self.assertEqual((entry["central_derivative"], entry["second_difference"]), expected)
        self.assertIn("not certified", result["note"])

    def test_real_budget_truncation_never_creates_the_missing_probe(self):
        class ProbeThenRead(Script):
            def run(self, task, gateway):
                for name, arguments in self.calls:
                    # Final read-only diagnostics are permitted after a hard
                    # budget stop and must not finish a partial stencil.
                    self.results.append(gateway.call(name, arguments))
                return {"stop": "completed"}

        for budget in (2, 3):
            runner = ProbeThenRead([
                ("execute_action", {"tool": "directional_probe", "parameters": {
                    "reference": "coordinate", "stencil": "central", "h": 1.}}),
                ("read_diagnostic", {"name": "directional_evidence"}),
            ])
            calls = []
            result = minimize(lambda x: calls.append(x.copy()) or float(x @ x), [0.],
                              runner=runner, toolset="nexteval.toolset/1",
                              options={"maxfev": budget, "trace": "off"})
            self.assertEqual(result.nfev, budget)
            self.assertEqual(len(calls), budget)
            read = runner.results[-1]
            self.assertTrue(read["ok"], read)
            entries = read["data"]["directions"]
            self.assertEqual(len(entries), budget - 1)
            for entry in entries:
                if budget == 2:
                    self.assertNotIn("second_difference", entry)
                else:
                    self.assertAlmostEqual(entry["central_derivative"], 0.)
                    self.assertAlmostEqual(entry["second_difference"], 2.)


class ThreePointDifferenceTests(unittest.TestCase):
    def test_quadratic_exactness_over_scales(self):
        for hp, hm in ((1., 2.), (1e-5, 7e-5), (100., .001)):
            first, second = three_point_difference(0., .1*hp + hp**2, -.1*hm + hm**2, hp, hm)
            self.assertAlmostEqual(first, .1, places=10)
            self.assertAlmostEqual(second, 2., places=9)

    def test_invalid_stencils_have_no_estimate(self):
        for args in ((0., 1., 1., 0., 1.), (0., 1., 1., -1., 1.),
                     (0., np.nan, 1., 1., 1.), (0., 1., np.inf, 1., 1.)):
            self.assertTrue(all(np.isnan(value) for value in three_point_difference(*args)))


if __name__ == "__main__":
    unittest.main()
