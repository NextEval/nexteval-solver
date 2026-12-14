"""Scale-invariance of consistency metrics (shared numerics, metric-only).

Independent repros: f=x^2+1 on x=arange(-2,3) is consistent; multiplying f by
1e200 must NOT flip it inconsistent (residual**2 overflow). f=x^4+1 is
inconsistent (relative 0.080178, LOO 0.184392); multiplying by 1e-200 must
NOT fake consistent=True (residual**2 underflow to exact zero). Inside the
normal band the classic expression is used unchanged (bitwise), and fit
coefficients/newton points are untouched at any scale.
"""
from __future__ import annotations

import unittest

import numpy as np

from nexteval.numerics.structure import _scale_safe_rms, quadratic_consistency


def _consistency(f):
    x = np.arange(-2.0, 3.0)[:, None]
    return quadratic_consistency(list(x), list(np.asarray(f, dtype=float)),
                                 np.zeros(1), 1.0)


class ScaleInvariance(unittest.TestCase):
    def test_large_scaling_keeps_a_true_quadratic_consistent(self) -> None:
        x = np.arange(-2.0, 3.0)
        base = _consistency(x**2 + 1.0)
        scaled = _consistency((x**2 + 1.0) * 1e200)
        self.assertTrue(base.consistent)
        self.assertTrue(scaled.consistent,
                        "a positive rescaling cannot make a quadratic "
                        "inconsistent (old code overflowed residual**2)")
        self.assertAlmostEqual(scaled.relative_residual,
                               base.relative_residual, delta=1e-12)

    def test_small_scaling_cannot_fake_a_perfect_fit(self) -> None:
        x = np.arange(-2.0, 3.0)
        base = _consistency(x**4 + 1.0)
        scaled = _consistency((x**4 + 1.0) * 1e-200)
        self.assertFalse(base.consistent)
        self.assertAlmostEqual(base.relative_residual, 0.080178, places=5)
        self.assertAlmostEqual(base.loo_relative_error, 0.184392, places=5)
        self.assertFalse(scaled.consistent,
                         "underflow must not fabricate perfect-quadratic "
                         "evidence")
        self.assertAlmostEqual(scaled.relative_residual,
                               base.relative_residual, delta=1e-9)
        self.assertAlmostEqual(scaled.loo_relative_error,
                               base.loo_relative_error, delta=1e-9)

    def test_normal_band_is_bitwise_unchanged(self) -> None:
        rng = np.random.default_rng(4)
        for _ in range(20):
            residual = rng.normal(scale=rng.uniform(1e-6, 1e6), size=9)
            self.assertEqual(_scale_safe_rms(residual),
                             float(np.sqrt(np.mean(residual**2))),
                             "inside the representable band the classic "
                             "expression must be used verbatim")

    def test_edge_semantics(self) -> None:
        self.assertEqual(_scale_safe_rms(np.zeros(4)), 0.0)
        self.assertEqual(_scale_safe_rms(np.array([])), 0.0)
        self.assertEqual(_scale_safe_rms(np.array([np.inf, 1.0])), float("inf"))
        big = _scale_safe_rms(np.full(4, 1e300))
        self.assertAlmostEqual(big / 1e300, 1.0, places=12)
        tiny = _scale_safe_rms(np.full(4, 1e-300))
        self.assertAlmostEqual(tiny / 1e-300, 1.0, places=12)

    def test_fit_and_newton_point_untouched_by_scale(self) -> None:
        x = np.arange(-2.0, 3.0)
        base = _consistency(x**2 + 1.0)
        scaled = _consistency((x**2 + 1.0) * 1e200)
        np.testing.assert_allclose(np.asarray(scaled.newton_point),
                                   np.asarray(base.newton_point), atol=1e-9)


class LeverageOverflow(unittest.TestCase):
    def test_loo_survives_extreme_leverage_at_huge_scale(self) -> None:
        """Independent eighth repro: a residual orthogonal to a leveraged
        design gives finite LOO of order 2e5; scaling f by 1e304 must not
        overflow the leverage division."""

        x = np.array([-0.001, 0.0, 0.001, 0.002, 1.0])[:, None]
        design = np.column_stack([np.ones(5), x[:, 0], 0.5 * x[:, 0] ** 2])
        q_matrix, _ = np.linalg.qr(design)
        projector = np.eye(5) - q_matrix @ q_matrix.T
        f_dir = projector[-1] / np.linalg.norm(projector[-1])
        base = quadratic_consistency(list(x), list(f_dir), np.zeros(1), 1.0)
        scaled = quadratic_consistency(list(x), list(f_dir * 1e304),
                                       np.zeros(1), 1.0)
        self.assertIsNotNone(base.loo_relative_error)
        self.assertTrue(np.isfinite(base.loo_relative_error))
        # The ~4e-12 leverage divisor amplifies last-bit QR differences;
        # its rounded LOO digits are not portable across BLAS implementations.
        # Pin the extreme-leverage regime and the scale invariant instead.
        self.assertLess(float(np.min(np.diag(projector))), 1e-10)
        self.assertGreater(base.loo_relative_error, 1e4)
        self.assertLess(base.loo_relative_error, 1e6)
        self.assertTrue(np.isfinite(scaled.loo_relative_error),
                        "the leverage division must be applied to the "
                        "spread-normalised residual in the extreme band")
        self.assertAlmostEqual(scaled.loo_relative_error,
                               base.loo_relative_error,
                               delta=abs(base.loo_relative_error) * 1e-9)




class ReportingNormOverflow(unittest.TestCase):
    def test_gradient_norm_at_incumbent_never_serializes_infinity(self) -> None:
        # A fit whose gradient entries reach ~1e205 must not square-overflow
        # the reported norm; hypot keeps it, and a genuinely unrepresentable
        # norm becomes None (never Infinity in a payload).
        x = np.arange(-2.0, 3.0)[:, None]
        f = (x[:, 0] ** 2 + 1.0) * 1e205
        result = quadratic_consistency(list(x), list(f), np.zeros(1), 1.0)
        value = result.gradient_norm_at_incumbent
        self.assertTrue(value is None or np.isfinite(value))
        if value is not None:
            self.assertGreater(value, 0.0)


class CrossSignedExtremes(unittest.TestCase):
    """Finite values of opposite sign near the representable limit.

    max - min and f - min both overflow there, which would leave a
    "checked" verdict carrying NaN diagnostics: the payload claimed a
    completed consistency test while every number in it was unusable.
    Either the arithmetic survives, or the verdict says it did not.
    """

    def _sample(self, magnitude):
        x = np.array([[-2.0], [-1.0], [0.0], [1.0], [2.0], [3.0]],
                     dtype=float)
        f = np.array([-magnitude, -0.5 * magnitude, 0.0, 0.5 * magnitude,
                      magnitude, 0.75 * magnitude], dtype=float)
        return x, f

    def test_cross_signed_extremes_decline_with_the_exact_reason(self):
        x, f = self._sample(1e308)
        self.assertTrue(np.all(np.isfinite(f)), "inputs are finite")
        result = quadratic_consistency(list(x), list(f), np.zeros(1), 1.0)
        self.assertFalse(result.checked)
        self.assertEqual(result.reason,
                         "observed values are not representable on one "
                         "scale: their spread overflows")
        for name in ("relative_residual", "loo_relative_error",
                     "eigenvalue_min", "eigenvalue_max",
                     "gradient_norm_at_incumbent", "newton_point"):
            self.assertIsNone(getattr(result, name), name)

    def test_moderate_cross_signed_values_are_unaffected(self) -> None:
        x, f = self._sample(1e3)
        result = quadratic_consistency(list(x), list(f), np.zeros(1), 1.0)
        self.assertTrue(result.checked)
        self.assertTrue(np.isfinite(result.relative_residual))


if __name__ == "__main__":
    unittest.main()
