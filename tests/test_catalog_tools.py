"""Behaviour of the catalog tools: freedom, safeguards, determinism, degeneracy."""
import unittest

import numpy as np

from nexteval.engine.budget import BudgetLedger
from nexteval.engine.services import NumericsProvider
from nexteval.engine.snapshot import (
    DiagnosticsProvider,
    SolverSnapshot,
    build_ledger_view,
    freeze_array,
)
from nexteval.tools import resolve_toolset
from tests.util import make_history


def make_catalog_snapshot(
    points_values=None,
    *,
    dimension: int = 2,
    radius: float = 1.0,
    decision_id: int = 3,
    trust_region=None,
    decisions=None,
):
    registry = resolve_toolset("nexteval.toolset/1")
    if points_values is None:
        points_values = [
            (np.zeros(2), 0.0),
            (np.array([1.0, 0.0]), 1.0),
            (np.array([0.0, 1.0]), 1.0),
            (np.array([-1.0, 0.0]), 1.5),
            (np.array([0.0, -1.0]), 1.6),
            (np.array([0.7, 0.7]), 2.0),
        ]
    history = make_history(list(points_values))
    best = history.best()
    budget = BudgetLedger(maxfev=100, nfev=len(history))
    diagnostics = DiagnosticsProvider(registry.observers())
    numerics = NumericsProvider()
    snapshot = SolverSnapshot(
        run_id="test-run",
        dimension=dimension,
        decision_id=decision_id,
        nfev=budget.nfev,
        maxfev=budget.maxfev,
        remaining=budget.remaining,
        radius=radius,
        initial_radius=radius,
        x_best=freeze_array(best.x),
        f_best=float(best.value),
        history=build_ledger_view(history.records),
        diagnostics=diagnostics,
        numerics=numerics,
        trust_region_state=trust_region or {},
        decisions=decisions or {},
    )
    diagnostics.bind(snapshot)
    numerics.bind(snapshot)
    return snapshot, registry


class DimensionalFreedomTests(unittest.TestCase):
    def test_direction_step_uses_the_supplied_orientation(self) -> None:
        snapshot, registry = make_catalog_snapshot()
        batch = registry.propose_batch(
            "direction_step",
            snapshot,
            {"reference": "custom", "direction": [3.0, 4.0], "length": 2.0},
            np.random.default_rng(0),
        )
        step = batch.candidates[0] - snapshot.x_best
        np.testing.assert_allclose(step / np.linalg.norm(step), [0.6, 0.8], atol=1e-12)

    def test_kernel_owns_magnitude_not_the_agent(self) -> None:
        """A huge input vector must not produce a huge step: it is normalised."""

        snapshot, registry = make_catalog_snapshot(radius=0.5)
        for magnitude in (1.0, 1e6, 1e-6):
            batch = registry.propose_batch(
                "direction_step",
                snapshot,
                {"reference": "custom", "direction": [magnitude, 0.0], "length": 1.0},
                np.random.default_rng(0),
            )
            step = float(np.linalg.norm(batch.candidates[0] - snapshot.x_best))
            self.assertAlmostEqual(step, 0.5, places=12)

    def test_zero_direction_is_rejected_not_defaulted(self) -> None:
        snapshot, registry = make_catalog_snapshot()
        with self.assertRaises(ValueError):
            registry.propose_batch(
                "direction_step",
                snapshot,
                {"reference": "custom", "direction": [0.0, 0.0]},
                np.random.default_rng(0),
            )

    def test_wrong_length_direction_is_rejected(self) -> None:
        snapshot, registry = make_catalog_snapshot()
        with self.assertRaises(ValueError):
            registry.propose_batch(
                "direction_step",
                snapshot,
                {"reference": "custom", "direction": [1.0, 2.0, 3.0]},
                np.random.default_rng(0),
            )


class BatchShapeTests(unittest.TestCase):
    def test_batch_tools_respect_their_declared_cap(self) -> None:
        snapshot, registry = make_catalog_snapshot()
        for name in registry.proposal_names:
            cap = registry.max_batch(name)
            if name == "explicit_points":  # evaluates only the points it is given
                continue
            parameters = {}
            if cap > 1:
                parameters = dict(parameters)
                parameters["count"] = cap
            batch = registry.propose_batch(
                name, snapshot, parameters, np.random.default_rng(1)
            )
            self.assertLessEqual(len(batch.candidates), cap, name)
            self.assertGreaterEqual(len(batch.candidates), 1, name)

    def test_model_step_is_single_point_by_construction(self) -> None:
        _, registry = resolve_toolset("nexteval.toolset/1"), resolve_toolset("nexteval.toolset/1")
        self.assertEqual(registry.max_batch("model_step"), 1)

    def test_central_stencil_costs_exactly_two_points(self) -> None:
        snapshot, registry = make_catalog_snapshot()
        forward = registry.propose_batch(
            "directional_probe",
            snapshot,
            {"stencil": "forward", "reference": "coordinate"},
            np.random.default_rng(0),
        )
        central = registry.propose_batch(
            "directional_probe",
            snapshot,
            {"stencil": "central", "reference": "coordinate"},
            np.random.default_rng(0),
        )
        self.assertEqual(len(forward.candidates), 1)
        self.assertEqual(len(central.candidates), 2)
        # The two central points straddle the incumbent.
        offsets = [c - snapshot.x_best for c in central.candidates]
        np.testing.assert_allclose(offsets[0], -offsets[1], atol=1e-12)


class DeterminismTests(unittest.TestCase):
    def test_stochastic_tools_are_reproducible_from_the_scoped_rng(self) -> None:
        snapshot, registry = make_catalog_snapshot()
        for name in ("stochastic_probe", "es_sample", "design_batch"):
            first = registry.propose_batch(
                name, snapshot, {"count": 3}, np.random.default_rng(7)
            )
            second = registry.propose_batch(
                name, snapshot, {"count": 3}, np.random.default_rng(7)
            )
            for a, b in zip(first.candidates, second.candidates):
                np.testing.assert_array_equal(a, b)

    def test_different_seeds_give_different_draws(self) -> None:
        snapshot, registry = make_catalog_snapshot()
        first = registry.propose_batch(
            "stochastic_probe", snapshot, {"count": 2}, np.random.default_rng(1)
        )
        second = registry.propose_batch(
            "stochastic_probe", snapshot, {"count": 2}, np.random.default_rng(2)
        )
        self.assertFalse(np.allclose(first.candidates[0], second.candidates[0]))

    def test_deterministic_tools_use_no_randomness(self) -> None:
        snapshot, registry = make_catalog_snapshot()
        for name, parameters in (
            ("model_step", {}),
            ("poll_set", {"basis": "maximal_positive", "count": 2}),
            ("direction_step", {"reference": "model_descent"}),
        ):
            a = registry.propose_batch(name, snapshot, parameters, np.random.default_rng(1))
            b = registry.propose_batch(name, snapshot, parameters, np.random.default_rng(99))
            for first, second in zip(a.candidates, b.candidates):
                np.testing.assert_array_equal(first, second)


class SafeguardTests(unittest.TestCase):
    def test_model_step_raises_rather_than_inventing_a_direction(self) -> None:
        """Two identical points cannot support any model."""

        snapshot, registry = make_catalog_snapshot(
            [(np.zeros(2), 1.0), (np.array([1e-14, 0.0]), 1.0)]
        )
        with self.assertRaises(ValueError):
            registry.propose_batch("model_step", snapshot, {}, np.random.default_rng(0))

    def test_covariance_shape_degrades_when_unreliable(self) -> None:
        snapshot, registry = make_catalog_snapshot()
        batch = registry.propose_batch(
            "es_sample",
            snapshot,
            {"count": 2, "covariance": "estimated"},
            np.random.default_rng(0),
        )
        estimate = snapshot.covariance()
        if not estimate.reliable:
            self.assertIn("unreliable", str(batch.annotations["effective_covariance"]))

    def test_anisotropy_falls_back_to_isotropic_without_evidence(self) -> None:
        snapshot, registry = make_catalog_snapshot(
            [(np.zeros(2), 1.0), (np.array([1.0, 0.0]), 2.0)]
        )
        batch = registry.propose_batch(
            "stochastic_probe",
            snapshot,
            {"anisotropy": "covariance", "count": 1},
            np.random.default_rng(0),
        )
        self.assertTrue(
            str(batch.annotations["effective_anisotropy"]).startswith("isotropic")
        )

    def test_all_tools_produce_finite_candidates_on_degenerate_history(self) -> None:
        """Collinear points are the classic degeneracy; nothing may emit NaN."""

        snapshot, registry = make_catalog_snapshot(
            [
                (np.array([0.0, 0.0]), 1.0),
                (np.array([1e-9, 0.0]), 1.0),
                (np.array([2e-9, 0.0]), 1.0),
                (np.array([3e-9, 0.0]), 1.0),
            ],
            radius=1e-9,
        )
        for name in registry.proposal_names:
            parameters = {"x": [0.0, 0.0]} if name == "free_point" else {}
            try:
                batch = registry.propose_batch(
                    name, snapshot, parameters, np.random.default_rng(3)
                )
            except ValueError:
                continue  # Refusing is a legitimate outcome; emitting NaN is not.
            for candidate in batch.candidates:
                self.assertTrue(
                    np.all(np.isfinite(candidate)),
                    f"{name} produced a non-finite candidate",
                )


class ObservationTests(unittest.TestCase):
    def test_observations_are_deep_frozen(self) -> None:
        snapshot, _ = make_catalog_snapshot()
        geometry = snapshot.diagnostic("geometry")
        with self.assertRaises(TypeError):
            geometry["affine_rank"] = 99

    def test_observations_are_computed_once_but_not_shared(self) -> None:
        snapshot, _ = make_catalog_snapshot()
        first = snapshot.diagnostic("local_model")
        second = snapshot.diagnostic("local_model")
        self.assertIsNot(first, second, "consumers must not share one object")
        self.assertEqual(first["selected_class"], second["selected_class"])
        # The observer itself still runs at most once per decision.
        self.assertEqual(snapshot.diagnostics.computed().count("local_model"), 1)

    def test_one_consumer_cannot_poison_another(self) -> None:
        """One consumer of a snapshot must not edit what the next consumer reads."""

        snapshot, _ = make_catalog_snapshot()
        stolen = snapshot.diagnostic("local_model")
        # Defeat the read-only wrapper the way an in-process consumer can.
        import gc

        try:
            gc.get_referents(stolen)[0]["selected_class"] = "forged"
        except (IndexError, TypeError):  # pragma: no cover - platform dependent
            pass
        self.assertNotEqual(snapshot.diagnostic("local_model")["selected_class"], "forged")

    def test_local_model_reports_every_class_with_capacity(self) -> None:
        snapshot, _ = make_catalog_snapshot()
        report = snapshot.diagnostic("local_model")
        self.assertEqual(report["parameter_counts"]["linear"], 3)
        self.assertEqual(report["parameter_counts"]["diagonal_quadratic"], 5)
        self.assertEqual(report["parameter_counts"]["quadratic"], 6)
        for name in ("linear", "diagonal_quadratic", "quadratic"):
            self.assertIn(name, report)

    def test_loo_is_null_when_the_model_interpolates(self) -> None:
        """A null leave-one-out score means 'no held-out evidence', not 'bad'
        — and an exactly-determined interpolant must never be rendered as
        predictive or 'certified' evidence."""

        snapshot, _ = make_catalog_snapshot()
        quadratic = snapshot.diagnostic("local_model")["quadratic"]
        self.assertEqual(quadratic["sample_count"], quadratic["parameter_count"])
        self.assertIsNone(quadratic["predictive_rmse_loo"])
        self.assertTrue(quadratic["usable"])
        self.assertEqual(quadratic["predictive_evidence"], "none")
        # The no-LOO label is dynamic; with no realized ratios yet it
        # reads as unvalidated — never as any flavor of trust.
        self.assertIn("interpolation_unvalidated", quadratic["credibility"])
        self.assertIn("NOT predictive", quadratic["credibility"])
        # The over-claiming key is gone; the geometry statement replaces it.
        self.assertNotIn("certified", quadratic)
        self.assertNotIn("loo_rmse", quadratic)
        self.assertNotIn("rmse", set(quadratic) - {"in_sample_rmse"})
        self.assertIn("geometry_adequate", quadratic)

    def test_noise_evidence_explains_its_own_emptiness(self) -> None:
        snapshot, _ = make_catalog_snapshot()
        evidence = snapshot.diagnostic("noise_evidence")
        self.assertEqual(evidence["status"], "insufficient_evidence")
        self.assertIn("cache", evidence["note"])

    def test_geometry_reports_multiple_scales(self) -> None:
        snapshot, _ = make_catalog_snapshot()
        scales = snapshot.diagnostic("geometry")["scales"]
        self.assertEqual(set(scales), {"0.5x", "1x", "2x"})

    def test_observations_never_consume_budget(self) -> None:
        snapshot, _ = make_catalog_snapshot()
        before = snapshot.nfev
        for name in snapshot.diagnostic_names():
            snapshot.diagnostic(name)
        self.assertEqual(snapshot.nfev, before)

    def test_high_dimension_observations_stay_bounded(self) -> None:
        rng = np.random.default_rng(0)
        points = [(rng.normal(size=30), float(i)) for i in range(40)]
        snapshot, _ = make_catalog_snapshot(points, dimension=30)
        for name in snapshot.diagnostic_names():
            payload = snapshot.diagnostic(name)
            text = str(payload)
            self.assertLess(len(text), 20000, f"{name} observation is unbounded")




class CachePoisoningTests(unittest.TestCase):
    """A tool must not be able to change what the kernel later computes.

    The kernel memoises one model fit per decision and hands the same object to
    the policy, the proposal tool, and its own ratio test. Before these arrays
    were frozen, a tool could write to a fitted gradient in place and the
    kernel's predicted reduction for that decision changed with it.
    """

    def test_fitted_model_arrays_are_not_writable(self) -> None:
        snapshot, _ = make_catalog_snapshot()
        fit = snapshot.model_fit("auto")
        for name in ("center", "gradient", "hessian"):
            array = getattr(fit.model, name)
            with self.assertRaises(ValueError, msg=f"{name} is writable"):
                array[...] = 0.0

    def test_predicted_reduction_survives_a_mutation_attempt(self) -> None:
        snapshot, _ = make_catalog_snapshot()
        step = np.array([0.1, 0.1])
        before = snapshot.model_fit("auto").model.predicted_reduction(step)
        try:
            snapshot.model_fit("auto").model.gradient[...] = 0.0
        except ValueError:
            pass
        after = snapshot.model_fit("auto").model.predicted_reduction(step)
        self.assertEqual(before, after)

    def test_shared_sample_is_not_writable(self) -> None:
        snapshot, _ = make_catalog_snapshot()
        points, values = snapshot.numerics.sample()
        for array in (points, values):
            with self.assertRaises(ValueError):
                array[...] = 0.0

    def test_covariance_arrays_are_not_writable(self) -> None:
        snapshot, _ = make_catalog_snapshot()
        estimate = snapshot.covariance()
        for name in ("mean", "shape", "axes", "scales"):
            with self.assertRaises(ValueError, msg=f"{name} is writable"):
                getattr(estimate, name)[...] = 0.0

    def test_tools_still_work_against_frozen_inputs(self) -> None:
        snapshot, registry = make_catalog_snapshot()
        for name in registry.proposal_names:
            if name == "explicit_points":  # evaluates only the points it is given
                continue
            parameters = {}
            batch = registry.propose_batch(
                name, snapshot, parameters, np.random.default_rng(0)
            )
            for candidate in batch.candidates:
                self.assertTrue(np.all(np.isfinite(candidate)), name)


class SubspaceSemanticsTests(unittest.TestCase):
    """A subspace mask is meaningless without the frame it is defined in."""

    def _five_d(self):
        rng = np.random.default_rng(0)
        points = [(rng.normal(size=5), float(i)) for i in range(30)]
        return make_catalog_snapshot(points, dimension=5)

    def test_subspace_is_a_no_op_below_dimension_three(self) -> None:
        snapshot, registry = make_catalog_snapshot(dimension=2)
        for subspace in ("principal_2", "model_low_curvature"):
            batch = registry.propose_batch(
                "stochastic_probe",
                snapshot,
                {"subspace": subspace, "count": 1},
                np.random.default_rng(0),
            )
            self.assertEqual(batch.annotations["effective_subspace"], "full")

    def test_subspace_applies_when_the_frame_is_available(self) -> None:
        snapshot, registry = self._five_d()
        for subspace in ("principal_2", "model_low_curvature"):
            batch = registry.propose_batch(
                "stochastic_probe",
                snapshot,
                {"subspace": subspace, "count": 2},
                np.random.default_rng(0),
            )
            self.assertEqual(batch.annotations["effective_subspace"], subspace)

    def test_restricted_draw_lies_in_a_two_dimensional_span(self) -> None:
        snapshot, registry = self._five_d()
        batch = registry.propose_batch(
            "stochastic_probe",
            snapshot,
            {"subspace": "model_low_curvature", "count": 3},
            np.random.default_rng(0),
        )
        offsets = np.array([c - snapshot.x_best for c in batch.candidates])
        singular = np.linalg.svd(offsets, compute_uv=False)
        self.assertLess(singular[2], 1e-10 * max(singular[0], 1e-12))

    def test_requested_and_effective_are_both_recorded(self) -> None:
        snapshot, registry = make_catalog_snapshot(dimension=2)
        batch = registry.propose_batch(
            "stochastic_probe",
            snapshot,
            {"subspace": "principal_2", "anisotropy": "covariance", "count": 1},
            np.random.default_rng(0),
        )
        self.assertEqual(batch.annotations["requested_subspace"], "principal_2")
        self.assertIn("requested_anisotropy", batch.annotations)
        self.assertIn("effective_anisotropy", batch.annotations)


if __name__ == "__main__":
    unittest.main()
