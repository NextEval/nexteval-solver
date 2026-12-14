"""Independent campaign contracts, checked against actual evaluation ledgers."""
from __future__ import annotations

import copy
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from nexteval.engine.episode import DFOTaskEnvironment
from nexteval.engine.method_book import FAMILIES
from nexteval.engine.methods import CoordinateSearchMethod, NewtonJumpMethod
from nexteval.catalog.manuals import RUN_POLL_SWEEP
from nexteval.options import SolverOptions
from nexteval.serialization import jsonable_copy
from nexteval.tools.registry import toolset_registry
from tests.test_campaigns import Counting, Recorder, _events, _run


def _nonlinear(x):
    # Keep positive curvature away from zero so BLAS-dependent trajectory
    # rounding cannot turn a preview contract test into a precondition test.
    return float((x[0] - 1.0) ** 2 + 0.01 * (x[0] - 1.0) ** 4
                 + 3.0 * (x[1] + 2.0) ** 2)


class MethodExecutionContractTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="nexteval-method-contracts-")
        self.addCleanup(directory.cleanup)
        self.run_dir = directory.name

    def run_campaigns(self, calls, fn, x0, **options):
        runner = Recorder(calls)
        result, counting = _run(
            runner, fn, x0, rhobeg=1.0, run_dir=self.run_dir, **options
        )
        self.assertIsNone(result.runner_error)
        self.assertEqual(len(runner.results), len(calls))
        for report in runner.results:
            self.assertTrue(report["ok"], report)
        self.assert_ledger(result, counting)
        return result, runner.results

    def assert_ledger(self, result, counting):
        evaluations = [e["payload"] for e in _events(result) if e["type"] == "evaluation"]
        self.assertEqual(result.nfev, counting.calls)
        self.assertEqual(result.nfev, result.ledger_length)
        self.assertEqual(result.nfev, len(evaluations))
        self.assertEqual([e["eval_id"] for e in evaluations],
                         list(range(1, result.nfev + 1)))
        return evaluations

    def points(self, result):
        return np.asarray([e["payload"]["x"] for e in _events(result)
                           if e["type"] == "evaluation"])

    def environment(self, fn=_nonlinear, x0=(2.0, 0.0)):
        counting = Counting(fn)
        env = DFOTaskEnvironment(
            counting, np.asarray(x0, dtype=float),
            options=SolverOptions(maxfev=40, seed=3, rhobeg=1.0, rhoend=1e-10,
                                  trace="off", cache_evaluations=False),
            registry=toolset_registry(), toolset_source="nexteval.toolset/1",
        )
        env.initialize()
        return env, counting

    def assert_coordinate_slicing(self, sizes):
        initial = [0.0, 0.0, 3.0, 4.0]
        whole, whole_reports = self.run_campaigns(
            [("run_coordinate_search", {"max_evaluations": 8})],
            lambda x: float(x @ x), initial,
        )
        expected = [initial, [1, 0, 3, 4], [-1, 0, 3, 4], [0, 1, 3, 4],
                    [0, -1, 3, 4], [0, 0, 4, 4], [0, 0, 2, 4],
                    [0, 0, 2, 5], [0, 0, 2, 3]]
        np.testing.assert_array_equal(self.points(whole), expected)
        for continuation in ("auto", "resume"):
            with self.subTest(sizes=sizes, continuation=continuation):
                split, reports = self.run_campaigns(
                    [("run_coordinate_search", {"max_evaluations": size,
                      "continuation": continuation}) for size in sizes],
                    lambda x: float(x @ x), initial,
                )
                self.assertEqual(whole.nfev, 9)
                self.assertEqual(split.nfev, 9)
                self.assertEqual([r["evaluations"] for r in reports], sizes)
                np.testing.assert_array_equal(self.points(split), self.points(whole))
                self.assertEqual(split.fun, whole.fun)
                for key in ("axis", "sign", "steps", "center"):
                    self.assertEqual(reports[-1]["continuation"][key],
                                     whole_reports[0]["continuation"][key])

    def test_coordinate_eight_equals_four_slices_of_two(self):
        self.assert_coordinate_slicing([2] * 4)

    def test_coordinate_eight_equals_eight_slices_of_one(self):
        self.assert_coordinate_slicing([1] * 8)

    def test_changed_incumbent_resets_sign_but_preserves_axis(self):
        for continuation in ("auto", "resume"):
            with self.subTest(continuation=continuation):
                result, reports = self.run_campaigns([
                    ("run_coordinate_search", {"max_evaluations": 3}),
                    ("run_line_search", {"max_evaluations": 1, "direction": "custom",
                                         "direction_vector": [0.0, 0.0, -1.0]}),
                    ("run_coordinate_search", {"max_evaluations": 1,
                                               "continuation": continuation}),
                ], lambda x: float(x @ x), [0.0, 0.0, 3.0], cache_evaluations=False)
                saved = reports[0]["continuation"]
                self.assertEqual((saved["axis"], saved["sign"]), (1, -1.0))
                self.assertTrue(reports[1]["steps"][0]["improved"])
                self.assertEqual(reports[2]["steps"][0]["axis"], 1)
                np.testing.assert_array_equal(self.points(result)[-1], [0.0, 1.0, 2.0])

    def test_unchanged_incumbent_preserves_pending_negative_probe(self):
        result, reports = self.run_campaigns([
            ("run_coordinate_search", {"max_evaluations": 3}),
            ("run_coordinate_search", {"max_evaluations": 1, "continuation": "resume"}),
        ], lambda x: float(x @ x), [0.0, 0.0, 3.0], cache_evaluations=False)
        self.assertEqual(reports[0]["continuation"]["sign"], -1.0)
        np.testing.assert_array_equal(self.points(result)[-1], [0.0, -1.0, 3.0])

    def test_coordinate_reset_restarts_axis_zero_positive_at_fresh_scale(self):
        result, reports = self.run_campaigns([
            ("run_coordinate_search", {"max_evaluations": 3}),
            ("run_coordinate_search", {"max_evaluations": 1, "continuation": "reset"}),
        ], lambda x: float(x @ x), [0.0, 0.0, 3.0], cache_evaluations=False)
        self.assertEqual(reports[0]["continuation"]["axis"], 1)
        self.assertEqual(reports[0]["continuation"]["steps"][0], 0.5)
        self.assertEqual(reports[1]["steps"][0]["axis"], 0)
        self.assertEqual(reports[1]["steps"][0]["step_used"], 1.0)
        np.testing.assert_array_equal(self.points(result)[-1], [1.0, 0.0, 3.0])

    def test_coordinate_legacy_or_list_center_resume(self):
        for missing_center in (True, False):
            with self.subTest(missing_center=missing_center):
                env, _ = self.environment(lambda x: float(x @ x), (0.0, 0.0, 3.0))
                env.call_tool("run_coordinate_search", {"max_evaluations": 3})
                entry = env._book.get("coordinate")
                self.assertEqual((entry["axis"], entry["sign"]), (1, -1.0))
                if missing_center:
                    entry.pop("center")
                else:
                    entry["center"] = entry["center"].tolist()
                env._book.put("coordinate", entry)
                report = env.call_tool("run_coordinate_search", {
                    "max_evaluations": 1, "continuation": "resume"})
                self.assertTrue(report["ok"], report)
                self.assertEqual(report["steps"][0]["axis"], 1)
                point = list(env._current_snapshot().history.records())[-1].x
                np.testing.assert_array_equal(point, [0.0, 1.0 if missing_center else -1.0, 3.0])

    def test_poll_final_direction_success_does_not_shrink_or_hit_rhoend(self):
        for cap in (2, 4):
            for opportunistic in (False, True):
                with self.subTest(cap=cap, opportunistic=opportunistic):
                    result, reports = self.run_campaigns([
                        ("run_poll_sweep", {"max_evaluations": cap,
                                            "opportunistic": opportunistic}),
                    ], lambda x: float((x[0] + 10.0) ** 2), [0.0],
                        rhoend=0.6, cache_evaluations=False)
                    report = reports[0]
                    self.assertFalse(report["steps"][0]["improved"])
                    self.assertTrue(report["steps"][1]["improved"])
                    self.assertEqual(report["steps"][1]["radius_after"], 1.0)
                    self.assertEqual(report["search_scale"], 1.0)
                    self.assertEqual(report["continuation"]["length"], 1.0)
                    self.assertEqual(report["summary"]["unsuccessful_sweeps"], 0)
                    self.assertEqual(result.nfev, cap + 1)
                    self.assertNotEqual(result.status, 2)

    def test_valid_unsuccessful_poll_shrinks_before_next_sweep(self):
        result, reports = self.run_campaigns([
            ("run_poll_sweep", {"max_evaluations": 3, "opportunistic": False}),
        ], lambda x: float(x @ x), [0.0], cache_evaluations=False)
        report = reports[0]
        self.assertEqual([s["radius_after"] for s in report["steps"]], [1.0, 0.5, 0.5])
        self.assertEqual(report["summary"]["unsuccessful_sweeps"], 1)
        self.assertEqual(report["continuation"]["length"], 0.5)
        np.testing.assert_array_equal(self.points(result).ravel(), [0.0, 1.0, -1.0, 0.5])

    def test_poll_final_success_preserves_large_probe_expansion(self):
        for length in (4.0, 8.0):
            for opportunistic in (False, True):
                with self.subTest(length=length, opportunistic=opportunistic):
                    result, reports = self.run_campaigns([
                        ("run_poll_sweep", {"max_evaluations": 2, "length": length,
                                            "opportunistic": opportunistic}),
                    ], lambda x: float((x[0] + 10.0) ** 2), [0.0],
                        cache_evaluations=False)
                    steps = reports[0]["steps"]
                    self.assertFalse(steps[0]["improved"])
                    self.assertTrue(steps[1]["improved"])
                    self.assertEqual(steps[1]["radius_after"], length / 2.0)
                    self.assertEqual(reports[0]["search_scale"], length / 2.0)
                    self.assertEqual(result.nfev, 3)

    def test_completed_unsuccessful_poll_is_recorded_at_exact_campaign_cap(self):
        _, reports = self.run_campaigns([
            ("run_poll_sweep", {"max_evaluations": 2, "opportunistic": False}),
        ], lambda x: float(x @ x), [0.0], cache_evaluations=False)
        report = reports[0]
        self.assertEqual(report["search_scale"], 0.5)
        self.assertEqual(report["continuation"]["length"], 0.5)
        self.assertEqual(report["summary"]["sweeps_completed"], 1)
        self.assertEqual(report["summary"]["unsuccessful_sweeps"], 1)

    def test_invalid_poll_is_inconclusive_not_certified_unsuccessful(self):
        for invalid_side in (-1, 1):
            for invalid in (float("nan"), float("inf"), "exception"):
                with self.subTest(invalid_side=invalid_side, invalid=invalid):
                    def objective(x):
                        if invalid_side * x[0] > 0.0:
                            if invalid == "exception":
                                raise ValueError("synthetic undefined objective")
                            return invalid
                        return float(x @ x)

                    result, reports = self.run_campaigns([
                        ("run_poll_sweep", {"max_evaluations": 3, "opportunistic": False}),
                    ], objective, [0.0], cache_evaluations=False)
                    report = reports[0]
                    self.assertEqual(result.nfev, 3)
                    self.assertEqual(report["evaluations"], 2)
                    self.assertEqual(report["stop_reason"], "inconclusive_sweep")
                    self.assertTrue(report["stop_note"]["invalid_evaluations"])
                    self.assertEqual(report["search_scale"], 1.0)
                    self.assertEqual(report["continuation"]["length"], 1.0)
                    self.assertEqual(report["summary"]["unsuccessful_sweeps"], 0)
                    self.assertTrue(all(s["radius_after"] == 1.0 for s in report["steps"]))

    def test_inconclusive_poll_returns_control_and_keeps_unused_budget(self):
        def objective(x):
            return float("nan") if x[0] > 0.0 else float(x @ x)

        result, reports = self.run_campaigns([
            ("run_poll_sweep", {"max_evaluations": 9, "opportunistic": False}),
            ("run_line_search", {"max_evaluations": 1, "direction": "custom",
                                 "direction_vector": [-1.0]}),
        ], objective, [0.0], maxfev=20, cache_evaluations=False)
        self.assertEqual(reports[0]["stop_reason"], "inconclusive_sweep")
        self.assertNotIn("terminated", reports[0])
        self.assertEqual(reports[0]["evaluations"], 2)
        self.assertEqual(reports[0]["remaining_objective_evaluations"], 17)
        self.assertEqual(reports[1]["evaluations"], 1)
        self.assertEqual(result.nfev, 4)

    def test_poll_manual_explains_inconclusive_not_optimality_certificate(self):
        self.assertIn("inconclusive_sweep", RUN_POLL_SWEEP.summary)
        self.assertTrue(any("not the episode" in text for text in RUN_POLL_SWEEP.safeguards))
        self.assertIn("not that local or global", RUN_POLL_SWEEP.success_signal)
        self.assertFalse(any("guarantee" in text for text in RUN_POLL_SWEEP.use_cases))

    def test_deadline_is_checked_between_campaign_evaluations(self):
        clock = [0.0]
        points = []

        def objective(x):
            points.append(x.copy())
            if len(points) > 1:
                clock[0] = 1.0
            return float(x @ x)

        with patch("nexteval.engine.episode.time.monotonic", side_effect=lambda: clock[0]):
            result, reports = self.run_campaigns([
                ("run_coordinate_search", {"max_evaluations": 8}),
            ], objective, [3.0, 4.0], wall_time_limit_s=1.0)
        self.assertEqual(result.status, 8)
        self.assertEqual(result.nfev, 2)
        self.assertEqual(len(points), 2)
        self.assertEqual(reports[0]["evaluations"], 1)
        self.assertEqual(reports[0]["stop_reason"], "wall_time_limit")
        self.assertTrue(reports[0]["terminated"])
        self.assertEqual(reports[0]["continuation"]["axis"], 0)
        self.assertEqual(reports[0]["continuation"]["sign"], -1.0)

    def test_deadline_expiring_during_preparation_prevents_objective_call(self):
        clock = [0.0]
        original_next = CoordinateSearchMethod.next

        def delayed_next(method, snapshot):
            step = original_next(method, snapshot)
            clock[0] = 1.0
            return step

        with patch("nexteval.engine.episode.time.monotonic", side_effect=lambda: clock[0]), \
                patch.object(CoordinateSearchMethod, "next", delayed_next):
            result, reports = self.run_campaigns([
                ("run_coordinate_search", {"max_evaluations": 8}),
            ], lambda x: float(x @ x), [3.0, 4.0], wall_time_limit_s=1.0)
        self.assertEqual(result.status, 8)
        self.assertEqual(result.nfev, 1)
        self.assertEqual(reports[0]["evaluations"], 0)
        self.assertEqual(reports[0]["steps"], [])
        self.assertEqual(reports[0]["stop_reason"], "wall_time_limit")
        self.assertFalse(any(e["type"] == "decision" for e in _events(result)))

    def assert_newton_parity(self, model, objective, x0, *, clipped=False, **options):
        result, reports = self.run_campaigns([
            ("run_trust_region", {"max_evaluations": 8}),
            ("preview_model", {"model": model}),
            ("preview_model", {"model": model}),
            ("newton_jump", {"model": model, "max_evaluations": 1}),
        ], objective, x0, **options)
        before, preview, repeated, jump = reports
        self.assertEqual(preview, repeated)
        newton = preview["newton"]
        self.assertTrue(newton["available"], newton)
        self.assertEqual(jump["evaluations"], 1)
        self.assertEqual(result.nfev, 1 + before["evaluations"] + 1)
        evaluation = next(e["payload"] for e in _events(result)
                          if e["type"] == "evaluation"
                          and e["payload"]["eval_id"] == jump["steps"][0]["eval_id"])
        np.testing.assert_allclose(evaluation["x"], newton["point"], rtol=0.0, atol=1e-12)
        self.assertAlmostEqual(newton["predicted_value"], jump["summary"]["predicted_value"])
        self.assertEqual(newton["model_source"]["source"], jump["summary"]["model_source"])
        self.assertEqual(newton["clipped_to_step_guard"], clipped)
        self.assertEqual(jump["summary"]["clipped"], clipped)
        return result, preview, jump

    def test_nonlinear_mfn_preview_equals_actual_selected_newton_action(self):
        _, preview, _ = self.assert_newton_parity("mfn_quadratic", _nonlinear, [2.0, 0.0])
        self.assertEqual(preview["newton"]["model_source"]["source"], "mfn_quadratic")

    def test_guard_clipped_newton_preview_equals_actual_selected_action(self):
        objective = lambda x: float((x[0] - 100.0) ** 2 + 2.0 * (x[1] + 50.0) ** 2)
        for model in ("quadratic", "auto", "mfn_quadratic"):
            with self.subTest(model=model):
                _, preview, _ = self.assert_newton_parity(
                    model, objective, [0.0, 0.0], clipped=True, max_step_multiplier=2.0,
                )
                self.assertAlmostEqual(preview["newton"]["distance_over_radius"], 1.98)

    def test_newton_preview_leaves_book_ledger_and_radius_unchanged(self):
        env, counting = self.environment()
        report = env.call_tool("run_trust_region", {"max_evaluations": 8})
        self.assertTrue(report["ok"], report)
        snapshot = env._current_snapshot()
        book = {family: jsonable_copy(env._book.get(family)) for family in FAMILIES}
        ledger = [r.to_dict() for r in snapshot.history.records()]
        campaigns = env._book.campaigns
        calls = counting.calls
        state = (env._state.radius, env._state.decision_id, env._state.agent_calls)
        for _ in range(3):
            preview = env.call_tool("preview_model", {"model": "mfn_quadratic"})
            self.assertTrue(preview["newton"]["available"], preview)
        self.assertEqual({family: jsonable_copy(env._book.get(family)) for family in FAMILIES},
                         book)
        self.assertEqual([r.to_dict() for r in env._current_snapshot().history.records()], ledger)
        self.assertEqual(env._book.campaigns, campaigns)
        self.assertEqual(counting.calls, calls)
        self.assertEqual((env._state.radius, env._state.decision_id, env._state.agent_calls), state)

    def test_newton_preview_recreates_next_campaign_rng_without_consuming_it(self):
        env, counting = self.environment()
        env.call_tool("run_trust_region", {"max_evaluations": 8})
        campaigns, calls = env._book.campaigns, counting.calls
        samples = []
        original = NewtonJumpMethod.start

        def observed_start(method, snapshot, book):
            samples.append(method.context.rng.random(4))
            return original(method, snapshot, book)

        with patch.object(NewtonJumpMethod, "start", observed_start):
            for _ in range(2):
                preview = env.call_tool("preview_model", {"model": "mfn_quadratic"})
                self.assertTrue(preview["newton"]["available"], preview)
            self.assertEqual(env._book.campaigns, campaigns)
            self.assertEqual(counting.calls, calls)
            report = env.call_tool("newton_jump", {"model": "mfn_quadratic",
                                                   "max_evaluations": 1})
        self.assertTrue(report["ok"], report)
        self.assertEqual(len(samples), 3)
        np.testing.assert_array_equal(samples[0], samples[1])
        np.testing.assert_array_equal(samples[0], samples[2])

    def test_agent_book_payload_is_detached_and_snapshot_ledger_is_readonly(self):
        env, counting = self.environment(lambda x: float(x @ x), (0.0, 0.0, 3.0))
        for cap in (3, 1):
            report = env.call_tool("run_coordinate_search", {"max_evaluations": cap})
            self.assertTrue(report["ok"], report)
        snapshot = env._current_snapshot()
        before = copy.deepcopy(env._book.view())
        payload = env.call_tool("get_situation", {})["data"]["scale"]["method_book"]
        payload["coordinate"]["center"][0] = 999.0
        payload["coordinate"]["steps"][0] = 999.0
        payload["coordinate"]["axis"] = 999
        self.assertEqual(env._book.view(), before)
        with self.assertRaises(TypeError):
            snapshot.method_book["coordinate"]["axis"] = 999
        with self.assertRaises(TypeError):
            snapshot.method_book["coordinate"]["center"][0] = 999.0
        with self.assertRaises(ValueError):
            snapshot.x_best[0] = 999.0
        for record in snapshot.history.records():
            self.assertFalse(record.x.flags.writeable)
            with self.assertRaises(ValueError):
                record.x[0] = 999.0
        self.assertEqual(len(snapshot.history), counting.calls)
        self.assertEqual(env._book.view(), before)


if __name__ == "__main__":
    unittest.main()
