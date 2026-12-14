"""Kernel method campaigns: budgets, ledger exactness, kernel-only fields,
continuation, previews, and structured refusals. Offline, deterministic."""
from __future__ import annotations

import json
import pathlib
import unittest

import numpy as np

from nexteval import minimize
from nexteval.engine.methods import RadiusRule


def _events(result) -> list[dict]:
    path = pathlib.Path(result.trace_path) / "events.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


class Recorder:
    """Scripted runner over the gateway; keeps every result."""

    def __init__(self, calls) -> None:
        self.calls = list(calls)
        self.results: list[dict] = []
        self.task: dict = {}

    def describe(self):
        return {"harness_id": "recorder", "harness_version": "1"}

    def run(self, task, gateway):
        self.task = dict(task)
        for name, arguments in self.calls:
            gateway.begin_turn()
            self.results.append(gateway.call(name, arguments))
            if gateway.done:
                break
        return {"calls": len(self.results)}


class Counting:
    def __init__(self, fn):
        self.fn = fn
        self.calls = 0

    def __call__(self, x):
        self.calls += 1
        return self.fn(x)


def _rotated_ellipsoid(seed=0, n=3, condition=3.0):
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    weights = np.logspace(0.0, condition, n)
    shift = rng.normal(size=n)

    def f(x):
        z = q @ (np.asarray(x, dtype=float) - shift)
        return float(np.dot(weights * z, z)) + 1.5

    return f, shift + rng.normal(size=n)


def _run(runner, fn, x0, **options):
    counting = Counting(fn)
    result = minimize(counting, np.asarray(x0, dtype=float), runner=runner, toolset="nexteval.toolset/1",
                      options={"maxfev": 40, "seed": 3, "trace": "debug", "rhoend": 1e-10,
                               **options})
    return result, counting


class CampaignAccountingTests(unittest.TestCase):
    def test_campaign_spends_exactly_its_cap_and_the_ledger_matches(self) -> None:
        f, x0 = _rotated_ellipsoid()
        runner = Recorder([("run_trust_region", {"max_evaluations": 9})])
        result, counting = _run(runner, f, x0)
        report = runner.results[0]
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["evaluations"], 9)
        self.assertEqual(result.nfev, 1 + 9)
        self.assertEqual(result.nfev, counting.calls)
        self.assertEqual(result.nfev, result.ledger_length)
        self.assertEqual(report["stop_reason"], "evaluation_cap")
        self.assertLess(report["f_best_after"], report["f_best_before"])

    def test_campaign_is_truncated_to_the_remaining_budget(self) -> None:
        # A curved valley, so the campaign cannot end early on a
        # quadratic-consistency stop before the budget runs out.
        def valley(x):
            x = np.asarray(x, dtype=float)
            return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2))

        runner = Recorder([("run_trust_region", {"max_evaluations": 200})])
        result, counting = _run(runner, valley, [-1.1, 0.9, -1.2], maxfev=12,
                                max_evals_per_method_call=None)
        report = runner.results[0]
        self.assertEqual(report["evaluations"], 11)
        self.assertEqual(result.nfev, 12)
        self.assertTrue(report.get("terminated"))
        self.assertEqual(result.status, 1)

    def test_run_level_cap_bounds_one_campaign(self) -> None:
        f, x0 = _rotated_ellipsoid()
        runner = Recorder([("run_trust_region", {"max_evaluations": 30})])
        _, _ = _run(runner, f, x0, max_evals_per_method_call=5)
        self.assertEqual(runner.results[0]["evaluations"], 5)
        self.assertEqual(runner.results[0]["cap"], 5)

    def test_every_step_is_a_recorded_decision_with_campaign_attribution(self) -> None:
        f, x0 = _rotated_ellipsoid()
        runner = Recorder([("run_trust_region", {"max_evaluations": 6})])
        result, _ = _run(runner, f, x0)
        decisions = [e["payload"] for e in _events(result) if e["type"] == "decision"]
        self.assertEqual(len(decisions), 6)
        for index, decision in enumerate(decisions, start=1):
            self.assertEqual(decision["decided_by"], "task-agent")
            self.assertEqual(decision["campaign"]["id"], 1)
            self.assertEqual(decision["campaign"]["step"], index)
            self.assertEqual(decision["action"]["tool"], "run_trust_region")
        transitions = [e["payload"] for e in _events(result) if e["type"] == "transition"]
        self.assertEqual(len(transitions), 6)
        self.assertTrue(all(t["campaign"]["kind"] == "run_trust_region" for t in transitions))
        campaigns = [e["payload"] for e in _events(result) if e["type"] == "campaign"]
        self.assertEqual(len(campaigns), 1)
        self.assertEqual(result.decisions_by_source, {"task-agent": 6})

    def test_one_sampling_action_per_turn_defers_a_second_campaign(self) -> None:
        f, x0 = _rotated_ellipsoid()

        class TwoInOneTurn(Recorder):
            def run(self, task, gateway):
                gateway.begin_turn()
                self.results.append(gateway.call("run_trust_region", {"max_evaluations": 3}))
                self.results.append(gateway.call("run_poll_sweep", {"max_evaluations": 3}))
                return {}

        runner = TwoInOneTurn([])
        result, _ = _run(runner, f, x0)
        self.assertTrue(runner.results[0]["ok"])
        self.assertTrue(runner.results[1].get("deferred"))
        self.assertEqual(result.nfev, 4)


class KernelOnlyFieldTests(unittest.TestCase):
    def test_agent_cannot_pass_a_radius_rule_or_prediction(self) -> None:
        f, x0 = _rotated_ellipsoid()
        runner = Recorder([
            ("run_trust_region", {"max_evaluations": 3, "radius_rule": {"kind": "set", "value": 99.0}}),
            ("run_trust_region", {"max_evaluations": 3, "kernel_prediction": 1e9}),
            ("run_trust_region", {"max_evaluations": 3, "predicted_reduction": 1e9}),
        ])
        result, counting = _run(runner, f, x0)
        for report in runner.results:
            self.assertFalse(report["ok"])
            self.assertEqual(report["rejection_category"], "schema")
            self.assertIn("unknown parameter", report["error"])
        self.assertEqual(counting.calls, 1)
        self.assertEqual(result.invalid_action_count, 3)

    def test_radius_follows_the_method_rule_not_the_tool_policy(self) -> None:
        f, x0 = _rotated_ellipsoid()
        runner = Recorder([("run_trust_region", {"max_evaluations": 8})])
        result, _ = _run(runner, f, x0)
        reasons = {t["payload"]["radius"]["reason"] for t in _events(result) if t["type"] == "transition"}
        self.assertTrue(all(reason.startswith("method_") for reason in reasons), reasons)
        for step in runner.results[0]["steps"]:
            if step["label"] == "tr_step":
                self.assertIsNotNone(step["ratio"])

    def test_radius_rule_arithmetic(self) -> None:
        rule = RadiusRule("trust_region", rho=0.1, cap=100.0, floor=1e-6)
        low, reason = rule.apply(1.0, ratio=0.0, step_norm=1.0, improved=False, evaluation_valid=True)
        self.assertEqual((low, reason), (0.5, "method_tr_ratio_low"))
        high, reason = rule.apply(1.0, ratio=0.9, step_norm=1.0, improved=True, evaluation_valid=True)
        self.assertEqual((high, reason), (2.0, "method_tr_ratio_high"))
        floor, _ = rule.apply(0.12, ratio=0.0, step_norm=0.12, improved=False, evaluation_valid=True)
        self.assertEqual(floor, 0.1)
        hold, reason = RadiusRule("hold").apply(0.3, ratio=None, step_norm=None, improved=False,
                                                evaluation_valid=True)
        self.assertEqual((hold, reason), (0.3, "method_hold"))
        capped, _ = RadiusRule("set", value=1e9, cap=5.0).apply(1.0, ratio=None, step_norm=None,
                                                                improved=False, evaluation_valid=True)
        self.assertEqual(capped, 5.0)


class ContinuationTests(unittest.TestCase):
    def test_resume_carries_the_trust_region_state_and_reset_does_not(self) -> None:
        f, x0 = _rotated_ellipsoid()
        runner = Recorder([
            ("run_trust_region", {"max_evaluations": 8}),
            ("run_trust_region", {"max_evaluations": 4, "continuation": "resume"}),
            ("run_trust_region", {"max_evaluations": 4, "continuation": "reset"}),
        ])
        result, _ = _run(runner, f, x0)
        first, resumed, reset = runner.results
        self.assertTrue(first["ok"] and resumed["ok"] and reset["ok"])
        self.assertTrue(resumed["summary"]["resumed"])
        self.assertFalse(reset["summary"]["resumed"])
        self.assertIsNotNone(first["continuation"])
        self.assertIn("hessian_eigenvalues", first["continuation"])

    def test_resume_reanchors_after_a_far_move(self) -> None:
        """When the incumbent moved far from the saved centre (another
        campaign did it), the resumed method keeps its curvature but rebuilds
        the interpolation set around the new incumbent instead of replacing
        far points one geometry step at a time."""

        from nexteval.engine.method_book import MethodBook
        from nexteval.engine.methods import MethodContext, TrustRegionMethod
        from tests.test_catalog_tools import make_catalog_snapshot

        near = [(np.array([0.0, 0.0]), 5.0), (np.array([0.1, 0.0]), 5.1),
                (np.array([0.0, 0.1]), 5.2), (np.array([0.1, 0.1]), 5.3),
                (np.array([3.0, 3.0]), 1.0)]  # eval 5: the new incumbent, far away
        snapshot = make_catalog_snapshot(near, radius=0.1)
        if isinstance(snapshot, tuple):
            snapshot = snapshot[0]
        book = MethodBook()
        book.put("trust_region", {"delta": 0.1, "rho": 0.01, "hessian": np.eye(2),
                                  "y_ids": [1, 2, 3, 4], "center_eval_id": 1})
        context = MethodContext(dimension=2, rhoend=1e-8, initial_radius=0.1,
                                max_step_multiplier=100.0, rng=np.random.default_rng(0))
        method = TrustRegionMethod({"continuation": "resume"}, context)
        method.start(snapshot, book)
        self.assertTrue(method.resumed)
        self.assertTrue(method.reanchored)
        self.assertGreaterEqual(method.delta, 0.25 * float(np.linalg.norm([3.0, 3.0])))
        np.testing.assert_array_equal(method.h_prev, np.eye(2))
        # The rebuilt set holds the incumbent and only what is near it.
        self.assertIn(5, method.y_ids)
        step = method.next(snapshot)
        self.assertEqual(getattr(step, "label", None), "build")

        # Without a far move the saved set is kept as is.
        book.put("trust_region", {"delta": 0.1, "rho": 0.01, "hessian": None,
                                  "y_ids": [1, 2, 3, 4, 5], "center_eval_id": 5})
        method = TrustRegionMethod({"continuation": "resume"}, context)
        method.start(snapshot, book)
        self.assertFalse(method.reanchored)
        self.assertEqual(sorted(method.y_ids), [1, 2, 3, 4, 5])

    def test_coordinate_steps_persist_per_axis(self) -> None:
        def separable(x):
            x = np.asarray(x, dtype=float)
            return float(x[0] ** 2 + 100.0 * x[1] ** 2)

        runner = Recorder([
            ("run_coordinate_search", {"max_evaluations": 8, "continuation": "reset", "length": 1.0}),
            ("run_coordinate_search", {"max_evaluations": 4, "continuation": "resume"}),
        ])
        result, _ = _run(runner, separable, [2.0, 0.5])
        first, second = runner.results
        self.assertTrue(first["ok"] and second["ok"], (first, second))
        steps_after_first = first["continuation"]["steps"]
        self.assertEqual(len(steps_after_first), 2)
        seed = 1.0 * 0.2  # length * the kernel's initial radius for this start
        self.assertTrue(all(abs(step - seed) > 1e-12 for step in steps_after_first),
                        steps_after_first)
        # The resumed campaign starts from the SAVED step of its first axis.
        self.assertIn(second["steps"][0]["step_used"], steps_after_first)


class PreconditionTests(unittest.TestCase):
    def test_newton_jump_without_a_model_costs_nothing(self) -> None:
        f, x0 = _rotated_ellipsoid()
        runner = Recorder([("newton_jump", {})])
        result, counting = _run(runner, f, x0)
        report = runner.results[0]
        self.assertFalse(report["ok"])
        self.assertEqual(report["rejection_category"], "precondition")
        self.assertEqual(counting.calls, 1)
        self.assertEqual(result.nfev, 1)

    def test_newton_jump_lands_on_a_quadratic_minimum(self) -> None:
        f, x0 = _rotated_ellipsoid(seed=2)
        runner = Recorder([
            ("run_trust_region", {"max_evaluations": 14}),
            ("newton_jump", {"model": "quadratic"}),
        ])
        result, _ = _run(runner, f, x0, maxfev=60)
        jump = runner.results[1]
        self.assertTrue(jump["ok"], jump)
        self.assertEqual(jump["evaluations"], 1)
        self.assertLess(abs(jump["f_best_after"] - 1.5), 1e-6)
        self.assertLess(abs(jump["summary"]["actual_value"] - jump["summary"]["predicted_value"]), 1e-6)

    def test_repeated_failed_jump_from_the_same_incumbent_is_refused(self) -> None:
        """A failed jump re-issued with the same sample spends an evaluation to
        learn nothing; the kernel refuses it until information is added."""

        from nexteval.engine.method_book import MethodBook
        from nexteval.engine.methods import MethodContext, MethodError, NewtonJumpMethod
        from tests.test_catalog_tools import make_catalog_snapshot

        rng = np.random.default_rng(5)
        points = [rng.normal(size=2) for _ in range(9)]
        sample = [(p, float(2.0 + p @ np.array([[3.0, 0.5], [0.5, 1.0]]) @ p)) for p in points]
        snapshot = make_catalog_snapshot(sample, radius=0.5)
        if isinstance(snapshot, tuple):
            snapshot = snapshot[0]
        incumbent = int(snapshot.history.best().eval_id)
        distinct = snapshot.numerics.distinct_count()
        context = MethodContext(dimension=2, rhoend=1e-8, initial_radius=0.5,
                                max_step_multiplier=100.0, rng=rng)
        book = MethodBook()
        book.put("newton", {"improved": False, "from_eval_id": incumbent, "sample_count": distinct})
        with self.assertRaisesRegex(MethodError, "already failed"):
            NewtonJumpMethod({"model": "auto"}, context).start(snapshot, book)
        # New information (a larger sample) lifts the refusal.
        book.put("newton", {"improved": False, "from_eval_id": incumbent, "sample_count": distinct - 1})
        NewtonJumpMethod({"model": "auto"}, context).start(snapshot, book)
        # A jump that improved never blocks the next one.
        book.put("newton", {"improved": True, "from_eval_id": incumbent, "sample_count": distinct})
        NewtonJumpMethod({"model": "auto"}, context).start(snapshot, book)

    def test_line_search_custom_requires_a_vector(self) -> None:
        f, x0 = _rotated_ellipsoid()
        runner = Recorder([
            ("run_line_search", {"direction": "custom"}),
            ("run_line_search", {"direction": "custom", "direction_vector": [1.0, 0.0, 0.0],
                                 "max_evaluations": 4}),
        ])
        result, _ = _run(runner, f, x0)
        self.assertFalse(runner.results[0]["ok"])
        self.assertEqual(runner.results[0]["rejection_category"], "schema")
        self.assertTrue(runner.results[1]["ok"], runner.results[1])
        self.assertLessEqual(runner.results[1]["evaluations"], 4)

    def test_numeric_strings_are_repaired_and_counted(self) -> None:
        f, x0 = _rotated_ellipsoid()
        runner = Recorder([("run_trust_region", {"max_evaluations": "4", "radius_factor": "1.0"})])
        result, _ = _run(runner, f, x0)
        report = runner.results[0]
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["evaluations"], 4)
        self.assertIn("coercions_applied", report)
        self.assertEqual(result.raw_schema_issue_count, 1)


class PreviewParityTests(unittest.TestCase):
    def test_preview_equals_the_first_resumed_campaign_step(self) -> None:
        f, x0 = _rotated_ellipsoid(seed=4)

        class Compare(Recorder):
            def run(self, task, gateway):
                gateway.begin_turn()
                self.results.append(gateway.call("run_trust_region", {"max_evaluations": 7}))
                self.results.append(gateway.call("preview_model", {"model": "mfn_quadratic"}))
                gateway.begin_turn()
                self.results.append(gateway.call("run_trust_region",
                                                 {"max_evaluations": 1, "continuation": "resume"}))
                return {}

        runner = Compare([])
        result, _ = _run(runner, f, x0)
        preview = runner.results[1]
        self.assertTrue(preview["ok"], preview)
        predicted_point = preview["trust_region_campaign_preview"]["next"]["point"]
        realized = runner.results[2]["steps"][0]
        evaluations = [e["payload"] for e in _events(result) if e["type"] == "evaluation"]
        realized_x = next(e["x"] for e in evaluations if e["eval_id"] == realized["eval_id"])
        np.testing.assert_allclose(realized_x, predicted_point, atol=1e-12)
        self.assertEqual(result.nfev, 1 + 7 + 1)

    def test_preview_spends_nothing_and_records_no_decision(self) -> None:
        f, x0 = _rotated_ellipsoid()
        runner = Recorder([("preview_model", {"model": "linear"}),
                           ("preview_model", {"model": "mfn_quadratic"})])
        result, counting = _run(runner, f, x0)
        self.assertEqual(counting.calls, 1)
        self.assertEqual(result.nfev, 1)
        self.assertEqual([e for e in _events(result) if e["type"] == "decision"], [])


class SituationTests(unittest.TestCase):
    def test_situation_reports_budget_progress_and_readiness(self) -> None:
        f, x0 = _rotated_ellipsoid()
        runner = Recorder([("run_trust_region", {"max_evaluations": 12}), ("get_situation", {})])
        result, _ = _run(runner, f, x0)
        spent = runner.results[0]["evaluations"]
        situation = runner.results[1]["data"]
        self.assertEqual(situation["budget"]["used"], 1 + spent)
        self.assertEqual(situation["budget"]["remaining"], 40 - 1 - spent)
        self.assertEqual(situation["campaigns"][0]["kind"], "run_trust_region")
        self.assertIn("run_trust_region", situation["readiness"])
        self.assertIn("newton_jump", situation["readiness"])
        self.assertIn("trust_region", situation["scale"]["method_book"])
        self.assertIn("structure", situation["model"])
        self.assertTrue(situation["model"]["structure"]["quadratic"]["checked"])
        json.dumps(situation)


if __name__ == "__main__":
    unittest.main()


class RejectionPayloadTests(unittest.TestCase):
    """A refused campaign call carries enough to self-repair, and spends nothing."""

    def test_schema_rejection_names_shapes_and_a_valid_example(self) -> None:
        f, x0 = _rotated_ellipsoid()
        runner = Recorder([
            ("run_line_search", {"direction": "custom", "direction_vector": {"item": ["1", "0", "0"]},
                                 "max_evaluations": "abc"}),
            ("run_trust_region", {"npt": "huge"}),
        ])
        result, counting = _run(runner, f, x0)
        first, second = runner.results
        for report in (first, second):
            self.assertFalse(report["ok"])
            self.assertEqual(report["rejection_category"], "schema")
            self.assertIn("schema", report)
            self.assertIn("valid_example", report)
            self.assertIn("received_shapes", report)
        self.assertEqual(first["received_shapes"]["max_evaluations"], "string")
        self.assertIn("coercions_applied", first)  # the vector wrapper was unwrapped before validation
        self.assertIn("must be one of", second["error"])
        self.assertEqual(counting.calls, 1)
        self.assertEqual(result.invalid_action_count, 2)

    def test_precondition_rejection_lists_preconditions(self) -> None:
        f, x0 = _rotated_ellipsoid()
        runner = Recorder([("run_line_search", {"direction": "last_successful_step"})])
        result, counting = _run(runner, f, x0)
        report = runner.results[0]
        self.assertFalse(report["ok"])
        self.assertEqual(report["rejection_category"], "precondition")
        self.assertIn("preconditions", report)
        self.assertEqual(counting.calls, 1)

    def test_unknown_campaign_name_is_a_structured_unknown_tool(self) -> None:
        f, x0 = _rotated_ellipsoid()
        runner = Recorder([("run_gradient_descent", {"max_evaluations": 3})])
        result, counting = _run(runner, f, x0)
        report = runner.results[0]
        self.assertFalse(report["ok"])
        self.assertEqual(report["rejection_category"], "unknown_tool")
        self.assertIn("run_trust_region", report["known_tools"])
        self.assertEqual(counting.calls, 1)


class TrustRegionResolutionTests(unittest.TestCase):
    """The resolution rules.

    1. NEWUOA's end-of-resolution test: an unsuccessful step no longer than
       rho from a compact set reduces rho instead of stepping at delta = rho
       until the stall limit (observed on a badly scaled quadratic: a whole
       30-evaluation slice at the initial radius with every ratio negative).
    2. A set that collapsed around a new resolution evicts its FAR points
       first (observed: eighteen consecutive "degenerate interpolation set"
       steps replacing the near point on a two-dimensional cliff).
    3. The consistency stop is suppressed once a jump from this incumbent
       already failed with this sample, so a strategist is never handed a
       jump the kernel refuses.
    """

    def test_cliff_slice_never_repeats_failures_at_the_resolution(self) -> None:
        def cliff(x):
            x = np.asarray(x, dtype=float)
            u = x[0] - x[1]
            return float(np.exp(20.0 * u) - u + 1e-4 * (x[0] - 3.0) ** 2)

        runner = Recorder([("run_trust_region", {"max_evaluations": 30})])
        _, _ = _run(runner, cliff, [0.0, -0.1], maxfev=40)
        report = runner.results[0]
        self.assertTrue(report["ok"], report)
        self.assertGreaterEqual(report["summary"]["rho_reductions"], 1, report["summary"])
        longest = run = 0
        for item in report["steps"]:
            if item.get("label") == "rho_reduce":
                run = 0
            elif item.get("label") == "tr_step" and not item.get("improved") \
                    and item.get("delta") is not None and item.get("rho") is not None \
                    and item["delta"] <= item["rho"] * (1 + 1e-12):
                run += 1
                longest = max(longest, run)
            elif item.get("label") == "tr_step" and item.get("improved"):
                run = 0
        self.assertLessEqual(longest, 3, report["steps"])

    def test_degenerate_set_evicts_far_points_first(self) -> None:
        # Exponential wall next to a very flat valley (cliff-like): the
        # region collapses after the wall breaks the model, leaving a set
        # spread over thousands of radii.
        def cliff(x):
            x = np.asarray(x, dtype=float)
            u = x[0] - x[1]
            return float(np.exp(20.0 * u) - u + 1e-4 * (x[0] - 3.0) ** 2)

        runner = Recorder([("run_trust_region", {"max_evaluations": 60})] * 3)
        result, _ = _run(runner, cliff, [0.0, -0.1], maxfev=100, max_evals_per_method_call=None)
        decisions = [e["payload"] for e in _events(result) if e["type"] == "decision"]
        degenerate = 0
        longest = 0
        for decision in decisions:
            reason = str((decision.get("annotations") or {}).get("reason", ""))
            if reason == "degenerate interpolation set":
                degenerate += 1
                longest = max(longest, degenerate)
            else:
                degenerate = 0
        self.assertLessEqual(longest, 3, "geometry loop on a degenerate set")
        # Whenever a far point existed, the far point was the one replaced.
        for decision in decisions:
            note = decision.get("annotations") or {}
            if note.get("reason") == "degenerate set with a far point":
                self.assertGreater(float(note["far_distance_over_delta"]), 2.0)

    def test_consistency_stop_is_suppressed_after_a_failed_jump(self) -> None:
        # A quartic bowl: the whole-sample quadratic can look consistent on
        # a small sample, the jump fails, and the region must go on working
        # rather than stop again for a jump the kernel would refuse.
        def quartic(x):
            x = np.asarray(x, dtype=float)
            return float(np.sum(x ** 2) + 3.0 * np.sum(x ** 4) + 1.0)

        calls = [("run_trust_region", {"max_evaluations": 12})] * 3 + [("newton_jump", {})] + \
                [("run_trust_region", {"max_evaluations": 12})] * 2
        runner = Recorder(calls)
        _, _ = _run(runner, quartic, [0.9, -0.8], maxfev=80)
        jump = next((r for r in runner.results if r.get("campaign") == "newton_jump" or r.get("kind") == "newton_jump"), None)
        for report in runner.results:
            if report.get("ok") and report.get("kind") == "run_trust_region" and jump is not None \
                    and report["campaign_id"] > jump.get("campaign_id", 0) and not jump.get("summary", {}).get("improved", True):
                # After a failed jump from the same incumbent, no zero-cost
                # consistency stop.
                self.assertFalse(report["stop_reason"] == "quadratic_consistent" and report["evaluations"] == 0, report)


    def test_one_more_point_does_not_rearm_a_refuted_consistency_stop(self) -> None:
        # Keyed on the sample size, the stop came back after every single
        # evaluation: the region stopped with zero evaluations on each slice
        # while the strategist did not jump again from the same incumbent,
        # and the run finalized with most of its budget left.
        from types import SimpleNamespace

        from nexteval.engine.methods import TrustRegionMethod

        method = TrustRegionMethod.__new__(TrustRegionMethod)
        method._book_newton = {"improved": False, "from_eval_id": 7, "sample_count": 10}

        def snapshot(incumbent: int, distinct: int):
            return SimpleNamespace(
                history=SimpleNamespace(best=lambda: SimpleNamespace(eval_id=incumbent)),
                numerics=SimpleNamespace(distinct_count=lambda: distinct))

        self.assertTrue(method._jump_already_failed(snapshot(7, 10)))
        self.assertTrue(method._jump_already_failed(snapshot(7, 11)))
        self.assertFalse(method._jump_already_failed(snapshot(8, 11)))
        method._book_newton = {"improved": True, "from_eval_id": 7, "sample_count": 10}
        self.assertFalse(method._jump_already_failed(snapshot(7, 11)))


class NewtonChainTests(unittest.TestCase):
    def test_single_jump_is_the_default_and_unchanged(self) -> None:
        f, x0 = _rotated_ellipsoid()
        runner = Recorder([("run_trust_region", {"max_evaluations": 12}),
                           ("newton_jump", {"model": "quadratic"})])
        _, _ = _run(runner, f, x0, maxfev=60)
        report = runner.results[1]
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["evaluations"], 1)
        self.assertEqual(report["summary"]["jumps"], 1)
        self.assertEqual(report["stop_reason"], "evaluation_cap")
        self.assertAlmostEqual(report["f_best_after"], 1.5, places=9)

    def test_chain_converges_where_one_clipped_jump_lands_short(self) -> None:
        # An ill-conditioned quadratic whose minimiser lies beyond the step
        # guard from the start: the first jump is clipped and lands short,
        # the refit moves on, and the chain stops itself when a jump no
        # longer improves.
        rng = np.random.default_rng(5)
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        weights = np.array([1.0, 30.0, 900.0])
        shift = np.array([40.0, -35.0, 25.0])

        def f(x):
            z = q @ (np.asarray(x, dtype=float) - shift)
            return float(np.dot(weights * z, z)) + 2.0

        runner = Recorder([("run_trust_region", {"max_evaluations": 14}),
                           ("newton_jump", {"model": "quadratic", "max_evaluations": 12})])
        # The guard must clip the first jump: 20 x a radius of 0.1.
        _, counting = _run(runner, f, [0.0, 0.0, 0.0], maxfev=60, max_step_multiplier=20.0,
                           rhobeg=0.1)
        report = runner.results[1]
        self.assertTrue(report["ok"], report)
        self.assertGreater(report["summary"]["jumps"], 1, report["summary"])
        self.assertGreaterEqual(report["summary"]["improvements"], 2)
        self.assertIn(report["stop_reason"], ("jumped", "jump_failed", "converged"))
        self.assertEqual(report["evaluations"], report["summary"]["jumps"])
        self.assertLess(report["f_best_after"], 0.01 * report["f_best_before"] + 2.0)
        chain = report["summary"]["chain"]
        self.assertEqual(len(chain), report["summary"]["jumps"])
        self.assertTrue(chain[0]["clipped"])

    def test_chain_stops_at_the_first_failed_jump_on_a_non_quadratic(self) -> None:
        def quartic(x):
            x = np.asarray(x, dtype=float)
            return float(np.sum(x ** 2) + 3.0 * np.sum(x ** 4) + 1.0)

        runner = Recorder([("run_trust_region", {"max_evaluations": 12}),
                           ("newton_jump", {"model": "auto", "max_evaluations": 10})])
        _, _ = _run(runner, quartic, [0.9, -0.8], maxfev=60)
        report = runner.results[1]
        self.assertTrue(report["ok"], report)
        self.assertLessEqual(report["evaluations"], 10)
        if report["stop_reason"] == "jump_failed":
            self.assertFalse(report["summary"]["improved"])
            self.assertFalse(report["summary"]["chain"][-1]["improved"])
        self.assertIn(report["stop_reason"], ("jumped", "jump_failed", "converged",
                                              "model_not_positive_definite", "no_model"))

    def test_regularised_newton_step_is_positive_definite_to_resolution(self) -> None:
        from nexteval.numerics.structure import CURVATURE_RESOLUTION, newton_step

        hessian = np.diag([1e6, 1.0, -1e-6])  # noise-level negative eigenvalue
        gradient = np.array([1e6, 1.0, 1.0])
        solved = newton_step(gradient, hessian)
        self.assertTrue(solved["positive_definite"])
        self.assertTrue(solved["regularised"])
        self.assertTrue(np.all(np.isfinite(solved["step"])))
        # The resolved directions take the exact Newton step.
        self.assertAlmostEqual(float(solved["step"][0]), -1.0, places=9)
        self.assertAlmostEqual(float(solved["step"][1]), -1.0, places=9)
        # The unresolved direction is damped to the floor, never divided by noise.
        floor = CURVATURE_RESOLUTION * 1e6
        self.assertAlmostEqual(float(solved["step"][2]), -1.0 / floor, places=6)
        indefinite = newton_step(gradient, np.diag([1e6, 1.0, -1.0]))
        self.assertFalse(indefinite["positive_definite"])
        self.assertIsNone(indefinite["step"])


class SituationObservationTests(unittest.TestCase):
    def test_situation_reports_the_quadratic_check_and_the_decision_history(self) -> None:
        f, x0 = _rotated_ellipsoid()
        runner = Recorder([("run_trust_region", {"max_evaluations": 8}),
                           ("get_situation", {})])
        _, _ = _run(runner, f, x0, maxfev=40)
        data = runner.results[1]["data"]
        check = data["model"]["quadratic_check"]
        self.assertEqual(check["points_needed"], 11)  # (3+1)(3+2)/2 + 1
        self.assertEqual(check["distinct_points"], 9)
        self.assertEqual(check["missing_points"], 2)
        self.assertTrue(check["reachable_within_budget"])
        self.assertEqual(data["budget"]["invalid_calls_so_far"], 0)
        history = data["campaigns"]
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["parameters"]["max_evaluations"], 8)
        self.assertIn(history[0]["phase"], ("building", "progressing", "resolving", "stalled"))
        mfn = data["model"]["mfn_quadratic"]
        self.assertIn("positive_definite", mfn)
        if mfn.get("positive_definite"):
            self.assertIn("newton_distance_over_radius", mfn)
            self.assertIn("anisotropy", mfn)

    def test_trust_region_report_carries_a_factual_phase(self) -> None:
        f, x0 = _rotated_ellipsoid()
        runner = Recorder([("run_trust_region", {"max_evaluations": 4})])
        _, _ = _run(runner, f, x0, maxfev=40)
        summary = runner.results[0]["summary"]
        self.assertEqual(summary["phase"], "building")
        self.assertIn("improved_recently", summary)
        self.assertIn("recent_ratios", summary)
        self.assertIn("at_resolution_floor", summary)
        for word in ("should", "recommend", "must"):
            self.assertNotIn(word, json.dumps(summary).lower())
