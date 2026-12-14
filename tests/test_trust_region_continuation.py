"""Pausing a trust-region campaign at its evaluation cap and resuming it does
not change the points it proposes.

A campaign that stops at its cap is a PAUSE. When the next campaign of the
family has the same method-defining parameters and nothing happened in
between, the numerical state and the random stream continue. Everything else
(reset, changed parameters, an intervening method or action, a method's own
stop) takes the rebuild path, unchanged from before. Offline, deterministic.
"""
from __future__ import annotations

import dataclasses
import json
import tempfile
import unittest
import warnings
from unittest.mock import patch

import numpy as np

from nexteval.engine.method_book import MethodBook
from nexteval.engine.methods import MethodStep, MethodStop, TrustRegionMethod
from tests.continuation_support import OBJECTIVES, solve, trust

PRIVATE_WORDS = ("rng_state", "bit_generator", "last_model", "recent_accuracy",
                 "pending_geometry", "pending_stop", "consistency_check_at")


class Base(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="nexteval-continuation-")
        self.addCleanup(directory.cleanup)
        self.root = directory.name
        catcher = warnings.catch_warnings()
        catcher.__enter__()
        self.addCleanup(catcher.__exit__, None, None, None)
        warnings.simplefilter("ignore")

    def run_script(self, calls, name, **options):
        run = solve(calls, name, tempfile.mkdtemp(dir=self.root), **options)
        self.assertIsNone(run.result.runner_error)
        # Every real call is one ledger record, whatever the slicing.
        self.assertEqual(run.result.nfev, len(run.observations))
        self.assertEqual(run.result.nfev, run.result.ledger_length)
        return run

    def without_continuation(self, calls, name, **options):
        """The same script with exact continuation switched off."""

        with patch.object(MethodBook, "get_private", lambda book, family: None):
            return self.run_script(calls, name, **options)

    def assert_same_path(self, part, whole):
        self.assertEqual(part.observations, whole.observations)
        self.assertEqual(part.public_state(), whole.public_state())


class SlicingTests(Base):
    def test_slices_follow_the_unsplit_path(self):
        for name in OBJECTIVES:
            for noisy in (False, True):
                for extra in ({}, {"stall_limit": 200}):
                    whole = self.run_script([trust(40, **extra)], name, noisy=noisy)
                    self.assertEqual(whole.modes, ["fresh"])
                    for slices in ([20, 20], [10] * 4, [1] * 40):
                        with self.subTest(name=name, noisy=noisy, extra=extra, slices=slices):
                            part = self.run_script([trust(cap, **extra) for cap in slices],
                                                   name, noisy=noisy)
                            self.assert_same_path(part, whole)
                            self.assertEqual(part.modes[0], "fresh")
                            self.assertEqual(set(part.modes[1:]), {"exact"})

    def test_the_frozen_behaviour_did_depend_on_slicing(self):
        # Guards the tests above against passing for a trivial reason.
        whole = self.run_script([trust(40)], "curved_valley", noisy=True)
        part = self.without_continuation([trust(10)] * 4, "curved_valley", noisy=True)
        self.assertEqual(set(part.modes[1:]), {"rebuild"})
        self.assertNotEqual(part.observations, whole.observations)

    def test_extreme_fit_guard_is_recomputed_after_a_pause(self):
        observed = []
        observe = TrustRegionMethod.observe

        def spy(method, step, applied, snapshot):
            observed.append((snapshot.nfev - 1, method._fit_had_extreme))
            return observe(method, step, applied, snapshot)

        with patch.object(TrustRegionMethod, "observe", spy):
            whole = self.run_script([trust(40)], "curved_valley", outlier_at=3)
        cuts = [used for used, extreme in observed if extreme and used < len(whole.observations) - 1]
        self.assertTrue(cuts, "the fixture must cross an extreme-fit boundary")
        for cut in sorted({cuts[0], cuts[-1]}):
            with self.subTest(cut=cut):
                part = self.run_script([trust(cut), trust(40 - cut)], "curved_valley",
                                       outlier_at=3)
                self.assertEqual(part.modes, ["fresh", "exact"])
                self.assert_same_path(part, whole)

    def boundary_states(self, name, **options):
        seen = []
        finish = TrustRegionMethod.finish

        def spy(method, book, snapshot):
            seen.append({"campaign_evaluations": int(snapshot.nfev) - 1,
                         "ended_by": method.ended_by, "failures": method.failures,
                         "pending": method._pending_geometry_check,
                         "accuracy": len(method._recent_accuracy)})
            return finish(method, book, snapshot)

        with patch.object(TrustRegionMethod, "finish", spy):
            self.run_script([trust(1)] * 40, name, **options)
        return [state for state in seen if state["ended_by"] == "evaluation_cap"]

    def test_pending_geometry_and_a_failure_streak_cross_the_boundary(self):
        states = self.boundary_states("curved_valley", noisy=True)
        pending = [s["campaign_evaluations"] for s in states if s["pending"]]
        streak = [s["campaign_evaluations"] for s in states if s["failures"] >= 2]
        accuracy = [s["campaign_evaluations"] for s in states if s["accuracy"] >= 2]
        self.assertTrue(pending and streak and accuracy, (pending, streak, accuracy))
        whole = self.run_script([trust(40)], "curved_valley", noisy=True)
        for cut in sorted({pending[0], pending[-1], streak[0], accuracy[0]}):
            with self.subTest(cut=cut):
                part = self.run_script([trust(cut), trust(40 - cut)], "curved_valley",
                                       noisy=True)
                self.assert_same_path(part, whole)
                self.assertEqual(part.modes, ["fresh", "exact"])

    def test_the_default_stall_limit_fires_at_the_same_evaluation(self):
        # The stall streak under slicing; on the noisy fixture the region
        # would otherwise stop shrinking at its noise floor and never stall.
        with patch.object(TrustRegionMethod, "_resolution_gate", lambda method, snapshot: "reduce"):
            self._stall_limit_fires_at_the_same_evaluation()

    def _stall_limit_fires_at_the_same_evaluation(self):
        name, options = "rotated_quadratic", {"noisy": True}
        whole = self.run_script([trust(40)], name, **options)
        self.assertEqual(whole.reports[-1]["stop_reason"], "stalled")
        spent = whole.result.nfev - 1
        self.assertLess(spent, 40)
        states = {s["campaign_evaluations"]: s for s in self.boundary_states(name, **options)}
        cuts = [cut for cut in (spent - 5, spent - 2) if states[cut]["failures"] >= 1]
        self.assertTrue(cuts, states)
        for cut in cuts:
            with self.subTest(cut=cut):
                part = self.run_script([trust(cut), trust(40 - cut)], name, **options)
                self.assertEqual(part.reports[-1]["stop_reason"], "stalled")
                self.assert_same_path(part, whole)
                old = self.without_continuation([trust(cut), trust(40 - cut)], name, **options)
                self.assertNotEqual(old.observations, whole.observations)

    def test_a_stop_reached_on_the_capped_step_is_reported_by_the_next_slice(self):
        with patch.object(TrustRegionMethod, "_resolution_gate", lambda method, snapshot: "reduce"):
            self._stop_reached_on_the_capped_step_is_reported_by_the_next_slice()

    def _stop_reached_on_the_capped_step_is_reported_by_the_next_slice(self):
        name, options = "rotated_quadratic", {"noisy": True}
        whole = self.run_script([trust(40)], name, **options)
        spent = whole.result.nfev - 1
        part = self.run_script([trust(spent), trust(40 - spent)], name, **options)
        self.assertEqual([r["stop_reason"] for r in part.reports], ["evaluation_cap", "stalled"])
        self.assertEqual(part.reports[-1]["evaluations"], 0)
        self.assertEqual(part.modes, ["fresh", "exact"])
        self.assert_same_path(part, whole)

    def test_a_pause_at_the_radius_floor_keeps_the_campaign_scale(self):
        name, options = "rotated_quadratic", {"noisy": True, "rhoend": 1e-3}
        whole = self.run_script([trust(40)], name, **options)
        one = self.run_script([trust(1)] * 40, name, **options)
        floor = [i + 1 for i, report in enumerate(one.reports[:-1])
                 if report["at_resolution_floor"] and report["stop_reason"] == "evaluation_cap"]
        self.assertTrue(floor, [r["at_resolution_floor"] for r in one.reports])
        cut = floor[0]
        self.assertLess(cut, whole.result.nfev - 1)
        part = self.run_script([trust(cut), trust(40 - cut)], name, **options)
        self.assertTrue(part.reports[0]["at_resolution_floor"])
        self.assertNotIn("scale_reference_escaped", part.reports[1])
        self.assertEqual(part.modes, ["fresh", "exact"])
        self.assert_same_path(part, whole)
        self.assert_same_path(one, whole)
        old = self.without_continuation([trust(cut), trust(40 - cut)], name, **options)
        self.assertIn("scale_reference_escaped", old.reports[1])


class BoundaryRuleTests(Base):
    def test_restating_a_default_is_not_a_parameter_change(self):
        whole = self.run_script([trust(40)], "curved_valley", noisy=True)
        part = self.run_script([trust(20), trust(20, stall_limit=5, npt="auto")],
                               "curved_valley", noisy=True)
        self.assertEqual(part.modes, ["fresh", "exact"])
        self.assert_same_path(part, whole)

    def rebuilt(self, calls, name, word, *, index=-1, mode="rebuild", **options):
        run = self.run_script(calls, name, stop_on_method_stop=False, **options)
        receipt = run.campaigns[index]["continuation_receipt"]
        self.assertEqual(receipt["mode"], mode, receipt)
        self.assertIn(word, receipt["reason"])
        old = self.without_continuation(calls, name, stop_on_method_stop=False, **options)
        # Outside an exact pause/resume nothing changed.
        self.assertEqual(run.observations, old.observations)
        self.assertEqual(run.public_state(), old.public_state())
        return run

    def test_changed_parameters_rebuild(self):
        for extra, word in (({"stall_limit": 9}, "stall_limit"), ({"npt": "minimal"}, "npt"),
                            ({"resolution_floor": 1e-3}, "resolution_floor")):
            with self.subTest(extra=extra):
                self.rebuilt([trust(20), trust(20, **extra)], "curved_valley", word, noisy=True)

    def test_an_interleaved_method_rebuilds(self):
        run = self.rebuilt([trust(15), ("run_coordinate_search", {"max_evaluations": 4}),
                            trust(15)], "curved_valley", "intervened", noisy=True)
        self.assertEqual(run.modes[0], "fresh")

    def test_an_interleaved_single_action_rebuilds(self):
        action = ("execute_action", {"tool": "poll_set", "parameters": {},
                                     "rationale": "one probe between slices"})
        run = self.run_script([trust(15), action, trust(15)], "curved_valley", noisy=True,
                              stop_on_method_stop=False)
        if run.reports[1].get("ok"):
            self.assertEqual(run.modes, ["fresh", "rebuild"])
            self.assertIn("intervened", run.campaigns[-1]["continuation_receipt"]["reason"])
        else:  # a rejected action spends nothing and changes nothing
            self.assertEqual(run.modes, ["fresh", "exact"])

    def test_an_explicit_reset_uses_no_saved_state(self):
        self.rebuilt([trust(20), trust(20, continuation="reset")], "curved_valley",
                     "explicit reset", mode="reset", noisy=True)

    def test_a_method_stop_is_not_a_pause(self):
        following = TrustRegionMethod.next

        def local_stop(method, snapshot):
            # Test the lifecycle rule independently of BLAS roundoff or how
            # quickly a particular objective reaches its resolution floor.
            if snapshot.nfev >= 4:
                return MethodStop("resolution_floor", {})
            return following(method, snapshot)

        with patch.object(TrustRegionMethod, "next", local_stop):
            run = self.rebuilt([trust(40), trust(1)], "rotated_quadratic", "resolution_floor")
        self.assertEqual(run.reports[0]["stop_reason"], "resolution_floor")
        self.assertEqual(run.reports[0]["evaluations"], 3)
        self.assertEqual(run.modes, ["fresh", "rebuild"])

    def test_no_progress_is_not_a_pause_and_a_pause_never_has_idle_steps(self):
        following = TrustRegionMethod.next

        def stuck(method, snapshot):
            step = following(method, snapshot)
            if isinstance(step, MethodStep) and snapshot.nfev >= 6:
                first = np.asarray(snapshot.history.records()[0].x, dtype=float)
                return dataclasses.replace(step, points=(first,))
            return step

        options = {"cache_evaluations": True, "objective_noise": "none",
                   "stop_on_method_stop": False}
        with patch.object(TrustRegionMethod, "next", stuck):
            run = self.run_script([trust(20), trust(5)], "curved_valley", **options)
        self.assertEqual(run.reports[0]["stop_reason"], "no_progress")
        self.assertEqual(run.result.nfev, 6)
        receipt = run.campaigns[1]["continuation_receipt"]
        self.assertEqual(receipt["mode"], "rebuild")
        self.assertIn("no_progress", receipt["reason"])
        # The cap is counted in fresh evaluations, so a pause at the cap
        # always follows a fresh one: the idle guard has nothing to carry.
        sliced = self.run_script([trust(1)] * 40, "curved_valley", noisy=True)
        for campaign in sliced.campaigns:
            if campaign["stop_reason"] == "evaluation_cap":
                self.assertFalse(campaign["steps"][-1]["cache_hit"])


class ReadTests(Base):
    READS = (("get_situation", {}), ("get_state", {}),
             ("preview_model", {"model": "mfn_quadratic"}), ("preview_model", {"model": "auto"}))

    def test_reads_between_slices_do_not_change_the_path(self):
        whole = self.run_script([trust(40)], "curved_valley", noisy=True)
        calls = []
        for _ in range(4):
            calls.extend(self.READS)
            calls.append(trust(10))
        part = self.run_script(calls, "curved_valley", noisy=True)
        reads = [r for r in part.reports if "stop_reason" not in r]
        self.assertEqual(len(reads), 16)
        self.assertTrue(all(r.get("ok") for r in reads), [r for r in reads if not r.get("ok")])
        self.assert_same_path(part, whole)
        self.assertEqual(part.modes, ["fresh", "exact", "exact", "exact"])

    def test_private_state_never_reaches_the_agent(self):
        calls = []
        for _ in range(3):
            calls.extend(self.READS)
            calls.append(trust(8))
        run = self.run_script(calls, "quartic", noisy=True)
        visible = json.dumps([run.reports, run.summary.get("method_book")], default=str)
        for word in PRIVATE_WORDS:
            self.assertNotIn(word, visible)
        self.assertNotIn("continuation_receipt", json.dumps(run.reports, default=str))
        self.assertIn("continuation_receipt", run.campaigns[-1])


class MethodBookTests(unittest.TestCase):
    def test_private_state_is_separate_and_dropped_with_its_entry(self):
        book = MethodBook()
        book.put("trust_region", {"delta": 1.0})
        book.put_private("trust_region", ("state",))
        self.assertEqual(book.get_private("trust_region"), ("state",))
        self.assertEqual(book.get("trust_region"), {"delta": 1.0})
        self.assertNotIn("state", json.dumps(book.view()))
        book.put("trust_region", {"delta": 2.0})      # a new entry is a new campaign
        self.assertIsNone(book.get_private("trust_region"))
        book.put_private("trust_region", ("state",))
        book.forget("trust_region")
        self.assertIsNone(book.get_private("trust_region"))
        book.put_private("trust_region", ("state",))
        book.put_private("trust_region", None)
        self.assertIsNone(book.get_private("trust_region"))
        with self.assertRaises(ValueError):
            book.put_private("unknown", ("state",))


if __name__ == "__main__":
    unittest.main()
