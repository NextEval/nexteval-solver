"""The task-agent lifecycle contract, pinned on real transitions.

Three defects, each reproduced here:

1. the kernel radius reaching ``rhoend`` returned status 2 and ended the
   whole task with budget left, although a resolution floor is a fact about
   one method at one scale and the strategist had other methods to try;
2. every gateway call after a hard termination was refused, including
   ``get_state``, ``read_history`` and ``finalize``, so a harness could not
   read the final state or close its session idempotently;
3. a runner returning ``{"stop": "provider-error"}`` after a settled action
   was reported as status 7, "Agent finalized the episode", success=True.

Every test here drives the public runner/gateway surface with a scripted
runner and a counted objective; none edits private status. What is asserted
is the transition: floor -> read -> another method -> finalize; budget ->
reads/finalize with zero new evaluations; failure report -> failure status
with the ledger exactly as produced.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nexteval import minimize
from nexteval.engine.episode import DFOTaskEnvironment, classify_runner_stop


class Recorder:
    """Scripted runner: every gateway result is kept for the assertions."""

    def __init__(self, script, *, report=None, raise_after=None):
        self.script = list(script)
        self.report = {"stop": "completed"} if report is None else report
        self.raise_after = raise_after
        self.results: list[dict] = []

    def describe(self):
        return {"harness_id": "lifecycle-test", "harness_version": "1", "contract": "test/1"}

    def run(self, task, gateway):
        for name, arguments in self.script:
            gateway.begin_turn()
            self.results.append(gateway.call(name, arguments))
        if self.raise_after is not None:
            raise self.raise_after
        return self.report


class Counted:
    def __init__(self, fn):
        self.fn = fn
        self.calls = 0

    def __call__(self, x):
        self.calls += 1
        return self.fn(x)


ACT = ("execute_action", {"tool": "poll_set", "parameters": {"count": 1}, "rationale": "sample"})
FINALIZE = ("finalize", {"reason": "test"})
X0 = np.array([1.0, 2.0])


def _run(runner, fn, **options):
    counted = Counted(fn)
    result = minimize(counted, X0, runner=runner, toolset="nexteval.toolset/1",
                      options={"maxfev": 40, "seed": 1, "return_evaluation_history": True, **options})
    return result, counted


def _summary(result):
    return json.loads((Path(result.trace_path) / "summary.json").read_text())


def _events(result):
    text = (Path(result.trace_path) / "events.jsonl").read_text()
    return [json.loads(line) for line in text.splitlines() if line.strip()]


# --------------------------------------------------------------- floor
class FloorIsMethodLocalTests(unittest.TestCase):
    """A resolution floor ends the campaign that reached it, not the task."""

    def test_constant_objective_floor_read_switch_method_finalize(self):
        runner = Recorder([
            ("run_poll_sweep", {"max_evaluations": 20}),
            ("get_state", {}),
            # A larger step than the poll's frame, so the second method
            # proposes fresh points rather than re-reading the cache.
            ("run_coordinate_search", {"max_evaluations": 4, "length": 2.0}),
            ("get_state", {}),
            FINALIZE,
        ])
        result, counted = _run(runner, lambda x: 1.0, rhobeg=1.0, rhoend=0.75)
        floor, state, other, state_after, done = runner.results

        self.assertTrue(floor["ok"], floor)
        self.assertIn(floor["stop_reason"], ("length_floor", "radius_floor"))
        self.assertTrue(floor["at_resolution_floor"])
        self.assertNotIn("terminated", floor, "the floor must not end the task")

        self.assertTrue(state["ok"])
        self.assertTrue(state["data"]["at_resolution_floor"])
        self.assertGreater(state["data"]["remaining_objective_evaluations"], 0)

        self.assertTrue(other["ok"], other)
        self.assertGreaterEqual(other["evaluations"], 1, "the new method must spend")
        self.assertEqual(other["scale_reference_escaped"]["to"], 1.0,
                         "a campaign started at the floor references the initial radius")
        self.assertFalse(other["at_resolution_floor"])
        self.assertFalse(state_after["data"]["at_resolution_floor"])

        self.assertTrue(done["ok"])
        self.assertEqual(done["status"], 7)
        self.assertEqual(result.status, 7)
        self.assertEqual(result.nfev, counted.calls)
        self.assertEqual(result.nfev, result.ledger_length)
        self.assertEqual(result.nfev, 1 + floor["evaluations"] + other["evaluations"])

    def test_single_step_collapse_keeps_the_task_open(self):
        runner = Recorder([ACT] * 8 + [
            ("get_state", {}),
            ("run_coordinate_search", {"max_evaluations": 4, "length": 2.0}),
            FINALIZE,
        ])
        result, counted = _run(runner, lambda x: 1.0, rhobeg=1.0, rhoend=0.25)
        steps = runner.results[:8]
        for step in steps:
            self.assertTrue(step["ok"], step)
            self.assertNotIn("terminated", step, "a collapsed radius must not return status 2 here")
        state = runner.results[8]["data"]
        self.assertTrue(state["at_resolution_floor"])
        self.assertEqual(state["search_scale"], 0.25)
        campaign = runner.results[9]
        self.assertTrue(campaign["ok"], campaign)
        self.assertGreaterEqual(campaign["evaluations"], 1)
        self.assertEqual(result.status, 7)
        self.assertEqual(result.nfev, counted.calls)

    def test_explicit_method_scale_is_not_blocked_by_shared_radius_floor(self):
        runner = Recorder([("run_poll_sweep", {"max_evaluations": 4, "length": 4.0}), FINALIZE])
        result, counted = _run(runner, lambda x: float(x @ x), rhobeg=0.5, rhoend=0.5, maxfev=20)
        campaign = runner.results[0]
        self.assertTrue(campaign["ok"], campaign)
        self.assertGreater(campaign["evaluations"], 0)
        self.assertNotIn("terminated", campaign)
        self.assertEqual(result.nfev, counted.calls)
        self.assertEqual(result.nfev, 1 + campaign["evaluations"])
        self.assertNotEqual(result.status, 2)

    def test_noisy_flat_history_is_not_a_global_convergence(self):
        # The floor path, with the region's noise gate out of the way (see
        # the next test for what the region does once it sees the noise).
        from unittest.mock import patch

        from nexteval.engine.methods import TrustRegionMethod

        with patch.object(TrustRegionMethod, "_resolution_gate", lambda method, snapshot: "reduce"):
            self._noisy_flat_history_is_not_a_global_convergence()

    def _noisy_flat_history_is_not_a_global_convergence(self):
        rng = np.random.default_rng(0)

        def noisy(x):
            return 1.0 + 1e-3 * rng.standard_normal()

        runner = Recorder([
            ("run_trust_region", {"max_evaluations": 30}),
            ("get_situation", {}),
            ("run_poll_sweep", {"max_evaluations": 4, "length": 3.0}),
            FINALIZE,
        ])
        result, counted = _run(runner, noisy, rhobeg=1.0, rhoend=0.2, maxfev=60)
        region, situation, poll, done = runner.results
        self.assertTrue(region["ok"], region)
        self.assertIn(region["stop_reason"], ("radius_floor", "resolution_floor", "stalled"))
        self.assertTrue(region["at_resolution_floor"])
        self.assertNotIn("terminated", region)
        self.assertTrue(situation["data"]["scale"]["at_resolution_floor"])
        self.assertGreater(situation["data"]["budget"]["remaining"], 0)
        self.assertTrue(poll["ok"], poll)
        self.assertGreaterEqual(poll["evaluations"], 1)
        self.assertEqual(done["status"], 7)
        self.assertLess(result.nfev, 60)
        self.assertNotEqual(result.status, 2)
        self.assertEqual(result.nfev, counted.calls)

    def test_rhoend_restarts_remain_an_explicit_opt_in(self):
        runner = Recorder([
            ("run_poll_sweep", {"max_evaluations": 20}),
            ("run_poll_sweep", {"max_evaluations": 20}),
            ("run_coordinate_search", {"max_evaluations": 4, "length": 3.0}),
            FINALIZE,
        ])
        result, _ = _run(runner, lambda x: 1.0, rhobeg=1.0, rhoend=0.75, rhoend_restarts=1)
        first, second, switched, done = runner.results
        self.assertEqual(first["stop_reason"], "rhoend_restart",
                         "the opt-in kernel restart still fires first")
        self.assertTrue(second["ok"], second)
        self.assertIn(second["stop_reason"], ("length_floor", "resolution_floor", "no_progress"))
        self.assertGreater(second["remaining_objective_evaluations"], 0)
        self.assertNotIn("terminated", second, "once restarts are spent the floor is the agent's")
        self.assertTrue(switched["ok"])
        self.assertGreater(switched["evaluations"], 0)
        self.assertEqual(result.status, 7)
        self.assertNotEqual(result.status, 2)

    def test_state_reports_the_floor_without_a_verdict(self):
        runner = Recorder([("run_poll_sweep", {"max_evaluations": 20}), ("get_situation", {}), FINALIZE])
        _run(runner, lambda x: 1.0, rhobeg=1.0, rhoend=0.75)
        scale = runner.results[1]["data"]["scale"]
        self.assertTrue(scale["at_resolution_floor"])
        self.assertEqual(scale["rhoend"], 0.75)
        blob = json.dumps(runner.results[1]).lower()
        for verdict in ("converged", "optimal", "you should", "must finalize"):
            self.assertNotIn(verdict, blob)

    def test_rejected_campaign_does_not_change_scale_or_method_memory(self):
        runner = Recorder([
            ("run_poll_sweep", {"max_evaluations": 20}), ("get_situation", {}),
            ("run_line_search", {"direction": "last_successful_step"}),
            ("get_situation", {}), FINALIZE,
        ])
        _run(runner, lambda x: 1.0, rhobeg=1.0, rhoend=0.75)
        _, before, refused, after, _ = runner.results
        self.assertFalse(refused["ok"])
        self.assertEqual(before["data"]["scale"], after["data"]["scale"])
        for key in ("used", "remaining", "invalid_objective_evaluations"):
            self.assertEqual(before["data"]["budget"][key], after["data"]["budget"][key])
        self.assertEqual(after["data"]["budget"]["invalid_calls_so_far"],
                         before["data"]["budget"]["invalid_calls_so_far"] + 1)


# --------------------------------------------------------- termination
class HardTerminationTests(unittest.TestCase):
    """A hard stop blocks evaluations; it does not blind the agent."""

    def test_budget_reached_then_reads_and_finalize_spend_nothing(self):
        reads = [("get_state", {}), ("read_history", {"view": "recent", "k": 2}), FINALIZE]
        runner = Recorder([("run_poll_sweep", {"max_evaluations": 100})] + reads * 4
                          + [("run_poll_sweep", {"max_evaluations": 2}), ACT])
        with tempfile.TemporaryDirectory() as directory:
            result, counted = _run(runner, lambda x: float(x @ x), maxfev=6,
                                   trace="debug", run_dir=directory)
            summary = _summary(result)
            events = _events(result)
        campaign, *after = runner.results
        self.assertTrue(campaign["terminated"])
        self.assertEqual(campaign["status"], 1)

        # Zero new evaluations, whatever arrives afterwards.
        self.assertEqual(result.nfev, 6)
        self.assertEqual(counted.calls, 6)
        self.assertEqual(result.ledger_length, 6)
        self.assertEqual(result.status, 1, "the original terminal reason stands")
        self.assertEqual(result.fun, min(r["value"] for r in result.history if r["value"] is not None))

        states = [r for r in after if isinstance(r.get("data"), dict) and "search_scale" in r["data"]]
        histories = [r for r in after if r.get("kind") == "history"]
        finals = [r for r in after if r.get("already_terminated")]
        self.assertGreaterEqual(len(states), 2)
        self.assertGreaterEqual(len(histories), 2)
        self.assertEqual(len(finals), 4, "every finalize after the end is accepted, idempotently")
        for state in states:
            self.assertTrue(state["ok"])
            self.assertEqual(state["status"], 1)
            self.assertEqual(state["data"]["remaining_objective_evaluations"], 0)
        self.assertEqual({s["data"]["search_scale"] for s in states}, {states[0]["data"]["search_scale"]},
                         "reads must not move the kernel scale")
        for final in finals:
            self.assertTrue(final["ok"])
            self.assertEqual(final["status"], 1)
            self.assertEqual(final["f_best"], result.fun)

        # Sampling tools are refused with the original reason, spend nothing.
        for refused in after[-2:]:
            self.assertFalse(refused["ok"])
            self.assertTrue(refused["terminated"])
            self.assertEqual(refused["status"], 1)
            self.assertIn("Maximum number of objective evaluations", refused["error"])

        # Bounded: 14 calls arrived after the end; only the allowance is
        # served in full and traced, the rest are counted, not logged.
        allowance = DFOTaskEnvironment.POST_TERMINATION_CALL_ALLOWANCE
        self.assertEqual(summary["post_termination_calls"], 14)
        traced = [e for e in events if e["type"] == "tool_call" and e["payload"].get("after_termination")]
        self.assertEqual(len(traced), allowance)
        self.assertEqual(summary["post_termination_rejected"], 4)
        self.assertEqual(summary["status"], 1)
        self.assertEqual(summary["tool_calls_used"], 1, "post-termination calls are counted apart")

    def test_finalize_after_the_tool_call_cap_is_idempotent(self):
        runner = Recorder([("get_state", {})] * 5 + [FINALIZE, FINALIZE])
        result, counted = _run(runner, lambda x: float(x @ x), task_max_tool_calls=3)
        capped = runner.results[3]
        self.assertFalse(capped["ok"])
        self.assertEqual(capped["status"], 3)
        for final in runner.results[-2:]:
            self.assertTrue(final["ok"])
            self.assertTrue(final["already_terminated"])
            self.assertEqual(final["status"], 3)
        self.assertEqual(result.status, 3)
        self.assertEqual(result.nfev, counted.calls, )
        self.assertEqual(result.nfev, 1)

    def test_explicit_finalize_keeps_its_reason_and_blocks_spending(self):
        runner = Recorder([ACT, ("finalize", {"reason": "first"}),
                           ("run_poll_sweep", {"max_evaluations": 4}),
                           ("finalize", {"reason": "second"}), ("get_state", {})])
        with tempfile.TemporaryDirectory() as directory:
            result, counted = _run(runner, lambda x: float(x @ x), trace="summary", run_dir=directory)
            summary = _summary(result)
        act, first, campaign, second, state = runner.results
        self.assertTrue(act["ok"])
        self.assertEqual(first["status"], 7)
        self.assertFalse(campaign["ok"])
        self.assertTrue(campaign["terminated"])
        self.assertTrue(second["already_terminated"])
        self.assertTrue(state["ok"])
        self.assertEqual(result.status, 7)
        self.assertEqual(result.nfev, counted.calls)
        self.assertEqual(result.nfev, 2, "the campaign after finalize spent nothing")
        self.assertEqual(summary["finalize_reason"], "first",
                         "a second finalize must not overwrite the recorded reason")

    def test_memory_writes_and_previews_are_refused_after_the_end(self):
        runner = Recorder([("run_poll_sweep", {"max_evaluations": 100}),
                           ("memory_write", {"key": "k", "value": "v"}),
                           ("preview_model", {"model": "mfn_quadratic"}),
                           ("read_manual", {"tool_id": "run_trust_region"})])
        _run(runner, lambda x: float(x @ x), maxfev=4)
        _, write, preview, manual = runner.results
        self.assertFalse(write["ok"])
        self.assertFalse(preview["ok"])
        self.assertEqual(write["rejection_category"], "terminated")
        self.assertTrue(manual["ok"], manual)


# ------------------------------------------------------- runner outcome
class RunnerOutcomeTests(unittest.TestCase):
    """A failure report is not a finalize; a finish is what the kernel saw."""

    def _failed_after_action(self, report=None, raise_after=None, **options):
        runner = Recorder([ACT], report=report, raise_after=raise_after)
        result, counted = _run(runner, lambda x: float(x @ x), **options)
        return result, counted

    def test_provider_error_report_after_a_settled_action(self):
        result, counted = self._failed_after_action(report={"stop": "provider-error"})
        self.assertEqual(result.status, 9)
        self.assertFalse(result.success)
        self.assertFalse(result.comparable_under_budget)
        self.assertIn("provider-error", result.runner_error)
        self.assertEqual(result.nfev, counted.calls)
        self.assertEqual(result.nfev, 2, "no evaluations after the failed action")
        self.assertEqual(result.fun, min(r["value"] for r in result.history))
        self.assertEqual(result.decisions_by_source, {"task-agent": 1},
                         "no evaluations after a failure")

    def test_harness_error_and_other_error_labels(self):
        for label in ("harness-error", "transport_error", "crashed", "cancelled", "provider-timeout"):
            with self.subTest(label=label):
                result, _ = self._failed_after_action(report={"stop": label})
                self.assertEqual(result.status, 9)
                self.assertFalse(result.success)

    def test_malformed_runner_report_preserves_incumbent(self):
        result, counted = self._failed_after_action(report=42)
        self.assertEqual(result.status, 9)
        self.assertFalse(result.success)
        self.assertEqual(result.nfev, counted.calls)
        self.assertEqual(result.nfev, 2)
        self.assertEqual(result.fun, min(r["value"] for r in result.history))

    def test_exception_and_report_paths_agree(self):
        reported, _ = self._failed_after_action(report={"stop": "provider-error"})
        raised, _ = self._failed_after_action(raise_after=RuntimeError("provider transport died"))
        for field in ("status", "nfev", "fun", "ledger_length", "decisions_by_source",
                      "success", "comparable_under_budget"):
            self.assertEqual(reported[field], raised[field], field)
        self.assertIsNotNone(reported.runner_error)
        self.assertIsNotNone(raised.runner_error)
        np.testing.assert_array_equal(reported.x, raised.x)

    def test_budget_exhausted_then_failure_keeps_the_kernel_reason(self):
        two = ("execute_action", {"tool": "poll_set", "parameters": {"count": 2}, "rationale": "s"})
        cases = {
            "report provider-error": dict(report={"stop": "provider-error"}),
            "report wall-timeout": dict(report={"stop": "wall-timeout"}),
            "exception": dict(raise_after=RuntimeError("session cleanup failed")),
        }
        outcomes = {}
        for label, kwargs in cases.items():
            with self.subTest(label=label):
                runner = Recorder([two], **kwargs)
                result, counted = _run(runner, lambda x: float(x @ x), maxfev=3)
                self.assertEqual(result.status, 1, "the budget ended the episode first")
                self.assertEqual(result.nfev, 3)
                self.assertEqual(counted.calls, 3)
                self.assertEqual(len(result.history), 3, "the numerical record is intact")
                self.assertEqual(result.fun, min(r["value"] for r in result.history))
                self.assertFalse(result.success)
                self.assertFalse(result.comparable_under_budget, "not a clean completion")
                self.assertEqual(result.decisions_by_source, {"task-agent": 1})
                outcomes[label] = (result.status, result.nfev, result.fun)
        self.assertEqual(len(set(outcomes.values())), 1, "all cleanup outcomes agree")

    def test_timeout_report_returns_the_ledger_minimum(self):
        runner = Recorder([ACT, ACT], report={"stop": "wall-timeout"})
        result, counted = _run(runner, lambda x: float(x @ x))
        self.assertEqual(result.status, 8)
        self.assertFalse(result.success)
        self.assertIsNone(result.runner_error)
        self.assertEqual(result.fun, min(r["value"] for r in result.history))
        self.assertEqual(result.nfev, counted.calls)
        self.assertEqual(result.nfev, 3, "no evaluations after the timeout report")
        self.assertEqual(result.decisions_by_source, {"task-agent": 2})

    def test_unknown_and_malformed_stop_labels_stay_truthful(self):
        two = ("execute_action", {"tool": "poll_set", "parameters": {"count": 2}, "rationale": "s"})
        with tempfile.TemporaryDirectory() as directory:
            unknown = Recorder([two], report={"stop": "custom-done"})
            result, _ = _run(unknown, lambda x: float(x @ x), maxfev=3,
                             trace="summary", run_dir=str(Path(directory) / "u"))
            unknown_summary = _summary(result)
            malformed = Recorder([two], report={"stop": 42})
            bad, _ = _run(malformed, lambda x: float(x @ x), maxfev=3,
                          trace="summary", run_dir=str(Path(directory) / "m"))
            malformed_summary = _summary(bad)
        # Unknown: recorded as unknown, not rounded to a failure; the kernel's
        # own status and comparability are untouched.
        self.assertEqual(result.status, 1)
        self.assertEqual(unknown_summary["runner_stop"], {"reported": "custom-done", "kind": "unknown"})
        self.assertTrue(result.comparable_under_budget)
        # Malformed: recorded as malformed and NOT a clean completion.
        self.assertEqual(bad.status, 1)
        self.assertEqual(malformed_summary["runner_stop"]["kind"], "malformed")
        self.assertFalse(bad.comparable_under_budget)
        self.assertIsNone(bad.runner_error)

    def test_classifier_vocabulary(self):
        self.assertEqual(classify_runner_stop(None)["kind"], "none")
        self.assertEqual(classify_runner_stop({})["kind"], "none")
        self.assertEqual(classify_runner_stop({"stop": "completed"})["kind"], "clean")
        self.assertEqual(classify_runner_stop({"stop": "Agent_Stop"})["kind"], "clean")
        self.assertEqual(classify_runner_stop({"stop": "wall-timeout"})["kind"], "timeout")
        self.assertEqual(classify_runner_stop({"stop": "deadline"})["kind"], "timeout")
        self.assertEqual(classify_runner_stop({"stop": "provider-error"})["kind"], "error")
        self.assertEqual(classify_runner_stop({"stop": "harness-error"})["kind"], "error")
        self.assertEqual(classify_runner_stop({"stop": ["x"]})["kind"], "malformed")
        # Explicit limits stop the run; they cannot authorize a fallback tail.
        for label in ("model budget exhausted", "model_budget_exhausted", "turn-limit"):
            with self.subTest(label=label):
                self.assertEqual(classify_runner_stop({"stopped": label})["kind"], "error")
        # Other native-runner labels remain informational rather than failures.
        for label in ("gateway terminated",
                      "model truncation recovery exhausted", "model stopped calling tools",
                      "episode terminated during tool call", "runner model-call ceiling"):
            with self.subTest(label=label):
                self.assertEqual(classify_runner_stop({"stopped": label})["kind"], "unknown")



if __name__ == "__main__":
    unittest.main()
