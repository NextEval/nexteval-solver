"""A runner deadline returns the ledger incumbent without another decision."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from nexteval import minimize


class DeadlineRunner:
    def __init__(self, *, report=None, after_action=None, act=True):
        self.report = {"stop": "wall-timeout"} if report is None else report
        self.after_action = after_action
        self.act = act
        self.calls = 0

    def describe(self):
        return {"harness_id": "deadline-test", "harness_version": "1"}

    def run(self, task, gateway):
        self.calls += 1
        if self.act:
            outcome = gateway.call("execute_action", {
                "tool": "poll_set",
                "parameters": {"basis": "maximal_positive", "count": 2},
                "purpose": "geometry",
                "rationale": "sample",
            })
            assert outcome["ok"], outcome
        if self.after_action is not None:
            self.after_action()
        return self.report


def run_values(runner, values, **options):
    points = []

    def fun(x):
        points.append(x.copy())
        return values[len(points) - 1]

    result = minimize(fun, np.array([1.0, -2.0]), runner=runner, toolset="nexteval.toolset/1",
                      options={"maxfev": 10, "seed": 5, "return_evaluation_history": True,
                               **options})
    return result, points


class DeadlineResultTests(unittest.TestCase):
    def test_reported_deadline_returns_best_not_last_and_spends_nothing_more(self):
        # A non-finite last value is re-measured once at the same point (the
        # fourth value), so those runs spend one more evaluation.
        cases = [([1.0, 4.0, 3.0], 0), ([4.0, 1.0, 3.0], 1),
                 ([4.0, 3.0, 1.0], 2), ([4.0, 1.0, float("nan"), float("nan")], 1),
                 ([4.0, 1.0, float("inf"), float("inf")], 1)]
        for values, best in cases:
            with self.subTest(values=values):
                runner = DeadlineRunner()
                result, points = run_values(runner, values)
                spent = len(values)
                self.assertEqual(result.status, 8)
                self.assertFalse(result.success)
                self.assertFalse(result.comparable_under_budget)
                self.assertIsNone(result.runner_error)
                self.assertEqual(result.runner_report["stop"], "wall-timeout")
                self.assertEqual(result.fun, values[best])
                np.testing.assert_array_equal(result.x, points[best])
                self.assertEqual((result.nfev, result.ledger_length, len(points)),
                                 (spent, spent, spent))
                self.assertEqual(runner.calls, 1)
                self.assertEqual(result.evaluations_remaining, 10 - spent)
                self.assertEqual(result.decisions_by_source, {"task-agent": 1})

    def test_deadline_before_first_action_returns_initial_incumbent(self):
        result, points = run_values(DeadlineRunner(act=False), [4.0])
        self.assertEqual(result.status, 8)
        self.assertFalse(result.success)
        self.assertEqual(result.nfev, 1)
        self.assertEqual(result.fun, 4.0)
        np.testing.assert_array_equal(result.x, points[0])

    def test_deadline_after_last_evaluation_is_not_clean_completion(self):
        # Budget stopped evaluations first; preserve it and the cleanup error.
        result, points = run_values(DeadlineRunner(), [4.0, 1.0, 3.0], maxfev=3)
        self.assertEqual((result.nfev, len(points)), (3, 3))
        self.assertEqual(result.status, 1)
        self.assertEqual(result.runner_report["stop"], "wall-timeout")
        self.assertFalse(result.success)
        self.assertFalse(result.comparable_under_budget)
        self.assertEqual(result.fun, 1.0)

    def test_return_after_kernel_deadline_needs_no_extra_gateway_call(self):
        now = [100.0]
        runner = DeadlineRunner(report={}, after_action=lambda: now.__setitem__(0, 102.0))
        with patch("nexteval.engine.episode.time.monotonic", side_effect=lambda: now[0]):
            result, points = run_values(runner, [4.0, 1.0, 3.0], wall_time_limit_s=1)
        self.assertEqual(result.status, 8)
        self.assertEqual((result.nfev, len(points)), (3, 3))
        self.assertEqual(result.fun, 1.0)
        self.assertFalse(result.success)

    def test_normal_return_is_still_an_agent_stop(self):
        result, _ = run_values(DeadlineRunner(report={"stop": "completed"}), [4.0, 1.0, 3.0])
        self.assertEqual(result.status, 7)
        self.assertTrue(result.success)
        self.assertEqual(result.fun, 1.0)

    def test_provider_timeout_is_not_a_session_deadline(self):
        def fail():
            raise TimeoutError("provider transport timed out")

        result, points = run_values(DeadlineRunner(after_action=fail), [4.0, 1.0, 3.0])
        self.assertEqual(result.status, 9)
        self.assertFalse(result.success)
        self.assertEqual(result.fun, 1.0)
        self.assertEqual((result.nfev, len(points)), (3, 3))

    def test_timeout_trace_and_result_agree(self):
        with tempfile.TemporaryDirectory() as directory:
            result, _ = run_values(DeadlineRunner(), [4.0, 1.0, 3.0], trace="debug", run_dir=directory)
            events = [json.loads(line) for line in
                      (Path(result.trace_path) / "events.jsonl").read_text().splitlines()]
        terminal = [row["payload"] for row in events if row["type"] == "termination"]
        self.assertEqual(len(terminal), 1)
        self.assertEqual((terminal[0]["status"], result.status), (8, 8))
        self.assertEqual((terminal[0]["nfev"], result.nfev), (3, 3))
