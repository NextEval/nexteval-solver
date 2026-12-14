"""Bounded, identity-free recovery before the first finite incumbent exists."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
import unittest

import numpy as np

from nexteval import ModelToolCall, minimize, solve
from nexteval.models.fake import FakeTextModel, tool_call_reply
from nexteval.options import SolverOptions
from nexteval.engine.autopilot import AutopilotRunner


class InspectRunner:
    def __init__(self):
        self.called = False
        self.state = None
        self.task = None

    def describe(self):
        return {"harness_id": "startup-test", "harness_version": "1"}

    def run(self, task, gateway):
        self.called = True
        self.task = task
        self.state = gateway.call("get_state", {})
        return {}


class InitialRecoveryTests(unittest.TestCase):
    def run_case(self, fun, mode, **options):
        runner = InspectRunner() if mode == "task" else None
        controller = {"runner": runner} if runner is not None else {"runner": AutopilotRunner(), "toolset": "nexteval.toolset/1"}
        result = minimize(fun, np.array([0.0, 0.0]), **controller,
                          options={"maxfev": 20, "rhobeg": 1.0,
                                   "return_evaluation_history": True,
                                   **options})
        return result, runner

    def test_recovers_before_the_runner_starts(self):
        for mode in ("task",):
            for bad in (float("nan"), float("inf"), float("-inf"), "error"):
                with self.subTest(mode=mode, bad=bad):
                    calls = []

                    def fun(x):
                        calls.append(x.copy())
                        if x[1] <= 0:
                            if bad == "error":
                                raise ValueError("outside simulator domain")
                            return bad
                        return float(x @ x)

                    result, runner = self.run_case(fun, mode)
                    self.assertIsNotNone(result.fun)
                    self.assertTrue(np.isfinite(result.fun))
                    self.assertEqual(result.nfev, len(calls))
                    self.assertEqual(result.nfev, len(result.history))
                    self.assertEqual(result.history[0]["status"], "invalid")
                    self.assertTrue(result.history[0]["error"])
                    self.assertTrue(all(r["decision_id"] == 0 for r in result.history))
                    self.assertTrue(all(r["source_tool"] == "initial_recovery"
                                        for r in result.history[1:]))
                    if runner is not None:
                        self.assertTrue(runner.called)
                        self.assertTrue(runner.state["ok"])
                        self.assertEqual(runner.task["x0"], [0.0, 0.0])
                        self.assertIsNone(runner.task["f0"])
                        self.assertEqual(runner.task["initial_recovery"]["eval_id"], result.nfev)

    def test_recovery_cap_and_global_budget(self):
        for mode in ("policy", "task"):
            for cap, budget, invalid_limit, expected in ((0, 20, 10, 1),
                                                        (3, 20, 10, 4),
                                                        (8, 2, 10, 2),
                                                        (8, 20, 2, 2)):
                with self.subTest(mode=mode, cap=cap, budget=budget):
                    result, runner = self.run_case(lambda x: float("inf"), mode,
                                                  initial_recovery_evals=cap,
                                                  maxfev=budget,
                                                  invalid_eval_limit=invalid_limit)
                    self.assertEqual(result.status, -1)
                    self.assertEqual(result.nfev, expected)
                    self.assertIsNone(result.fun)
                    self.assertFalse(result.success)
                    if runner is not None:
                        self.assertFalse(runner.called)

    def test_target_hit_during_recovery_does_not_start_agent(self):
        for mode in ("policy", "task"):
            result, runner = self.run_case(
                lambda x: 0.0 if x[0] > 0 else float("nan"), mode, ftarget=0.0)
            self.assertEqual(result.status, 0)
            self.assertEqual(result.nfev, 2)
            if runner is not None:
                self.assertFalse(runner.called)

    def test_finite_start_trajectory_unchanged(self):
        fun = lambda x: float((x - 0.3) @ (x - 0.3))
        for mode in ("policy", "task"):
            left, _ = self.run_case(fun, mode, initial_recovery_evals=0)
            right, _ = self.run_case(fun, mode, initial_recovery_evals=8)
            self.assertEqual((left.status, left.fun, left.nfev),
                             (right.status, right.fun, right.nfev))
            for a, b in zip(left.history, right.history):
                self.assertEqual({k: v for k, v in a.items() if k != "wall_time"},
                                 {k: v for k, v in b.items() if k != "wall_time"})

    def test_interrupt_records_and_closes_trace_during_startup(self):
        for mode in ("policy", "task"):
            for interrupt_at in (1, 2):
                with self.subTest(mode=mode, at=interrupt_at), tempfile.TemporaryDirectory() as directory:
                    calls = 0

                    def fun(x):
                        nonlocal calls
                        calls += 1
                        if calls == interrupt_at:
                            raise KeyboardInterrupt()
                        return float("nan")

                    with self.assertRaises(KeyboardInterrupt):
                        self.run_case(fun, mode, trace="trajectory", run_dir=directory)
                    summaries = list(Path(directory).rglob("summary.json"))
                    self.assertEqual(len(summaries), 1)
                    summary = json.loads(summaries[0].read_text())
                    self.assertEqual(summary["nfev"], interrupt_at)
                    self.assertEqual(summary["status"], -2)
                    events = [json.loads(line) for line in
                              summaries[0].with_name("events.jsonl").read_text().splitlines()]
                    evaluations = [e["payload"] for e in events if e["type"] == "evaluation"]
                    self.assertEqual(len(evaluations), interrupt_at)
                    self.assertEqual(evaluations[-1]["status"], "interrupted")

    def test_startup_checks_wall_deadline(self):
        for mode in ("policy", "task"):
            def fun(x):
                time.sleep(0.01)
                return float("nan")

            result, runner = self.run_case(fun, mode, wall_time_limit_s=0.001)
            self.assertEqual(result.status, 8)
            self.assertEqual(result.nfev, 1)
            if runner is not None:
                self.assertFalse(runner.called)

    def test_invalid_option_rejected(self):
        for value in (-1, 1.2, True, float("inf"), "8"):
            with self.subTest(value=value), self.assertRaises((TypeError, ValueError)):
                SolverOptions.from_mapping({"initial_recovery_evals": value})

    def test_nonfinite_coordinate_is_not_repaired(self):
        calls = []
        with self.assertRaises(ValueError):
            minimize(lambda x: calls.append(x), [float("nan")])
        self.assertEqual(calls, [])

    def test_native_prompt_keeps_original_start_and_recovered_anchor(self):
        model = FakeTextModel([
            tool_call_reply(ModelToolCall(id="c1", name="get_situation", arguments={})),
            tool_call_reply(ModelToolCall(id="c2", name="finalize", arguments={"reason": "done"})),
        ])
        result = solve(lambda x: float(x @ x) if x[0] > 0 else float("nan"),
                       [0.0, 0.0], {"model": model,
                                    "rhobeg": 1.0, "maxfev": 20})
        self.assertIsNotNone(result.fun)
        messages = model.requests[0].messages
        task = json.loads(next(m["content"].split("## Task\n", 1)[1]
                               for m in messages if "## Task\n" in m.get("content", "")))
        self.assertEqual(task["x0"], [0.0, 0.0])
        self.assertIsNone(task["f0"])
        self.assertEqual(task["initial_recovery"]["x"], [1.0, 0.0])
        self.assertEqual(task["initial_recovery"]["value"], 1.0)


if __name__ == "__main__":
    unittest.main()
