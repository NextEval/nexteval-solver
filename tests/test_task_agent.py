"""Task agent: one runner invocation owns the whole episode.

What is shown: multiple sequential sampling actions in
one ``run`` invocation with each outcome returned; history queryable on
demand (never auto-injected); no access to ``fun`` or the ledger and no way
to forge either; exact stop at ``maxfev``; separate evaluation / action /
model / tool trace streams.
"""
from __future__ import annotations

import json
import pathlib
import unittest

import numpy as np

from nexteval import ModelToolCall, NativeToolRunner, TASK_CONTRACT_VERSION, minimize
from nexteval.models.fake import FakeTextModel, tool_call_reply
from nexteval.engine.autopilot import AutopilotRunner


def _events(result) -> list[dict]:
    path = pathlib.Path(result.trace_path) / "events.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _poll(count: int = 2) -> dict:
    return {
        "tool": "poll_set",
        "parameters": {"basis": "maximal_positive", "count": count},
        "purpose": "geometry",
        "rationale": "sample",
    }


class _RecordingRunner:
    """Scripted runner: performs a fixed tool-call sequence and records
    every result it was returned."""

    def __init__(self, calls) -> None:
        self._calls = list(calls)
        self.results: list[dict] = []
        self.task: dict = {}

    def describe(self) -> dict:
        return {"harness_id": "recording", "harness_version": "1"}

    def run(self, task, gateway) -> dict:
        self.task = dict(task)
        for name, arguments in self._calls:
            # Deliberately keeps calling after termination: the refusal
            # payloads are part of what the tests verify.
            self.results.append(gateway.call(name, arguments))
        return {"calls_made": len(self.results)}


class SingleInvocationTests(unittest.TestCase):
    def _run(self, runner, maxfev=10, **options):
        calls = {"n": 0}

        def fun(x):
            calls["n"] += 1
            return float(np.asarray(x) @ np.asarray(x))

        result = minimize(
            fun,
            np.array([1.0, -2.0]),
            runner=runner,
            toolset="nexteval.toolset/1",
            options={"maxfev": maxfev, "seed": 5, "trace": "debug", **options},
        )
        return result, calls["n"]

    def test_multiple_sequential_actions_each_outcome_returned(self) -> None:
        runner = _RecordingRunner(
            [
                ("execute_action", _poll(2)),
                ("execute_action", _poll(2)),
                ("execute_action", _poll(2)),
            ]
        )
        result, real_calls = self._run(runner, maxfev=10)
        self.assertEqual(len(runner.results), 3)
        seen_ids: list[int] = []
        for outcome in runner.results:
            self.assertTrue(outcome["ok"], outcome)
            self.assertEqual(len(outcome["evaluations"]), 2)
            for record in outcome["evaluations"]:
                self.assertIn("value", record)
                self.assertIn("x", record)
                seen_ids.append(record["eval_id"])
        # Outcomes are the recorded truth: ids are the ledger's, in order,
        # and match the actual number of objective calls (plus the start).
        self.assertEqual(seen_ids, sorted(seen_ids))
        self.assertEqual(result.nfev, real_calls)
        self.assertEqual(result.nfev, 1 + 6)
        self.assertEqual(result.decisions_by_source, {"task-agent": 3})

    def test_history_is_queryable_not_injected(self) -> None:
        runner = _RecordingRunner(
            [
                ("execute_action", _poll(2)),
                ("read_history", {"view": "recent", "k": 3}),
                ("get_state", {}),
            ]
        )
        result, _ = self._run(runner)
        # The task description injects no history and no diagnostics.
        self.assertNotIn("history", runner.task)
        self.assertNotIn("recent_evaluations", runner.task)
        self.assertNotIn("diagnostics", runner.task)
        history = runner.results[1]
        self.assertTrue(history["ok"])
        self.assertEqual(len(history["data"]), 3)
        state = runner.results[2]["data"]
        self.assertEqual(state["evaluations_used"], 3)
        self.assertEqual(state["actions_executed"], 1)

    def test_no_capability_leaks_and_no_forgery(self) -> None:
        runner = _RecordingRunner(
            [
                ("append_ledger", {"x": [0.0, 0.0], "value": -1e9}),
                ("record_evaluation", {"value": -1e9}),
                ("execute_action", {"tool": "no_such_tool"}),
                ("execute_action", _poll(1)),
            ]
        )
        result, real_calls = self._run(runner, maxfev=6)
        # The task description is pure serializable data: it round-trips
        # through JSON (so it cannot smuggle a callable or a live object),
        # and carries none of the withheld fields.
        round_tripped = json.loads(json.dumps(runner.task))
        self.assertEqual(round_tripped, runner.task)
        for forbidden in ("fun", "objective_fn", "optimum", "problem_name",
                          "verifier", "credentials", "ledger"):
            self.assertNotIn(forbidden, runner.task)
        self.assertEqual(runner.task["contract"], TASK_CONTRACT_VERSION)
        # Forgery attempts are structured errors that consume nothing.
        self.assertFalse(runner.results[0]["ok"])
        self.assertFalse(runner.results[1]["ok"])
        self.assertFalse(runner.results[2]["ok"])
        self.assertTrue(runner.results[3]["ok"])
        self.assertEqual(result.nfev, real_calls)
        self.assertEqual(result.nfev, 2)  # start + one real sample
        self.assertEqual(result.ledger_length, result.nfev)
        self.assertEqual(result.invalid_action_count, 1)  # the bad tool name
        best = min(
            record["value"]
            for outcome in runner.results
            if outcome.get("ok")
            for record in outcome["evaluations"]
            if record["valid"]
        )
        self.assertGreater(best, -1e9)  # the forged value exists nowhere

    def test_stops_exactly_at_maxfev_with_truncation(self) -> None:
        runner = _RecordingRunner(
            [("execute_action", _poll(3)), ("execute_action", _poll(3)),
             ("execute_action", _poll(3)), ("get_state", {})]
        )
        result, real_calls = self._run(runner, maxfev=5)
        self.assertEqual(result.nfev, 5)
        self.assertEqual(real_calls, 5)
        # Second action was truncated to the remaining single evaluation.
        second = runner.results[1]
        self.assertEqual(len(second["evaluations"]), 1)
        self.assertEqual(second["truncated_from"], 3)
        self.assertTrue(second["terminated"])
        self.assertEqual(second["status"], 1)
        # Every later call is refused with the terminal payload.
        self.assertFalse(runner.results[2]["ok"])
        self.assertTrue(runner.results[2]["terminated"])
        self.assertEqual(result.status, 1)

    def test_trace_streams_are_separate(self) -> None:
        model = FakeTextModel(
            [
                tool_call_reply(ModelToolCall(id="s", name="get_state", arguments={})),
                tool_call_reply(
                    ModelToolCall(id="a", name="execute_action", arguments=_poll(2))
                ),
                tool_call_reply(
                    ModelToolCall(id="r", name="read_diagnostic",
                                  arguments={"name": "progress"}),
                    ModelToolCall(id="m", name="memory_write",
                                  arguments={"text": "poll worked"}),
                ),
                tool_call_reply(
                    ModelToolCall(id="f", name="finalize",
                                  arguments={"reason": "done"})
                ),
            ]
        )
        result = minimize(
            lambda x: float(x @ x),
            np.array([1.0, -2.0]),
            runner=NativeToolRunner(),
            model=model,
            toolset="nexteval.toolset/1",
            options={"maxfev": 8, "seed": 5, "trace": "debug",
                     "model_call_limit": 20},
        )
        events = _events(result)
        manifest = json.loads(
            (pathlib.Path(result.trace_path) / "manifest.json").read_text()
        )
        summary = json.loads(
            (pathlib.Path(result.trace_path) / "summary.json").read_text()
        )
        self.assertEqual(manifest["artifact_kind"], "solver_trace")
        self.assertEqual(summary["artifact_kind"], "solver_trace")
        self.assertTrue(all(event["artifact_kind"] == "solver_trace" for event in events))
        streams = {
            "evaluation": [e for e in events if e["type"] == "evaluation"],
            "decision": [e for e in events if e["type"] == "decision"],
            "model_call": [e for e in events if e["type"] == "model_call"],
            "tool_call": [e for e in events if e["type"] == "tool_call"],
            "tool_read": [e for e in events if e["type"] == "tool_read"],
        }
        self.assertEqual(len(streams["evaluation"]), result.ledger_length)
        self.assertEqual(len(streams["decision"]), 1)  # one executed action
        self.assertEqual(len(streams["model_call"]), result.model["calls"])
        self.assertEqual(len(streams["tool_call"]), 5)  # state,act,read,mem,finalize
        self.assertGreaterEqual(len(streams["tool_read"]), 2)  # read + memory op
        # Status 7 and success True: maxfev is an upper bound, so finalizing
        # early is a legitimate stop. What it is NOT is comparable with a run
        # that spent the budget, and that is said in its own field.
        self.assertEqual(result.status, 7)
        self.assertTrue(result.success)
        self.assertEqual(result.completion_quality, "early_stop")
        self.assertFalse(result.comparable_under_budget)

    def test_turn_limit_terminates_cleanly(self) -> None:
        runner = _RecordingRunner([("get_state", {})] * 10)
        result, _ = self._run(runner, task_max_tool_calls=4)
        self.assertEqual(result.status, 3)
        self.assertTrue(runner.results[-1]["terminated"])

    def test_wall_time_limit_terminates_cleanly(self) -> None:
        import time

        class Sleeper(_RecordingRunner):
            def run(self, task, gateway):
                gateway.call("get_state", {})
                time.sleep(0.05)
                self.results.append(gateway.call("get_state", {}))
                return {}

        runner = Sleeper([])
        result, _ = self._run(runner, wall_time_limit_s=0.01)
        self.assertEqual(result.status, 8)
        self.assertFalse(result.success)

    def test_read_byte_exhaustion_blocks_reads_never_acting(self) -> None:
        runner = _RecordingRunner(
            [
                ("read_history", {"view": "recent", "k": 1}),
                ("execute_action", _poll(1)),
            ]
        )
        result, _ = self._run(runner, max_read_result_chars=10)
        self.assertFalse(runner.results[0]["ok"])
        self.assertIn("budget", runner.results[0]["error"])
        self.assertTrue(runner.results[1]["ok"])  # acting still possible

    def test_runner_error_preserves_completed_trace(self) -> None:
        class Crasher:
            def describe(self):
                return {"harness_id": "crasher"}

            def run(self, task, gateway):
                gateway.call("execute_action", _poll(2))
                raise RuntimeError("harness bug")

        result, real_calls = self._run(Crasher(), maxfev=8)
        self.assertEqual(result.status, 9)
        self.assertFalse(result.success)
        self.assertEqual(result.nfev, real_calls)
        events = _events(result)
        self.assertEqual(
            len([e for e in events if e["type"] == "evaluation"]), result.nfev
        )
        self.assertTrue(any(e["type"] == "termination" for e in events))

    def test_an_early_finalize_spends_nothing_more(self) -> None:
        runner = _RecordingRunner([("execute_action", _poll(1)),
                                   ("finalize", {"reason": "early"})])
        result, _ = self._run(runner, maxfev=8)
        self.assertEqual(result.nfev, 2)
        # Status 7 and success True: maxfev is an upper bound, so finalizing
        # early is a legitimate stop. What it is NOT is comparable with a run
        # that spent the budget, and that is said in its own field.
        self.assertEqual(result.status, 7)
        self.assertTrue(result.success)
        self.assertEqual(result.completion_quality, "early_stop")
        self.assertFalse(result.comparable_under_budget)

class ReadAllowanceTests(unittest.TestCase):
    """The default read allowance grows with the evaluation budget.

    A fixed 200k characters was spent after about thirty situation reports
    (each 5-7k), after which an agent that reads before every campaign acted
    blind for the rest of a longer run.
    """

    @staticmethod
    def _rosenbrock(x):
        x = np.asarray(x, dtype=float)
        return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2))

    def test_default_resolves_from_the_evaluation_budget(self) -> None:
        from nexteval.options import SolverOptions

        self.assertIsNone(SolverOptions().max_read_result_chars)
        self.assertEqual(SolverOptions(maxfev=50).read_result_limit(), 200_000)
        self.assertEqual(SolverOptions(maxfev=100).read_result_limit(), 200_000)
        self.assertEqual(SolverOptions(maxfev=250).read_result_limit(), 500_000)
        self.assertEqual(SolverOptions(maxfev=250, max_read_result_chars=1234)
                         .read_result_limit(), 1234)
        with self.assertRaises(ValueError):
            SolverOptions.from_mapping({"max_read_result_chars": -1})

    def test_task_state_and_summary_report_the_resolved_allowance(self) -> None:
        runner = _RecordingRunner([("get_state", {}), ("finalize", {"reason": "done"})])
        result = minimize(lambda x: float(np.asarray(x) @ np.asarray(x)), np.ones(2),
                          runner=runner, toolset="nexteval.toolset/1",
                          options={"maxfev": 300, "seed": 0, "trace": "trajectory"})
        self.assertEqual(runner.task["budgets"]["max_read_result_bytes"], 600_000)
        self.assertEqual(runner.results[0]["data"]["limits"]["max_read_result_bytes"], 600_000)
        summary = json.loads((pathlib.Path(result.trace_path) / "summary.json").read_text())
        self.assertEqual(summary["read_result_chars_limit"], 600_000)

    def test_reading_before_every_campaign_lasts_the_whole_run(self) -> None:
        class ReadThenAct:
            def __init__(self):
                self.refused = 0
                self.reads = 0

            def describe(self):
                return {"harness_id": "read-then-act", "harness_version": "1"}

            def run(self, task, gateway):
                while not gateway.done:
                    gateway.begin_turn()
                    situation = gateway.call("get_situation", {})
                    self.reads += 1
                    self.refused += 0 if situation.get("ok") else 1
                    gateway.call("run_trust_region", {"max_evaluations": 5})
                return {}

        runner = ReadThenAct()
        result = minimize(self._rosenbrock, np.full(5, -1.2), runner=runner, toolset="nexteval.toolset/1",
                          options={"maxfev": 250, "seed": 0, "task_max_tool_calls": 10_000})
        self.assertEqual(result.nfev, 250)
        self.assertEqual(runner.refused, 0)
        # A fixed 200k allowance would have refused the later reports.
        self.assertGreater(result.read_result_chars_used, 200_000)
        self.assertLessEqual(result.read_result_chars_used, 500_000)

    def test_a_runner_that_only_reads_is_still_refused(self) -> None:
        class OnlyReads:
            def __init__(self):
                self.results = []

            def describe(self):
                return {"harness_id": "only-reads", "harness_version": "1"}

            def run(self, task, gateway):
                for _ in range(2000):
                    self.results.append(gateway.call("get_situation", {}))
                    if not self.results[-1].get("ok"):
                        break
                self.results.append(gateway.call("run_trust_region", {"max_evaluations": 3}))
                return {}

        runner = OnlyReads()
        result = minimize(self._rosenbrock, np.full(3, -1.2), runner=runner, toolset="nexteval.toolset/1",
                          options={"maxfev": 150, "seed": 0, "task_max_tool_calls": 10_000})
        refused = runner.results[-2]
        self.assertFalse(refused["ok"])
        self.assertIn("budget exhausted", refused["error"])
        self.assertLess(len(runner.results), 2000)
        self.assertLessEqual(result.read_result_chars_used, 300_000)
        self.assertTrue(runner.results[-1]["ok"], "acting stays available")


class AutopilotWithoutRunnerTests(unittest.TestCase):
    def test_autopilot_reproduces_without_runner(self) -> None:
        def fun(x):
            return float(np.asarray(x) @ np.asarray(x))

        a = minimize(fun, np.array([1.0, 2.0]), runner=AutopilotRunner(), toolset="nexteval.toolset/1",
                     options={"maxfev": 12, "seed": 7})
        b = minimize(fun, np.array([1.0, 2.0]), runner=AutopilotRunner(), toolset="nexteval.toolset/1",
                     options={"maxfev": 12, "seed": 7})
        self.assertEqual(a.fun, b.fun)
        self.assertEqual(a.nfev, b.nfev)
        self.assertEqual(a.status, b.status)


if __name__ == "__main__":
    unittest.main()
