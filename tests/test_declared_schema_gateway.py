"""Control, read and memory tools validate their declared schemas.

Sampling and campaign tools always validated their parameters. ``finalize``,
``get_state``, ``get_situation`` and the read and memory tools did not, so a
cut-off ``finalize`` whose only argument was a gateway's ``raw_arguments``
wrapper ended the task. Every such call now runs the same declared-schema
check (with the same lossless coercion) before its handler, before and after
termination. A valid
finalize still ends the task early with budget left.
"""
from __future__ import annotations

import unittest

import numpy as np

from nexteval import minimize

RAW = {"raw_arguments": '{"reason": "stalled at the resolution flo'}
ACT = ("execute_action", {"tool": "poll_set", "parameters": {"count": 1},
                          "rationale": "sample"})


class Script:
    """A runner that makes a fixed list of gateway calls and keeps the results."""

    def __init__(self, calls, *, past_termination=False):
        self.calls = list(calls)
        self.results = []
        self.past_termination = past_termination

    def bind_model(self, model):
        self.model = model

    def describe(self):
        return {"class": "Script", "harness_id": "test", "contract": "test/1"}

    def run(self, task, gateway):
        for name, arguments in self.calls:
            self.results.append(gateway.call(name, arguments))
            if gateway.done and not self.past_termination:
                break
        return {"scripted": True}


class Objective:
    def __init__(self):
        self.calls = 0

    def __call__(self, x):
        self.calls += 1
        x = np.asarray(x, dtype=float)
        return float(x @ x)


def _run(calls, *, maxfev=12, past_termination=False, **options):
    runner = Script(calls, past_termination=past_termination)
    objective = Objective()
    result = minimize(objective, np.array([0.8, -0.6]), runner=runner, toolset="nexteval.toolset/1",
                      options={"maxfev": maxfev, "seed": 1, "trace": "off", **options})
    return result, runner, objective


class FinalizeValidationTests(unittest.TestCase):
    def test_a_wrapper_finalize_is_refused_and_the_task_continues(self):
        result, runner, objective = _run([("finalize", RAW), ACT, ("finalize", {"reason": "done"})])
        refused, acted, finalized = runner.results
        self.assertFalse(refused["ok"])
        self.assertEqual(refused["rejection_category"], "schema")
        self.assertIn("raw_arguments", refused["error"])
        self.assertIn("task continues", refused["error"])
        self.assertNotIn("terminated", refused)
        self.assertTrue(acted["ok"])
        self.assertTrue(finalized["terminated"])
        self.assertEqual(result.status, 7)
        self.assertEqual(result.nfev, objective.calls)
        self.assertEqual(result.nfev, 2, "x0 plus one polled point; the refusal spent nothing")
        self.assertEqual(result.invalid_action_count, 0, "a control call is not a sampling action")
        self.assertGreaterEqual(result.raw_schema_issue_count, 1)

    def test_a_refused_finalize_changes_nothing(self):
        result, runner, objective = _run([ACT, ("finalize", {"reason": 3}),
                                          ("get_state", {})])
        _, refused, state = runner.results
        self.assertFalse(refused["ok"])
        self.assertIn("must have type string", refused["error"])
        self.assertTrue(state["ok"])
        self.assertNotIn("terminated", state, "an invalid finalize must not end the task")
        self.assertEqual(state["data"]["evaluations_used"], 2)
        self.assertEqual(result.nfev, objective.calls)

    def test_a_valid_finalize_still_stops_early_with_budget_left(self):
        for arguments in ({"reason": "evidence says stop"}, {}):
            with self.subTest(arguments=arguments):
                result, runner, _ = _run([ACT, ("finalize", arguments)], maxfev=25)
                self.assertTrue(runner.results[-1]["ok"])
                self.assertEqual(result.status, 7)
                self.assertTrue(result.success)
                self.assertEqual(result.completion_quality, "early_stop")
                self.assertGreater(result.evaluations_remaining, 0)

    def test_refusals_still_count_against_the_tool_call_limit(self):
        result, runner, _ = _run([("finalize", RAW)] * 5, task_max_tool_calls=3)
        self.assertEqual([r.get("rejection_category") for r in runner.results[:3]],
                         ["schema"] * 3)
        self.assertTrue(runner.results[3]["terminated"])
        self.assertEqual(result.status, 3)
        self.assertEqual(result.nfev, 1)


class ReadAndMemoryValidationTests(unittest.TestCase):
    def test_every_control_read_and_memory_tool_rejects_undeclared_parameters(self):
        cases = [
            ("get_state", RAW), ("get_situation", {"verbose": True}),
            ("read_history", {"view": "recent", "junk": 1}), ("read_history", {}),
            ("read_diagnostic", RAW), ("read_manual", {"tool_id": "poll_set", "x": 1}),
            ("search_knowledge", {"query": "trust region", "raw_arguments": "x"}),
            ("read_memory", RAW), ("memory_write", {"text": "note", "extra": 1}),
            ("memory_delete", {}),
        ]
        result, runner, objective = _run(cases + [("finalize", {})])
        for (name, _), response in zip(cases, runner.results):
            with self.subTest(tool=name):
                self.assertFalse(response["ok"])
                self.assertEqual(response["rejection_category"], "schema")
                self.assertEqual(response["tool"], name)
                self.assertIn("schema", response)
        self.assertEqual(objective.calls, 1)
        self.assertEqual(result.status, 12, "no decision was ever settled")

    def test_valid_and_coercible_reads_are_served(self):
        _, runner, _ = _run([("get_state", {}), ("get_situation", {}),
                             ("read_history", {"view": "recent", "k": "2"}),
                             ("memory_write", {"text": "remember this"}),
                             ("read_memory", {}), ("finalize", {})])
        self.assertTrue(all(r.get("ok") for r in runner.results[:5]), runner.results)

    def test_strict_coercion_refuses_what_lossless_repairs(self):
        _, runner, _ = _run([("read_history", {"view": "recent", "k": "2"}), ("finalize", {})],
                            param_coercion="strict")
        self.assertEqual(runner.results[0]["rejection_category"], "schema")


class AfterTerminationTests(unittest.TestCase):
    def test_the_terminal_handshake_is_preserved_and_validated(self):
        result, runner, objective = _run(
            [ACT, ("finalize", {"reason": "done"}), ("finalize", RAW),
             ("finalize", {}), ("get_state", {"junk": 1}), ("get_state", {}), ACT],
            past_termination=True)
        _, final, bad_again, again, bad_read, read, late_act = runner.results
        self.assertTrue(final["terminated"])
        self.assertFalse(bad_again["ok"])
        self.assertEqual(bad_again["rejection_category"], "schema")
        self.assertTrue(bad_again["terminated"])
        self.assertIn("already ended", bad_again["error"])
        self.assertTrue(again["ok"] and again["already_terminated"])
        self.assertEqual(bad_read["rejection_category"], "schema")
        self.assertTrue(read["ok"])
        self.assertFalse(late_act["ok"])
        self.assertEqual(result.status, 7)
        self.assertEqual(result.nfev, objective.calls)
        self.assertEqual(result.nfev, 2)

    def test_budget_exhaustion_still_ends_the_task(self):
        result, runner, objective = _run([ACT] * 4 + [("finalize", RAW)], maxfev=3,
                                         past_termination=True)
        self.assertEqual(result.status, 1)
        self.assertEqual(result.nfev, 3)
        self.assertEqual(objective.calls, 3)
        self.assertTrue(runner.results[-1]["terminated"])
        self.assertFalse(runner.results[-1]["ok"])


if __name__ == "__main__":
    unittest.main()
