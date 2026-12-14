"""The shared task-session lifecycle contract, exercised through the kernel.

``ScriptedSessionRunner`` is a minimal reference harness over a scripted
transcript, built only from the shared helpers and the public task inputs.
It stands in for any external whole-task harness (the packaged Claude runner
today, a Codex app-server adapter when one is promoted). What it proves is
that the contract's bookkeeping composes with the kernel; it is not evidence
about any vendor runtime.
"""
import time
import unittest
from unittest.mock import patch

from nexteval import (
    IDLE_CORRECTION_TEXT,
    IDLE_STOP,
    TASK_SESSION_CONTRACT,
    ClaudeCodeTaskRunner,
    ExecutedCalls,
    IdleCorrectionPolicy,
    NativeToolRunner,
    TurnBoundaries,
    build_task_messages,
    check_tool_registration,
    minimize,
    portable_tool_specs,
    session_deadline_s,
    session_report,
)

LINE = ("run_line_search", {"direction": "coordinate", "max_evaluations": 2})
FINALIZE = ("finalize", {"reason": "scripted"})
IDLE = None


def call(call_id, tool_and_arguments):
    return (call_id, *tool_and_arguments)


class ScriptedSessionRunner:
    """Reference harness: ``script`` lists queries; a query lists turns; a
    turn is a list of ``(call_id, tool, arguments)`` or ``IDLE``."""

    def __init__(self, script, *, timeout_s=None, idle_corrections=1, crash_after_calls=None,
                 registered=None):
        self.script = script
        self.timeout_s = timeout_s
        self.idle_corrections = idle_corrections
        self.crash_after_calls = crash_after_calls
        self.registered = registered
        self.invoked = False
        self.prompts = []
        self.transcript = []
        self.receipt = None

    def describe(self):
        return {"harness_id": "scripted-session", "harness_version": "test/1",
                "lifecycle_contract": TASK_SESSION_CONTRACT}

    def run(self, task, gateway):
        self.invoked = True
        started = time.monotonic()
        specs = portable_tool_specs(task["tools"])
        registered = self.registered if self.registered is not None else [s.name for s in specs]
        self.receipt = check_tool_registration([s.name for s in specs], registered,
                                               runtime={"runtime": "scripted"})
        timeout = session_deadline_s(task, self.timeout_s)
        report = session_report(
            harness_id="scripted-session", harness_version="test/1", contract=task["contract"],
            task=task, tool_schema_sha256=task["tool_schema_sha256"], session_timeout_s=timeout,
        )
        if timeout is not None and timeout <= 0:
            report["stop"] = "wall-timeout"
            return report
        boundaries = TurnBoundaries(gateway)
        executed = ExecutedCalls()
        idle = IdleCorrectionPolicy(self.idle_corrections)
        prompt = build_task_messages(task)[1]["content"]
        query = 0
        while True:
            self.prompts.append(prompt)
            report["queries"] += 1
            calls_before = report["gateway_calls"]
            turns = self.script[query] if query < len(self.script) else []
            for index, turn in enumerate(turns):
                if turn is IDLE:
                    continue
                boundaries.declare(f"reply-{query}-{index}")
                report["turns_declared"] = boundaries.declared
                for call_id, name, arguments in turn:
                    if executed.executed(call_id):
                        result = executed.result(call_id)
                        report["replays_served"] = executed.replays_served
                    else:
                        result = gateway.call(name, arguments)
                        report["gateway_calls"] += 1
                        executed.record(call_id, result)
                    self.transcript.append((call_id, result))
                    if (self.crash_after_calls is not None
                            and report["gateway_calls"] >= self.crash_after_calls):
                        raise RuntimeError("transport lost the session")
                    if timeout is not None and time.monotonic() - started >= timeout:
                        report["stop"] = "wall-timeout"
                        return report
                    if gateway.done:
                        break
                if gateway.done:
                    break
            if gateway.done:
                report["stop"] = "completed"
                return report
            decision = idle.turn_ended(progressed=report["gateway_calls"] > calls_before)
            report["idle_replies"] = idle.idle_replies
            if decision == "stop":
                report["stop"] = IDLE_STOP
                return report
            idle.corrected()
            report["corrections_sent"] = idle.corrections_sent
            prompt = IDLE_CORRECTION_TEXT
            query += 1


class FakeGateway:
    def __init__(self):
        self.turns = 0

    def begin_turn(self):
        self.turns += 1


def solve(runner, fun=None, **options):
    return minimize(fun or (lambda x: float(x @ x)), [1., 2.], runner=runner,
                    options={"maxfev": 8, **options})


class HelperTests(unittest.TestCase):
    def test_contract_is_versioned_and_declared_by_both_packaged_runners(self):
        self.assertEqual(TASK_SESSION_CONTRACT, "nexteval.task-session/1")
        for runner in (NativeToolRunner(), ClaudeCodeTaskRunner()):
            described = runner.describe()
            self.assertEqual(described["lifecycle_contract"], TASK_SESSION_CONTRACT)
            self.assertEqual(described["idle_reply_policy"], "same-session-correction/1")
            self.assertEqual(described["idle_corrections"], 1)

    def test_idle_policy_bounds_corrections_per_streak(self):
        policy = IdleCorrectionPolicy(1)
        self.assertEqual(policy.turn_ended(progressed=False), "correct")
        policy.corrected()
        self.assertEqual(policy.turn_ended(progressed=False), "stop")
        self.assertEqual(policy.turn_ended(progressed=True), "correct")  # progress resets
        policy.corrected()
        self.assertEqual((policy.idle_replies, policy.corrections_sent), (3, 2))
        policy.reset()
        self.assertEqual(policy.turn_ended(progressed=False), "correct")
        self.assertEqual(IdleCorrectionPolicy(0).turn_ended(progressed=False), "stop")
        two = IdleCorrectionPolicy(2)
        self.assertEqual([two.turn_ended(progressed=False) for _ in range(3)],
                         ["correct", "correct", "stop"])
        for bad in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                IdleCorrectionPolicy(bad)
        self.assertEqual(set(policy.to_dict()), {"idle_reply_policy", "idle_corrections",
                                                 "idle_replies", "corrections_sent"})

    def test_session_deadline_is_the_smaller_of_timeout_and_remaining_budget(self):
        self.assertIsNone(session_deadline_s({"budgets": {}}, None))
        self.assertEqual(session_deadline_s({"budgets": {}}, 30.0), 30.0)
        self.assertEqual(session_deadline_s({"budgets": {"wall_time_remaining_s": 3.0}}, None), 3.0)
        self.assertEqual(session_deadline_s({"budgets": {"wall_time_remaining_s": 3.0}}, 30.0), 3.0)
        self.assertEqual(session_deadline_s({"budgets": {"wall_time_remaining_s": 3.0}}, 2.0), 2.0)
        self.assertEqual(session_deadline_s({"budgets": {"wall_time_remaining_s": 0.0}}, 2.0), 0.0)
        # Older task descriptions without the remaining field fall back to the limit.
        self.assertEqual(session_deadline_s({"budgets": {"wall_time_limit_s": 9}}, None), 9.0)

    def test_turn_boundaries_declare_once_per_reply_id(self):
        gateway = FakeGateway()
        boundaries = TurnBoundaries(gateway)
        self.assertTrue(boundaries.declare("msg-1"))
        self.assertFalse(boundaries.declare("msg-1"))
        self.assertTrue(boundaries.declare("msg-2"))
        self.assertEqual((gateway.turns, boundaries.declared), (2, 2))
        with self.assertRaisesRegex(ValueError, "earlier model reply"):
            boundaries.declare("msg-1")

    def test_replay_payload_and_record_are_immutable(self):
        executed = ExecutedCalls()
        payload_key = executed.payload_key("get_state", {})
        original = {"nested": [1]}
        executed.record("c1", original, payload_key=payload_key)
        original["nested"].append(2)
        replay = executed.result("c1", payload_key=payload_key)
        self.assertEqual(replay, {"nested": [1]})
        replay["nested"].append(3)
        self.assertEqual(executed.result("c1", payload_key=payload_key), {"nested": [1]})
        with self.assertRaisesRegex(ValueError, "changed its arguments"):
            executed.result("c1", payload_key=executed.payload_key("finalize", {}))
        with self.assertRaisesRegex(ValueError, "recorded twice"):
            executed.record("c1", {}, payload_key=payload_key)

    def test_missing_identity_is_not_cached(self):
        executed = ExecutedCalls()
        for call_id in (None, ""):
            with self.subTest(call_id=call_id):
                executed.record(call_id, {"ok": True}, payload_key="first")
                executed.check(call_id, "different")
                self.assertFalse(executed.executed(call_id))
                with self.assertRaises(KeyError):
                    executed.result(call_id)
        self.assertEqual(executed.replays_served, 0)

    def test_nonfinite_keys_preserve_identity_without_validating_arguments(self):
        keys = [ExecutedCalls.payload_key("tool", {"value": value})
                for value in (float("nan"), float("inf"), float("-inf"), "NaN", None)]
        self.assertEqual(len(set(keys)), 5)
        self.assertEqual(keys[0], ExecutedCalls.payload_key("tool", {"value": float("nan")}))

    def test_executed_calls_dedupe_by_id_not_by_parameters(self):
        executed = ExecutedCalls()
        self.assertFalse(executed.executed("c1"))
        executed.record("c1", {"ok": True, "n": 1})
        self.assertTrue(executed.executed("c1"))
        self.assertFalse(executed.executed("c2"))  # same parameters, new id: a new call
        self.assertEqual(executed.result("c1"), {"ok": True, "n": 1})
        self.assertEqual(executed.replays_served, 1)

    def test_session_report_carries_the_shared_evidence_keys(self):
        report = session_report(harness_id="h", harness_version="v", contract="c",
                                task={"contract": "c", "tool_schema_version": "p"},
                                tool_schema_sha256="abc", session_timeout_s=None)
        self.assertEqual(report["stop"], "harness-error")
        for key in ("lifecycle_contract", "task_contract", "tool_schema_sha256", "queries",
                    "idle_replies", "corrections_sent", "turns_declared", "gateway_calls",
                    "replays_served", "gate_errors", "session_timeout_s", "actual_models"):
            self.assertIn(key, report)


class LifecycleScenarioTests(unittest.TestCase):
    def test_tool_visibility_receipt_is_exact_in_both_directions(self):
        runner = ScriptedSessionRunner([[[call("c1", LINE)], [call("c2", FINALIZE)]]])
        result = solve(runner)
        self.assertTrue(runner.receipt["matched"])
        self.assertEqual(runner.receipt["runtime"], {"runtime": "scripted"})
        self.assertEqual(result.status, 7)
        for registered in (["finalize"], None):
            subset = ScriptedSessionRunner([[[call("c1", FINALIZE)]]],
                                           registered=registered or ["finalize", "extra_tool"])
            failed = solve(subset)
            self.assertEqual(failed.status, 9)
            self.assertIn("Tool registration mismatch", failed.runner_error)
            self.assertEqual(failed.nfev, 1)

    def test_text_only_turn_end_is_corrected_on_the_same_session(self):
        runner = ScriptedSessionRunner([[IDLE], [[call("c1", LINE)], [call("c2", FINALIZE)]]])
        result = solve(runner)
        self.assertEqual(runner.prompts[1], IDLE_CORRECTION_TEXT)
        self.assertEqual(result.status, 7)
        self.assertEqual(result.nfev, 3)
        report = result.runner_report
        self.assertEqual((report["queries"], report["idle_replies"], report["corrections_sent"]),
                         (2, 1, 1))
        self.assertEqual(report["stop"], "completed")

    def test_repeated_idle_is_a_harness_stop_never_a_finalize(self):
        result = solve(ScriptedSessionRunner([[IDLE], [IDLE], [[call("c1", FINALIZE)]]]))
        self.assertEqual(result.status, 9)
        self.assertFalse(result.success)
        self.assertEqual(result.runner_report["stop"], IDLE_STOP)
        self.assertEqual(result.runner_report["corrections_sent"], 1)
        self.assertEqual(result.nfev, 1)

    def test_multiple_actions_in_one_turn_execute_one_and_defer_the_rest(self):
        runner = ScriptedSessionRunner([[[call("c1", LINE), call("c2", LINE)],
                                         [call("c3", FINALIZE)]]])
        result = solve(runner)
        self.assertEqual(result.status, 7)
        self.assertTrue(runner.transcript[0][1]["ok"])
        self.assertTrue(runner.transcript[1][1]["deferred"])
        self.assertEqual(result.deferred_action_count, 1)
        self.assertEqual(result.nfev, 3)
        self.assertEqual(result.runner_report["turns_declared"], 2)

    def test_finalize_completes_without_correction(self):
        runner = ScriptedSessionRunner([[[call("c1", LINE)], [call("c2", FINALIZE)]]])
        result = solve(runner)
        self.assertEqual(result.status, 7)
        self.assertTrue(result.success)
        self.assertEqual(len(runner.prompts), 1)
        self.assertEqual(result.runner_report["corrections_sent"], 0)

    def test_exhausted_budget_ends_cleanly_with_the_best_point_and_history(self):
        big = ("run_line_search", {"direction": "coordinate", "max_evaluations": 6})
        values = []

        def fun(x):
            values.append(float(x @ x))
            return values[-1]

        runner = ScriptedSessionRunner([[[call("c1", big)], IDLE]])
        result = solve(runner, fun, maxfev=3, return_evaluation_history=True)
        self.assertEqual(result.status, 1)
        self.assertEqual(result.nfev, 3)
        self.assertEqual(result.fun, min(values))
        self.assertEqual(len(result.history), 3)
        self.assertEqual(result.runner_report["stop"], "completed")
        self.assertEqual(result.runner_report["corrections_sent"], 0)

    def test_timeout_before_initialization_never_invokes_the_harness(self):
        now = [100.0]

        def slow(x, now=now):
            now[0] += 12.0
            return float(x @ x)

        runner = ScriptedSessionRunner([[[call("c1", FINALIZE)]]])
        with patch("nexteval.engine.episode.time.monotonic", side_effect=lambda now=now: now[0]):
            result = solve(runner, slow, wall_time_limit_s=10.0)
        self.assertFalse(runner.invoked)
        self.assertEqual((result.status, result.nfev, result.fun), (8, 1, 5.0))

    def test_timeout_after_initialization_uses_the_remaining_budget(self):
        now = [100.0]
        values = []

        def slow(x, now=now):
            now[0] += 7.0 if not values else 4.0
            values.append(float(x @ x))
            return values[-1]

        runner = ScriptedSessionRunner([[[call("c1", LINE)], [call("c2", LINE)],
                                         [call("c3", FINALIZE)]]])
        with patch("nexteval.engine.episode.time.monotonic", side_effect=lambda now=now: now[0]):
            result = solve(runner, slow, wall_time_limit_s=10.0, return_evaluation_history=True)
        self.assertEqual(result.runner_report["session_timeout_s"], 3.0)
        self.assertEqual(result.runner_report["stop"], "wall-timeout")
        self.assertEqual(result.status, 8)
        self.assertFalse(result.success)
        self.assertEqual(result.fun, min(values))
        self.assertEqual(result.nfev, len(values))
        self.assertEqual(len(result.history), result.nfev)
        self.assertLessEqual(len(runner.transcript), 1)

    def test_lost_response_is_served_from_the_record_never_re_executed(self):
        runner = ScriptedSessionRunner([[[call("c1", LINE), call("c1", LINE)],
                                         [call("c2", FINALIZE)]]])
        result = solve(runner)
        self.assertEqual(result.status, 7)
        self.assertEqual(runner.transcript[0][1], runner.transcript[1][1])
        self.assertEqual(result.runner_report["replays_served"], 1)
        self.assertEqual(result.runner_report["gateway_calls"], 2)
        self.assertEqual(result.nfev, 3)
        self.assertEqual(result.deferred_action_count, 0)
        # Equal parameters under a new id are a new call and are executed.
        again = ScriptedSessionRunner([[[call("c1", LINE)], [call("c3", LINE)],
                                        [call("c4", FINALIZE)]]])
        result = solve(again)
        self.assertEqual(result.nfev, 5)
        self.assertEqual(result.runner_report["replays_served"], 0)

    def test_interrupted_session_preserves_incumbent_and_ledger(self):
        values = []

        def fun(x):
            values.append(float(x @ x))
            return values[-1]

        runner = ScriptedSessionRunner([[[call("c1", LINE)], [call("c2", LINE)]]],
                                       crash_after_calls=1)
        result = solve(runner, fun, return_evaluation_history=True)
        self.assertEqual(result.status, 9)
        self.assertIn("transport lost the session", result.runner_error)
        self.assertEqual(result.nfev, 3)
        self.assertEqual(len(result.history), 3)
        self.assertEqual(result.fun, min(values))
        self.assertFalse(result.comparable_under_budget)
        self.assertEqual(len(runner.transcript), 1)
        self.assertEqual(result.controller_action_count, 1)


if __name__ == "__main__":
    unittest.main()
