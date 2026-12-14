"""Offline Codex event/lifecycle tests through the real solver gateway."""
import copy
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import call, patch

from nexteval import CodexTaskRunner, minimize
from nexteval.interop.codex_task import CodexProtocolError, _Connection, _DeadlineExpired

ACTION = ("run_line_search", {"direction": "coordinate", "max_evaluations": 2})
FINISH = ("finalize", {"reason": "finished"})


def response(response_id, calls=(), *, turn="turn-1", before_raw=False):
    events, tools = [], []
    for index, (name, args) in enumerate(calls):
        call_id = f"{response_id}-{index}"
        events.append({"method": "rawResponseItem/completed", "params": {
            "threadId": "thread-1", "turnId": turn,
            "item": {"type": "function_call", "call_id": call_id}}})
        tools.append({"id": call_id, "method": "item/tool/call", "params": {
            "threadId": "thread-1", "turnId": turn, "callId": call_id,
            "tool": name, "arguments": args}})
    events.append({"method": "rawResponse/completed", "params": {
        "threadId": "thread-1", "turnId": turn, "responseId": response_id}})
    return tools + events if before_raw else events + tools


def ended(turn="turn-1", status="completed"):
    return {"method": "turn/completed", "params": {
        "threadId": "thread-1", "turn": {"id": turn, "status": status}}}


def fake_connection(scripts, *, model="test-model", effort="medium", provider="openai"):
    state = SimpleNamespace(requests=[], sent=[], closed=False, interruptions=[], config=None)

    class Connection:
        output_bytes = 0
        stderr_bytes = 0

        def __init__(self, *args, **kwargs):
            state.config = kwargs["config"]
            state.deadline = kwargs["deadline"]
            self.events = deque()
            self.turns = 0

        def request(self, method, params):
            state.requests.append((method, params))
            if method == "initialize":
                return {"userAgent": "codex-test"}
            if method == "thread/start":
                return {"thread": {"id": "thread-1"}, "model": model,
                        "modelProvider": provider, "reasoningEffort": effort,
                        "instructionSources": []}
            if method == "turn/start":
                self.events.extend(copy.deepcopy(scripts[self.turns]))
                self.turns += 1
                return {"turn": {"id": f"turn-{self.turns}"}}
            raise AssertionError(method)

        def notify(self, *args):
            pass

        def send(self, message):
            state.sent.append(message)

        def next_message(self):
            if not self.events:
                raise RuntimeError("missing scripted event")
            event = self.events.popleft()
            if isinstance(event, Exception):
                raise event
            return event

        def check_deadline(self):
            pass

        def interrupt(self, thread_id, turn_id):
            state.interruptions.append((thread_id, turn_id))

        def close(self):
            state.closed = True

    return Connection, state


class CodexTaskRunnerTests(unittest.TestCase):
    def test_unattributed_call_has_a_protocol_deadline_not_a_solve_timeout(self):
        script = '''
import json, sys, time
for line in sys.stdin:
    request = json.loads(line)
    method = request.get("method")
    if "id" not in request:
        continue
    result = {}
    if method == "thread/start":
        result = {"thread": {"id": "t"}, "model": "test-model",
                  "modelProvider": "openai", "reasoningEffort": "medium"}
    elif method == "turn/start":
        result = {"turn": {"id": "turn"}}
    print(json.dumps({"id": request["id"], "result": result}), flush=True)
    if method == "turn/start":
        print(json.dumps({"id": "call", "method": "item/tool/call", "params": {
            "threadId": "t", "turnId": "turn", "callId": "missing",
            "tool": "get_state", "arguments": {}}}), flush=True)
        time.sleep(60)
'''
        spawn = subprocess.Popen
        runner = CodexTaskRunner(model="test-model", effort="medium", timeout_s=0.6)
        with patch("nexteval.interop.codex_task.subprocess.Popen",
                   side_effect=lambda _argv, **kw: spawn([sys.executable, "-u", "-c", script], **kw)), \
                patch("nexteval.interop.codex_task.ATTRIBUTION_WAIT_S", 0.05, create=True), \
                patch.object(runner, "preflight"), \
                patch.object(runner, "_binary", return_value="unused"), \
                patch.object(runner, "_configuration", return_value={}):
            result = minimize(lambda x: float(x @ x), [1., 2.], runner=runner)
        self.assertEqual(result.status, 9, result)
        self.assertEqual(result.nfev, 1)
        self.assertIn("attributed", result.runner_report["runtime_error"])
        self.assertEqual(result.runner_report["gateway_calls"], 0)

    def solve(self, scripts, *, runner_options=None, options=None, connection_options=None):
        connection, state = fake_connection(scripts, **(connection_options or {}))
        runner = CodexTaskRunner(model="test-model", effort="medium", **(runner_options or {}))
        with patch("nexteval.interop.codex_task._Connection", connection), \
                patch.object(runner, "preflight"), patch.object(runner, "_binary", return_value="codex"), \
                patch.object(runner, "_configuration", return_value={}):
            result = minimize(lambda x: float(x @ x), [1., 2.], runner=runner,
                              options={"maxfev": 10, **(options or {})})
        return result, state

    def test_prompt_tools_terminal_and_identity_receipts(self):
        result, state = self.solve([response("r1", [FINISH])],
                                   options={"user_instructions": "Prefer longer campaigns."})
        self.assertIsNone(result.runner_error, result)
        start = next(p for m, p in state.requests if m == "thread/start")
        turn = next(p for m, p in state.requests if m == "turn/start")
        self.assertEqual(len(start["dynamicTools"]), 20)  # nexteval.toolset/1, the default
        self.assertEqual(start["environments"], [])
        self.assertFalse(start["allowProviderModelFallback"])
        self.assertNotIn("Prefer longer campaigns.", start["baseInstructions"])
        self.assertIn("Prefer longer campaigns.", turn["input"][0]["text"])
        self.assertEqual(result.runner_report["lifecycle_contract"], "nexteval.task-session/1")
        self.assertIsNone(result.runner_report["tool_registration"]["actual"])
        self.assertFalse(result.runner_report["upstream_model_verified"])
        self.assertEqual(state.interruptions, [("thread-1", "turn-1")])
        self.assertTrue(state.closed)

    def test_idle_correction_one_thread(self):
        result, state = self.solve([
            response("r1") + [ended()], response("r2", [FINISH], turn="turn-2"),
        ])
        self.assertIsNone(result.runner_error, result)
        self.assertEqual(sum(m == "thread/start" for m, _ in state.requests), 1)
        self.assertEqual(result.runner_report["queries"], 2)
        self.assertEqual(result.runner_report["corrections_sent"], 1)

    def test_repeated_idle_is_bounded_without_finalize(self):
        result, _ = self.solve([
            response("r1") + [ended()], response("r2", turn="turn-2") + [ended("turn-2")],
        ])
        self.assertEqual(result.status, 9)
        self.assertEqual(result.nfev, 1)
        self.assertEqual(result.runner_report["stop"], "model-no-tool-progress")

    def test_strict_idle_policy(self):
        result, _ = self.solve([response("r1") + [ended()]],
                               runner_options={"idle_corrections": 0})
        self.assertEqual(result.runner_report["corrections_sent"], 0)
        self.assertEqual(result.status, 9)

    def test_batched_actions_and_reordered_delivery(self):
        for before_raw in (True, False):
            with self.subTest(before_raw=before_raw):
                result, _ = self.solve([
                    response("r1", [ACTION, ACTION], before_raw=before_raw)
                    + response("r2", [ACTION]) + response("r3", [FINISH]),
                ])
                self.assertEqual(result.nfev, 5, result)
                self.assertEqual(result.deferred_action_count, 1)
                self.assertEqual(result.runner_report["turns_declared"], 3)

    def test_duplicate_delivery_does_not_reexecute(self):
        events = response("r1", [ACTION])
        duplicate = copy.deepcopy(events[-1])
        duplicate["id"] = "new-rpc-id-same-call-id"
        result, _ = self.solve([events + [duplicate] + response("r2", [FINISH])])
        self.assertEqual(result.nfev, 3)
        self.assertEqual(result.runner_report["replays_served"], 1)
        self.assertEqual(result.runner_report["gateway_calls"], 2)

    def test_reused_id_changed_arguments_fails_closed(self):
        events = response("r1", [ACTION])
        duplicate = copy.deepcopy(events[-1])
        duplicate["params"]["arguments"]["max_evaluations"] = 3
        result, _ = self.solve([events + [duplicate]])
        self.assertEqual(result.nfev, 3)
        self.assertEqual(result.status, 9)
        self.assertIn("changed its arguments", result.runner_report["runtime_error"])

    def test_new_id_equal_parameters_is_a_new_call(self):
        result, _ = self.solve([response("r1", [ACTION]) + response("r2", [ACTION])
                               + response("r3", [FINISH])])
        self.assertEqual(result.nfev, 5)
        self.assertEqual(result.runner_report["replays_served"], 0)

    def test_budget_exhaustion_stops_session(self):
        result, state = self.solve([response("r1", [ACTION])], options={"maxfev": 3})
        self.assertEqual(result.status, 1)
        self.assertEqual(result.nfev, 3)
        self.assertEqual(result.runner_report["stop"], "completed")
        self.assertTrue(state.interruptions)

    def test_real_deadline_is_distinct_from_provider_timeout(self):
        for error, status, label in ((TimeoutError("stream stalled"), 9, "harness-error"),
                                     (_DeadlineExpired(), 8, "wall-timeout")):
            result, state = self.solve([response("r1", [ACTION]) + [error]])
            self.assertEqual(result.status, status, result)
            self.assertEqual(result.runner_report["stop"], label)
            self.assertEqual(result.nfev, 3)
            self.assertLessEqual(result.fun, 5.)
            self.assertTrue(state.closed)

    def test_model_provider_and_effort_mismatch(self):
        for change in ({"model": "other"}, {"effort": "low"}, {"provider": "other"}):
            result, _ = self.solve([], connection_options=change)
            self.assertEqual(result.status, 9)
            self.assertEqual(result.nfev, 1)
            self.assertEqual(result.runner_report["queries"], 0)

    def test_unknown_tool_is_never_dispatched(self):
        result, _ = self.solve([response("r1", [("shell", {"cmd": "true"})])])
        self.assertEqual(result.status, 9)
        self.assertEqual(result.runner_report["gateway_calls"], 0)

    def test_unattributed_call_is_not_dispatched(self):
        result, _ = self.solve([[response("r1", [ACTION])[-1], ended()]])
        self.assertEqual(result.status, 9)
        self.assertEqual(result.nfev, 1)

    def test_turn_limit_counts_upstream_responses_not_queries(self):
        result, _ = self.solve([response("r1", [ACTION]) + response("r2", [ACTION])],
                               runner_options={"max_turns": 1})
        self.assertEqual(result.nfev, 3)
        self.assertEqual(result.runner_report["stop"], "turn-limit")
        self.assertEqual(result.runner_report["queries"], 1)

    def test_no_session_when_global_budget_spent(self):
        runner = CodexTaskRunner(model="test-model")
        with patch("nexteval.interop.codex_task._Connection") as connection, patch.object(
                runner, "preflight", side_effect=AssertionError("expired task must not probe CLI")):
            report = runner.run({"tools": [], "budgets": {"wall_time_remaining_s": 0}}, None)
        self.assertEqual(report["stop"], "wall-timeout")
        connection.assert_not_called()

    def test_remaining_deadline_includes_initial_evaluation(self):
        for timeout, expected in ((None, 3.0), (2.0, 2.0), (30.0, 3.0)):
            now = [100.0]

            def objective(x):
                now[0] += 7
                return float(x @ x)

            connection, state = fake_connection([response("r1", [FINISH])])
            runner = CodexTaskRunner(model="test-model", effort="medium", timeout_s=timeout)
            with patch("nexteval.engine.episode.time.monotonic", side_effect=lambda: now[0]), \
                    patch("nexteval.interop.codex_task._Connection", connection), \
                    patch.object(runner, "preflight"), \
                    patch.object(runner, "_binary", return_value="codex"), \
                    patch.object(runner, "_configuration", return_value={}):
                result = minimize(objective, [1., 2.], runner=runner,
                                  options={"wall_time_limit_s": 10.0})
            self.assertEqual(result.runner_report["session_timeout_s"], expected)
            self.assertEqual(state.deadline, 107.0 + expected)

    def test_foreign_turn_raw_events_cannot_reset_action_allowance(self):
        result, _ = self.solve([response("r1", [ACTION], turn="unrelated-turn")])
        self.assertEqual(result.nfev, 1)
        self.assertEqual(result.status, 9)
        self.assertIn("another turn", result.runner_report["runtime_error"])

    def test_bad_configuration_costs_zero_evaluations(self):
        calls = []
        for config in ({"cli_path": "nonexistent-next-eval-codex"},
                       {"env_from": {"OPENAI_API_KEY": "NX_DOES_NOT_EXIST_TEST_ONLY"}}):
            runner = CodexTaskRunner(model="test-model", **config)
            with self.assertRaises(ValueError):
                minimize(lambda x: calls.append(x), [1.], runner=runner)
        self.assertEqual(calls, [])

    def test_old_cli_refused_before_initial_evaluation(self):
        calls = []
        runner = CodexTaskRunner(model="test-model")
        with patch.object(runner, "_binary", return_value="codex"), patch(
            "nexteval.interop.codex_task.subprocess.run",
            return_value=SimpleNamespace(stdout="codex-cli 0.144.6", returncode=0),
        ):
            with self.assertRaisesRegex(ValueError, "0.154.0"):
                minimize(lambda x: calls.append(x), [1.], runner=runner)
        self.assertEqual(calls, [])

    def test_redaction_does_not_corrupt_noncredential_values(self):
        runner = CodexTaskRunner(model="test-model", env_from={"CUSTOM_AUTH": "MY_SECRET"})
        env = {"CUSTOM_AUTH": "tiny", "SOME_API_KEY": "long-secret-test-value",
               "TOKENIZERS_PARALLELISM": "false"}
        message = runner._sanitizer(env)("tiny long-secret-test-value false")
        self.assertEqual(message, "[REDACTED] [REDACTED] false")
        self.assertNotIn("tiny", json.dumps(runner.describe()))

    def test_ambient_sources_disabled(self):
        runner = CodexTaskRunner(model="test-model")
        with patch("pathlib.Path.is_file", return_value=False):
            config = runner._configuration({"HOME": "/nonexistent-test-home"})
        self.assertEqual(config["project_doc_max_bytes"], 0)
        self.assertFalse(config["tools"]["experimental_request_user_input"]["enabled"])
        self.assertFalse(config["orchestrator"]["skills"]["enabled"])
        self.assertFalse(config["skills"]["bundled"]["enabled"])


@unittest.skipUnless(os.name == "posix", "POSIX transport")
class CodexTransportTests(unittest.TestCase):
    def open_connection(self, script, *, limit=1000000, seconds=2):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        spawn = subprocess.Popen

        def child(_argv, **kwargs):
            return spawn([sys.executable, "-u", "-c", script], **kwargs)

        with patch("nexteval.interop.codex_task.subprocess.Popen", side_effect=child):
            connection = _Connection("unused", directory.name, env=dict(os.environ), config={},
                                     deadline=time.monotonic() + seconds, max_output_bytes=limit)
        self.addCleanup(connection.close)
        return connection

    def test_stderr_is_drained_without_logging_raw_values(self):
        connection = self.open_connection(
            "import sys; sys.stderr.write('x'*200000); sys.stderr.flush(); print('{\"ok\":true}')")
        self.assertEqual(connection.next_message(), {"ok": True})
        self.assertGreater(connection.stderr_bytes, 65536)

    def test_malformed_stdout_fails_closed(self):
        connection = self.open_connection("print('not JSON')")
        with self.assertRaisesRegex(CodexProtocolError, "Non-JSON"):
            connection.next_message()

    def test_output_limit(self):
        connection = self.open_connection("print('x'*1000)", limit=100)
        with self.assertRaisesRegex(CodexProtocolError, "byte limit"):
            connection.next_message()

    def test_eof_is_error_not_clean_completion(self):
        connection = self.open_connection("pass")
        with self.assertRaisesRegex(CodexProtocolError, "exited"):
            connection.next_message()

    def test_blocked_read_obeys_deadline_and_cleanup(self):
        connection = self.open_connection("import time; time.sleep(60)", seconds=0.1)
        with self.assertRaises(_DeadlineExpired):
            connection.next_message()
        connection.close()
        self.assertIsNotNone(connection.process.poll())

    def test_blocked_write_obeys_deadline(self):
        connection = self.open_connection("import time; time.sleep(60)", seconds=0.1)
        with self.assertRaises(_DeadlineExpired):
            connection.send({"large": "x" * 1000000})

    def test_attribution_guard_applies_without_any_solve_deadline(self):
        connection = self.open_connection("import time; time.sleep(60)")
        connection.deadline = None
        connection.attribution_deadline = time.monotonic() + 0.03
        with self.assertRaisesRegex(CodexProtocolError, "never attributed"):
            connection.next_message()

    def test_close_stops_owned_group_after_leader_has_exited(self):
        connection = self.open_connection("pass")
        connection.process.wait(timeout=2)
        with patch("nexteval.interop.codex_task.os.killpg") as kill:
            connection.close()
        self.assertEqual(kill.call_args_list, [call(connection.process.pid, signal.SIGTERM),
                                              call(connection.process.pid, signal.SIGKILL)])


if __name__ == "__main__":
    unittest.main()
