"""The Claude runner transmits the requested thinking control and fails closed.

Offline (fake SDK, no CLI). The real-CLI loopback counterpart is
``tests/test_claude_wire_contract.py``, which records what Claude Code actually
sends: ``--thinking disabled`` alone sends no ``thinking`` field for a model id
the CLI does not recognise, so the runner transmits the control explicitly
through ``CLAUDE_CODE_EXTRA_BODY``.
"""
import json
import os
import unittest
from unittest.mock import patch

from nexteval import ClaudeCodeTaskRunner, minimize
from nexteval.interop.claude_task import THINKING_BODY_ENV
from tests.test_claude_task_runner import FINALIZE, fake_runtime, fake_sdk

LINE = ("run_line_search", {"direction": "coordinate", "max_evaluations": 2})


class ThinkingTransmissionTests(unittest.TestCase):
    def setUp(self):
        probe = fake_runtime()
        probe.start()
        self.addCleanup(probe.stop)

    def _env(self, thinking, inherited=None):
        environment = {THINKING_BODY_ENV: inherited} if inherited is not None else {}
        with patch.dict(os.environ, environment, clear=False):
            if inherited is None:
                os.environ.pop(THINKING_BODY_ENV, None)
            return ClaudeCodeTaskRunner(thinking=thinking)._child_env()

    def test_explicit_disabled_and_enabled_controls_are_transmitted(self):
        for thinking, wire in (({"type": "disabled"}, {"type": "disabled"}),
                               ({"type": "enabled", "budget_tokens": 2048},
                                {"type": "enabled", "budget_tokens": 2048})):
            with self.subTest(thinking=thinking):
                env = self._env(thinking)
                self.assertEqual(json.loads(env[THINKING_BODY_ENV]), {"thinking": wire})
                described = ClaudeCodeTaskRunner(thinking=thinking).describe()
                self.assertEqual(described["thinking_wire_control"], wire)
                self.assertEqual(described["thinking_transport"],
                                 f"cli-flag+{THINKING_BODY_ENV}")

    def test_adaptive_and_unset_are_left_to_the_cli(self):
        self.assertNotIn(THINKING_BODY_ENV, self._env({"type": "adaptive"}))
        self.assertNotIn(THINKING_BODY_ENV, self._env(None))
        self.assertEqual(ClaudeCodeTaskRunner().describe()["thinking_transport"], "cli-default")
        self.assertEqual(ClaudeCodeTaskRunner(thinking={"type": "adaptive"}).describe()
                         ["thinking_transport"], "cli-flag")

    def test_an_inherited_extra_body_is_merged_not_replaced(self):
        env = self._env({"type": "disabled"}, json.dumps({"metadata": {"user_id": "u"}}))
        self.assertEqual(json.loads(env[THINKING_BODY_ENV]),
                         {"metadata": {"user_id": "u"}, "thinking": {"type": "disabled"}})

    def test_contradictions_are_refused_before_any_evaluation(self):
        cases = (json.dumps({"thinking": {"type": "enabled", "budget_tokens": 1024}}),
                 "not json", json.dumps(["a list"]))
        for inherited in cases:
            with self.subTest(inherited=inherited), \
                    patch.dict(os.environ, {THINKING_BODY_ENV: inherited}):
                calls = []
                sdk, _ = fake_sdk()
                with patch.dict("sys.modules", {"claude_agent_sdk": sdk}), \
                        self.assertRaisesRegex(ValueError, THINKING_BODY_ENV):
                    minimize(lambda x, calls=calls: calls.append(1) or float(x @ x), [1.0, 2.0],
                             runner=ClaudeCodeTaskRunner(thinking={"type": "disabled"}),
                             options={"maxfev": 5})
                self.assertEqual(calls, [])

    def _refused_before_evaluation(self, thinking, *, inherited=None, mapped=None):
        environment = {}
        if inherited is not None:
            environment[THINKING_BODY_ENV] = inherited
        if mapped is not None:
            environment["NX_BODY"] = mapped
        calls = []
        sdk, state = fake_sdk()
        with patch.dict(os.environ, environment), \
                patch.dict("sys.modules", {"claude_agent_sdk": sdk}):
            if inherited is None:
                os.environ.pop(THINKING_BODY_ENV, None)
            runner = ClaudeCodeTaskRunner(
                thinking=thinking,
                env_from={THINKING_BODY_ENV: "NX_BODY"} if mapped is not None else None)
            with self.assertRaisesRegex(ValueError, THINKING_BODY_ENV) as caught:
                minimize(lambda x, calls=calls: calls.append(1) or float(x @ x), [1.0, 2.0],
                         runner=runner, options={"maxfev": 5})
        self.assertEqual(calls, [], "refused before the first objective evaluation")
        self.assertEqual(state.prompts, [], "no session was started")
        return str(caught.exception)

    def test_an_explicit_adaptive_request_is_never_silently_overridden(self):
        disabled = json.dumps({"thinking": {"type": "disabled"}, "metadata": {"user_id": "u"}})
        for source in ("inherited", "mapped"):
            with self.subTest(source=source):
                message = self._refused_before_evaluation(
                    {"type": "adaptive"}, **{source: disabled})
                self.assertIn("'disabled'", message)
                self.assertIn("'adaptive'", message)
                self.assertNotIn("user_id", message, "other body contents are not echoed")

    def test_every_explicit_request_checks_a_mapped_body(self):
        cases = (({"type": "disabled"}, {"thinking": {"type": "adaptive"}}),
                 ({"type": "enabled", "budget_tokens": 2048},
                  {"thinking": {"type": "enabled", "budget_tokens": 1024}}),
                 ({"type": "adaptive"}, ["not", "an", "object"]))
        for thinking, body in cases:
            with self.subTest(thinking=thinking):
                self._refused_before_evaluation(thinking, mapped=json.dumps(body))

    def test_consistent_bodies_are_kept_and_the_mapped_body_wins_over_ambient(self):
        with patch.dict(os.environ, {
            "NX_BODY": json.dumps({"metadata": {"user_id": "mapped"}}),
            THINKING_BODY_ENV: json.dumps({"thinking": {"type": "adaptive"}}),
        }):
            env = ClaudeCodeTaskRunner(thinking={"type": "disabled"},
                                       env_from={THINKING_BODY_ENV: "NX_BODY"})._child_env()
            self.assertEqual(json.loads(env[THINKING_BODY_ENV]),
                             {"metadata": {"user_id": "mapped"},
                              "thinking": {"type": "disabled"}})
            env = ClaudeCodeTaskRunner(thinking={"type": "adaptive"})._child_env()
            self.assertNotIn(THINKING_BODY_ENV, env, "a consistent ambient body passes through")
        with patch.dict(os.environ, {"NX_BODY": json.dumps(
                {"thinking": {"type": "adaptive"}, "metadata": {"user_id": "m"}})}):
            env = ClaudeCodeTaskRunner(thinking={"type": "adaptive"},
                                       env_from={THINKING_BODY_ENV: "NX_BODY"})._child_env()
            self.assertEqual(json.loads(env[THINKING_BODY_ENV])["metadata"], {"user_id": "m"})

    def test_without_an_explicit_request_the_ambient_body_is_not_judged(self):
        with patch.dict(os.environ, {THINKING_BODY_ENV: json.dumps(
                {"thinking": {"type": "disabled"}})}):
            self.assertNotIn(THINKING_BODY_ENV, ClaudeCodeTaskRunner()._child_env())


class ThinkingObservationTests(unittest.TestCase):
    def _run(self, *, thinking, returned):
        sdk, state = fake_sdk(script=[[[LINE], [FINALIZE]]], thinking=returned)
        with patch.dict("sys.modules", {"claude_agent_sdk": sdk}), fake_runtime():
            result = minimize(lambda x: float(x @ x), [1.0, 2.0],
                              runner=ClaudeCodeTaskRunner(thinking=thinking),
                              options={"maxfev": 10})
        return result, state

    def test_returned_reasoning_under_disabled_fails_closed(self):
        result, _ = self._run(thinking={"type": "disabled"}, returned=True)
        report = result.runner_report
        self.assertEqual(result.status, 9)
        self.assertEqual(report["stop"], "harness-error")
        self.assertIn("requested disabled", report["sdk_error"])
        self.assertEqual(report["thinking_blocks_observed"], 1)
        self.assertEqual(result.nfev, 1, "the offending reply's call was not executed")
        self.assertNotIn("private", json.dumps(report), "reasoning content is never exported")

    def test_reasoning_is_counted_but_allowed_when_not_disabled(self):
        for thinking in (None, {"type": "adaptive"}):
            with self.subTest(thinking=thinking):
                result, _ = self._run(thinking=thinking, returned=True)
                self.assertIsNone(result.runner_error, result)
                self.assertEqual(result.runner_report["thinking_blocks_observed"], 1)
                self.assertEqual(result.status, 7)

    def test_the_report_separates_requested_instructed_and_observed(self):
        result, _ = self._run(thinking={"type": "disabled"}, returned=False)
        report = result.runner_report
        self.assertEqual(report["thinking_requested"], {"type": "disabled"})
        self.assertEqual(report["thinking_wire_control"], {"type": "disabled"})
        self.assertEqual(report["thinking_blocks_observed"], 0)
        self.assertEqual(report["thinking_transport"], f"cli-flag+{THINKING_BODY_ENV}")


if __name__ == "__main__":
    unittest.main()
