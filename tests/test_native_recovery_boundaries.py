"""Typed retries and model-budget termination never synthesize a finalize."""
import unittest

import numpy as np

from nexteval import minimize
from nexteval.agent.contracts import ModelBudgetExhausted, ModelToolCall
from nexteval.agent.task_runner import NativeToolRunner
from nexteval.engine.episode import run_task_episode
from nexteval.models import FakeTextModel, ProviderRequestError
from nexteval.models.fake import tool_call_reply
from nexteval.options import SolverOptions
from nexteval.tools import resolve_toolset


class Gateway:
    def __init__(self):
        self.done = False
        self.calls = []

    def call(self, name, arguments):
        self.calls.append((name, arguments))
        self.done = name == "finalize"
        return {"ok": True, "terminated": self.done}


class NativeRecoveryBoundaryTests(unittest.TestCase):
    def runner(self, outputs):
        runner = NativeToolRunner(retry={"max_attempts": 2, "backoff_s": 0.0})
        model = FakeTextModel(outputs)
        runner.bind_model(model)
        return runner, model, Gateway()

    def test_model_budget_returns_partial_report_without_synthesized_finalize(self):
        runner, model, gateway = self.runner([ModelBudgetExhausted("limit")])
        report = runner.run({"tools": [], "budgets": {"max_tool_calls": 2}}, gateway)
        self.assertEqual(report["stop"], "model-budget-exhausted")
        self.assertEqual(report["model_calls"], 0)
        self.assertEqual(report["turns"], 0)
        self.assertEqual(gateway.calls, [])
        self.assertEqual(len(model.requests), 1)

    def test_unclassified_and_quota_failures_never_retry(self):
        for error in (
            ProviderRequestError("HTTP 503 service unavailable"),
            ProviderRequestError("HTTP 429 rate limited", status_code=429),
            ProviderRequestError("HTTP 429 weekly quota", category="quota", status_code=429),
            ProviderRequestError("unauthorized", category="auth"),
        ):
            runner, model, gateway = self.runner([error])
            with self.assertRaises(ProviderRequestError):
                runner.run({"tools": [], "budgets": {"max_tool_calls": 2}}, gateway)
            self.assertEqual(gateway.calls, [])
            self.assertEqual(len(model.requests), 1)

    def test_typed_retry_preserves_request_and_explicit_finalize(self):
        runner, model, gateway = self.runner([
            ProviderRequestError("transport", category="transport"),
            tool_call_reply(ModelToolCall(id="finish", name="finalize", arguments={})),
        ])
        report = runner.run({"tools": [], "budgets": {"max_tool_calls": 2}}, gateway)
        self.assertEqual(report["provider_retries"], 1)
        self.assertEqual(report["model_calls"], 2)
        self.assertIs(model.requests[0], model.requests[1])
        self.assertEqual(gateway.calls, [("finalize", {})])

    def test_typed_retry_is_bounded_without_finalize(self):
        runner, model, gateway = self.runner([
            ProviderRequestError("transport", category="transport")])
        with self.assertRaises(ProviderRequestError):
            runner.run({"tools": [], "budgets": {"max_tool_calls": 2}}, gateway)
        self.assertEqual(len(model.requests), 2)
        self.assertEqual(gateway.calls, [])

    def test_episode_budget_exhaustion_preserves_incumbent_as_non_success(self):
        calls = []

        def objective(x):
            calls.append(x.copy())
            return float(x @ x)

        model = FakeTextModel([tool_call_reply(ModelToolCall(
            id="read", name="get_state", arguments={}))])
        result = run_task_episode(
            objective, np.array([1.0, -2.0]), runner=NativeToolRunner(),
            text_model=model, options=SolverOptions(maxfev=8, model_call_limit=1, trace="off"),
            registry=resolve_toolset("nexteval.toolset/1"))
        self.assertEqual(len(calls), 1)
        self.assertEqual(result.nfev, result.ledger_length)
        self.assertEqual(result.status, 9)
        self.assertFalse(result.success)
        self.assertEqual(result.fun, 5.0)
        self.assertIn("model-budget-exhausted", result.runner_error)
        self.assertEqual(result.runner_report["stop"], "model-budget-exhausted")
        self.assertEqual(result.runner_report["model_calls"], 1)

    def test_explicit_finalize_and_fe_limit_keep_existing_statuses(self):
        for maxfev, expected in ((8, 7), (1, 1)):
            model = FakeTextModel([
                tool_call_reply(ModelToolCall(id="act", name="execute_action", arguments={
                    "tool": "poll_set", "parameters": {"count": 1}})),
                tool_call_reply(ModelToolCall(id="finish", name="finalize", arguments={})),
            ])
            result = run_task_episode(
                lambda x: float(x @ x), np.array([1.0, -2.0]), runner=NativeToolRunner(),
                text_model=model, options=SolverOptions(maxfev=maxfev, trace="off"),
                registry=resolve_toolset("nexteval.toolset/1"))
            self.assertEqual(result.status, expected)
            self.assertEqual(result.nfev, 2 if maxfev == 8 else 1)
            self.assertEqual(result.success, expected == 7)

    def test_max_turns_is_explicit_and_independent_of_retry_requests(self):
        self.assertEqual(NativeToolRunner().describe()["max_turns"], 408)
        for invalid in (0, -1, True, 1.5, "2"):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "max_turns"):
                    NativeToolRunner(max_turns=invalid)

        runner = NativeToolRunner(
            max_turns=2, retry={"max_attempts": 2, "backoff_s": 0.0})
        model = FakeTextModel([
            ProviderRequestError("transport", category="transport"),
            tool_call_reply(ModelToolCall(id="read", name="get_state", arguments={})),
            tool_call_reply(ModelToolCall(id="finish", name="finalize", arguments={})),
        ])
        runner.bind_model(model)
        gateway = Gateway()
        report = runner.run({"tools": [], "budgets": {"max_tool_calls": 200}}, gateway)
        self.assertEqual(runner.describe()["max_turns"], 2)
        self.assertEqual(report["turns"], 2)
        self.assertEqual(report["model_calls"], 3)
        self.assertEqual(report["provider_retries"], 1)
        self.assertEqual([name for name, _ in gateway.calls], ["get_state", "finalize"])

    def test_turn_ceiling_reports_error_without_finalize_and_none_disables_it(self):
        runner = NativeToolRunner(max_turns=2)
        model = FakeTextModel([tool_call_reply(ModelToolCall(
            id="read", name="get_state", arguments={}))])
        runner.bind_model(model)
        gateway = Gateway()
        report = runner.run({"tools": [], "budgets": {"max_tool_calls": 200}}, gateway)
        self.assertEqual(report["stop"], "turn-limit")
        self.assertEqual(report["turns"], 2)
        self.assertEqual(report["model_calls"], 2)
        self.assertEqual(len(model.requests), 2)
        self.assertEqual([name for name, _ in gateway.calls], ["get_state"])
        self.assertEqual(report["replays_served"], 1)

        # A supplied runner is used as given: no fallback completes the run.
        result = minimize(
            lambda x: float(x @ x), np.array([1.0, -2.0]), model=model, toolset="nexteval.toolset/1",
            runner=NativeToolRunner(max_turns=1), options={"maxfev": 8, "trace": "off"})
        self.assertEqual(result.status, 9)
        self.assertFalse(result.success)
        self.assertEqual(result.nfev, 1)
        self.assertEqual(result.ledger_length, 1)
        self.assertIn("turn-limit", result.runner_error)
        self.assertEqual(result.runner_report["stop"], "turn-limit")

        # A stub gateway leaves its budget unenforced to isolate the runner:
        # neither the default nor None may resurrect the old derived cap of 8.
        for runner in (NativeToolRunner(), NativeToolRunner(max_turns=None)):
            model = FakeTextModel([
                *[tool_call_reply(ModelToolCall(
                    id=f"read{i}", name="get_state", arguments={})) for i in range(9)],
                tool_call_reply(ModelToolCall(id="finish", name="finalize", arguments={})),
            ])
            runner.bind_model(model)
            report = runner.run({"tools": [], "budgets": {"max_tool_calls": 0}}, Gateway())
            self.assertEqual(report["turns"], 10)
            self.assertEqual(report["model_calls"], 10)
        self.assertIsNone(NativeToolRunner(max_turns=None).describe()["max_turns"])

    def test_last_authorized_action_executes_and_budget_report_keeps_diagnostics(self):
        model = FakeTextModel([
            tool_call_reply(ModelToolCall(id="bad", name="execute_action", arguments={},
                                          arguments_error="invalid JSON")),
            tool_call_reply(ModelToolCall(id="act", name="execute_action", arguments={
                "tool": "poll_set", "parameters": {"count": 1}})),
        ])
        result = run_task_episode(
            lambda x: float(x @ x), np.array([1.0, -2.0]),
            runner=NativeToolRunner(), text_model=model,
            options=SolverOptions(maxfev=8, model_call_limit=2, trace="off"),
            registry=resolve_toolset("nexteval.toolset/1"))
        self.assertEqual(result.status, 9)
        self.assertFalse(result.success)
        self.assertEqual(result.nfev, 2)
        self.assertEqual(result.ledger_length, 2)
        self.assertEqual(result.runner_report["stop"], "model-budget-exhausted")
        self.assertEqual(result.runner_report["model_calls"], 2)
        self.assertEqual(result.runner_report["turns"], 2)
        self.assertEqual(result.runner_report["tool_calls_made"], 1)
        self.assertEqual(result.runner_report["malformed_tool_calls"], 1)


if __name__ == "__main__":
    unittest.main()
