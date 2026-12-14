"""Offline regression coverage for whole-session truncation recovery."""
from __future__ import annotations

import copy
import unittest

import numpy as np

from nexteval import NativeToolRunner, minimize
from nexteval.agent.contracts import (
    ModelBudgetExhausted, ModelResponse, ModelToolCall, TokenUsage,
)
from nexteval.models.anthropic_compat import ProviderRequestError
from nexteval.models.fake import FakeTextModel, tool_call_reply


def _call(name="get_situation", call_id=None):
    return ModelToolCall(id=call_id or name, name=name, arguments={})


class _Gateway:
    def __init__(self):
        self.done = False
        self.calls = []
        self.turns = 0

    def begin_turn(self):
        self.turns += 1

    def call(self, name, arguments):
        self.calls.append((name, arguments))
        self.done = name == "finalize"
        return {"ok": True, "terminated": self.done}


class NativeTruncationRecoveryTests(unittest.TestCase):
    def _run(self, outputs, *, runner=None, max_tool_calls=8):
        runner = runner or NativeToolRunner(max_tokens=1024)
        model = FakeTextModel(outputs)
        gateway = _Gateway()
        task = {
            "tools": [{"name": "get_situation", "description": "Read state",
                       "input_schema": {"type": "object", "properties": {}}}],
            "budgets": {"max_tool_calls": max_tool_calls},
        }
        runner.bind_model(model)
        report = runner.run(task, gateway)
        return runner, model, gateway, report

    def test_default_exhaustion_is_not_voluntary_stop(self):
        _, model, gateway, report = self._run([ModelResponse(text="", truncated=True)])
        self.assertEqual(report["stopped"], "model truncation recovery exhausted")
        self.assertEqual([r.max_tokens for r in model.requests], [1024, 2048, 4096])
        self.assertEqual(report["model_calls"], 3)
        self.assertEqual(report["truncation_retries"], 2)
        self.assertEqual(report["tool_calls_made"], 0)
        self.assertEqual(gateway.turns, 0)
        self.assertEqual(gateway.calls, [])
        self.assertEqual(report["stop"], "model-truncation-exhausted")

    def test_recovery_keeps_session_history_and_resets_token_limit(self):
        _, model, gateway, report = self._run([
            tool_call_reply(_call(call_id="before")),
            ModelResponse(text="incomplete reply", truncated=True),
            ModelResponse(text="", truncated=True),
            tool_call_reply(_call(call_id="after")),
            tool_call_reply(_call("finalize", "finish")),
        ])
        self.assertEqual([r.max_tokens for r in model.requests],
                         [1024, 1024, 2048, 4096, 1024])
        self.assertEqual(report["truncation_retries"], 2)
        self.assertEqual(gateway.turns, 3)
        self.assertEqual([name for name, _ in gateway.calls],
                         ["get_situation", "get_situation", "finalize"])
        first = model.requests[0]
        for request in model.requests:
            self.assertEqual(request.messages[:2], first.messages[:2])
            self.assertEqual(request.purpose, "session")
            self.assertEqual(request.temperature, first.temperature)
            self.assertEqual(request.tools, first.tools)
            self.assertEqual(request.tool_choice, first.tool_choice)
        history = model.requests[3].messages
        self.assertTrue(any(m.get("tool_call_id") == "before" for m in history))
        self.assertIn({"role": "assistant", "content": "incomplete reply"}, history)
        self.assertIn("truncated", model.requests[2].messages[-1]["content"])

    def test_nontruncated_and_unknown_idle_behavior_stays_unchanged(self):
        for truncated in (False, None):
            for text in ("", "finished"):
                with self.subTest(truncated=truncated, text=text):
                    _, model, _, report = self._run([
                        ModelResponse(text=text, truncated=truncated,
                                      provider_meta={"stop_reason": "max_tokens"})
                    ])
                    self.assertEqual(report["stopped"], "model stopped calling tools")
                    self.assertEqual([r.max_tokens for r in model.requests], [1024, 1024])
                    self.assertEqual(report["truncation_retries"], 0)
                    self.assertEqual(model.requests[1].messages[-1]["content"],
                                     "Continue by calling a tool: read what you need, "
                                     "a sampling-action tool to spend evaluations, or finalize.")

    def test_truncation_is_not_counted_as_an_idle_reply(self):
        _, model, _, report = self._run([
            "idle", ModelResponse(text="", truncated=True), "idle", "idle"
        ])
        self.assertEqual(len(model.requests), 4)
        self.assertEqual([r.max_tokens for r in model.requests], [1024, 1024, 2048, 1024])
        self.assertEqual(report["stopped"], "model stopped calling tools")

    def test_retry_allowance_resets_after_tool_progress(self):
        _, model, _, report = self._run([
            ModelResponse(text="", truncated=True),
            tool_call_reply(_call()),
            ModelResponse(text="", truncated=True),
            tool_call_reply(_call("finalize")),
        ], runner=NativeToolRunner(max_tokens=1024, truncation_recovery={"max_retries": 1}))
        self.assertEqual([r.max_tokens for r in model.requests], [1024, 2048, 1024, 2048])
        self.assertEqual(report["truncation_retries"], 2)

    def test_explicit_cap_and_retry_limit_are_respected(self):
        _, model, _, report = self._run([ModelResponse(text="", truncated=True)],
            runner=NativeToolRunner(max_tokens=1000, truncation_recovery={
                "max_retries": 3, "max_tokens": 2500}))
        self.assertEqual([r.max_tokens for r in model.requests], [1000, 2000, 2500, 2500])
        self.assertEqual(report["truncation_retries"], 3)
        self.assertEqual(report["stopped"], "model truncation recovery exhausted")

    def test_zero_retries_disables_recovery_not_truncation_detection(self):
        _, model, _, report = self._run([ModelResponse(text="", truncated=True)],
            runner=NativeToolRunner(max_tokens=1024, truncation_recovery={"max_retries": 0}))
        self.assertEqual(len(model.requests), 1)
        self.assertEqual(report["truncation_retries"], 0)
        self.assertEqual(report["stopped"], "model truncation recovery exhausted")

    def test_policy_is_effective_fingerprinted_and_defensively_copied(self):
        options = {"max_retries": 1, "max_tokens": 3000}
        runner = NativeToolRunner(max_tokens=1024, truncation_recovery=options)
        options["max_retries"] = 99
        policy = runner.describe()["truncation_recovery"]
        self.assertEqual(policy, {
            "max_retries": 1, "max_tokens": 3000, "growth_factor": 2,
            "scope": "consecutive_truncated_replies_without_dispatchable_calls",
            "purpose": "session",
            "reset_on": "nontruncated_or_complete_calls",
            "partial_replies": "execute_complete_calls_and_raise_next_limit",
        })
        policy["max_retries"] = 99
        self.assertEqual(runner.describe()["truncation_recovery"]["max_retries"], 1)
        # The default ceiling is two doublings above the per-reply limit.
        self.assertEqual(NativeToolRunner(max_tokens=8192).describe()
                         ["truncation_recovery"]["max_tokens"], 32768)

    def test_invalid_recovery_configuration_is_rejected(self):
        for options in ({"max_retries": -1}, {"max_retries": 1.5},
                        {"max_retries": True}, {"max_retries": float("inf")},
                        {"max_tokens": 0}, {"max_tokens": 512},
                        {"max_tokens": 2048.5}, {"max_tokens": None},
                        {"typo": 1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                NativeToolRunner(max_tokens=1024, truncation_recovery=options)

    def test_signed_raw_content_is_replayed_unchanged(self):
        raw = ({"type": "thinking", "thinking": "opaque", "signature": "signed-token"},)
        original = copy.deepcopy(raw)
        _, model, _, _ = self._run([
            ModelResponse(text="", truncated=True, raw_content=raw),
            tool_call_reply(_call("finalize")),
        ])
        assistant = model.requests[1].messages[-2]
        self.assertEqual(assistant["role"], "assistant")
        self.assertIs(assistant["raw_content"], raw)
        self.assertEqual(raw, original)

    def test_truncated_response_with_tools_keeps_existing_execution_and_replay(self):
        call = _call()
        raw = ({"type": "thinking", "signature": "signed-token"},
               {"type": "tool_use", "id": call.id, "name": call.name, "input": {}})
        original = copy.deepcopy(raw)
        _, model, gateway, report = self._run([
            ModelResponse(text="", truncated=True, tool_calls=(call,), raw_content=raw),
            tool_call_reply(_call("finalize")),
        ])
        self.assertEqual([r.max_tokens for r in model.requests], [1024, 1024])
        self.assertEqual(report["truncation_retries"], 0)
        self.assertEqual(gateway.turns, 2)
        assistant, result = model.requests[1].messages[-2:]
        self.assertIs(assistant["raw_content"], raw)
        self.assertEqual(raw, original)
        self.assertEqual(result["tool_call_id"], call.id)

    def test_recovery_obeys_explicit_turn_limit(self):
        _, model, gateway, report = self._run([ModelResponse(text="", truncated=True)],
            runner=NativeToolRunner(max_tokens=1024, max_turns=8, truncation_recovery={"max_retries": 100}),
            max_tool_calls=0)
        self.assertEqual(len(model.requests), 8)
        self.assertEqual(report["model_calls"], 8)
        self.assertEqual(report["turns"], 8)
        self.assertEqual(report["truncation_retries"], 7)
        self.assertEqual(report["stop"], "turn-limit")
        self.assertEqual(report["stopped"], "runner max_turns reached")
        self.assertEqual(gateway.calls, [])
        self.assertEqual(gateway.turns, 0)
        self.assertFalse(gateway.done)

    def test_model_budget_exhaustion_remains_distinct(self):
        _, model, gateway, report = self._run([
            ModelResponse(text="", truncated=True), ModelBudgetExhausted("call limit")
        ])
        self.assertEqual(len(model.requests), 2)
        self.assertEqual(report["model_calls"], 1)
        self.assertEqual(report["turns"], 1)
        self.assertEqual(report["truncation_retries"], 1)
        self.assertEqual(report["stop"], "model-budget-exhausted")
        self.assertEqual(report["stopped"], "model budget exhausted")
        self.assertEqual(report["provider_retries"], 0)
        self.assertEqual(gateway.calls, [])
        self.assertFalse(gateway.done)

    def test_real_meter_preempts_recovery_on_call_or_token_budget(self):
        for limit in ({"model_call_limit": 1}, {"model_token_limit": 2}):
            with self.subTest(limit=limit):
                model = FakeTextModel([ModelResponse(
                    text="", truncated=True, usage=TokenUsage(prompt=1, completion=1)
                )])
                points = []

                def objective(x, points=points):
                    points.append(x.copy())
                    return float(x @ x)

                result = minimize(
                    objective, np.array([1.0, 2.0]),
                    runner=NativeToolRunner(max_tokens=1024), model=model, toolset="nexteval.toolset/1",
                    options={"maxfev": 20, "trace": "off", "return_evaluation_history": True, **limit},
                )
                self.assertEqual(result.status, 9)
                self.assertFalse(result.success)
                self.assertFalse(result.comparable_under_budget)
                self.assertIn("model-budget-exhausted", result.runner_error)
                self.assertEqual(len(model.requests), 1)
                self.assertEqual(result.model["calls"], 1)
                self.assertEqual(result.model["errors"], 0)
                self.assertEqual(result.model_request_count, 1)
                self.assertEqual(result.runner_report["model_calls"], 1)
                self.assertEqual(result.runner_report["turns"], 1)
                self.assertEqual(result.runner_report["tool_calls_made"], 0)
                self.assertEqual(result.runner_report["malformed_tool_calls"], 0)
                self.assertEqual(result.runner_report["compactions"], 0)
                self.assertEqual(result.runner_report["provider_retries"], 0)
                self.assertEqual(result.runner_report["truncation_retries"], 1)
                self.assertEqual(result.runner_report["stop"], "model-budget-exhausted")
                self.assertEqual(result.runner_report["stopped"], "model budget exhausted")
                self.assertEqual(result.nfev, 1)
                self.assertEqual(result.nfev, len(points))
                self.assertEqual(result.nfev, result.ledger_length)
                np.testing.assert_array_equal([entry["x"] for entry in result.history], points)
                np.testing.assert_array_equal(result.x, [1.0, 2.0])
                self.assertEqual(result.fun, 5.0)
                self.assertEqual(result.gateway_call_count, 0)
                self.assertEqual(result.fallback_count, 0)

    def test_turn_limit_preserves_settled_action_without_a_deterministic_tail(self):
        model = FakeTextModel([
            tool_call_reply(ModelToolCall(
                id="sample", name="run_coordinate_search", arguments={"max_evaluations": 1},
            )),
            ModelResponse(text="", truncated=True),
        ])
        points = []

        def objective(x):
            points.append(x.copy())
            return float(x @ x)

        result = minimize(
            objective, np.array([1.0, 2.0]),
            runner=NativeToolRunner(max_tokens=1024, max_turns=2), model=model, toolset="nexteval.toolset/1",
            options={"maxfev": 20, "trace": "off", "return_evaluation_history": True},
        )
        self.assertEqual(result.status, 9)
        self.assertFalse(result.success)
        self.assertFalse(result.comparable_under_budget)
        self.assertIn("turn-limit", result.runner_error)
        self.assertEqual(result.runner_report["stop"], "turn-limit")
        self.assertEqual(result.runner_report["stopped"], "runner max_turns reached")
        self.assertEqual(result.runner_report["turns"], 2)
        self.assertEqual(result.runner_report["model_calls"], 2)
        self.assertEqual(result.runner_report["tool_calls_made"], 1)
        self.assertEqual(result.model["calls"], 2)
        self.assertEqual(len(model.requests), 2)
        self.assertEqual(result.gateway_call_count, 1)
        self.assertEqual(result.nfev, 2)
        self.assertEqual(result.nfev, len(points))
        self.assertEqual(result.nfev, result.ledger_length)
        np.testing.assert_array_equal([entry["x"] for entry in result.history], points)
        self.assertEqual(result.fun, min(float(x @ x) for x in points))
        self.assertEqual(result.fallback_count, 0)

    def test_reusing_runner_starts_with_fresh_recovery_state(self):
        runner = NativeToolRunner(max_tokens=1024)
        for _ in range(2):
            _, model, _, report = self._run(
                [ModelResponse(text="", truncated=True)], runner=runner
            )
            self.assertEqual([r.max_tokens for r in model.requests], [1024, 2048, 4096])
            self.assertEqual(report["truncation_retries"], 2)

    def test_recovery_compaction_retains_latest_opaque_turn(self):
        raw = ({"type": "thinking", "signature": "signed-token"},)
        for strategy in ("window", "digest"):
            with self.subTest(strategy=strategy):
                _, model, _, report = self._run(
                    [ModelResponse(text="", truncated=True, raw_content=raw)],
                    runner=NativeToolRunner(max_tokens=1024,
                        compaction={"strategy": strategy, "max_messages": 8},
                        truncation_recovery={"max_retries": 6},
                    ),
                )
                self.assertGreater(report["compactions"], 0)
                for request in model.requests[1:]:
                    self.assertLessEqual(len(request.messages), 8)
                    self.assertIs(request.messages[-2]["raw_content"], raw)

    def test_transient_provider_retry_preserves_recovery_request(self):
        _, model, _, report = self._run([
            ModelResponse(text="", truncated=True),
            ProviderRequestError(
                "HTTP 503 from https://example.invalid: unavailable",
                category="server", status_code=503,
            ),
            tool_call_reply(_call("finalize")),
        ], runner=NativeToolRunner(max_tokens=1024, retry={"max_attempts": 2, "backoff_s": 0.0}))
        self.assertIs(model.requests[1], model.requests[2])
        self.assertEqual([r.max_tokens for r in model.requests], [1024, 2048, 2048])
        self.assertEqual(report["provider_retries"], 1)
        self.assertEqual(report["truncation_retries"], 1)
        self.assertEqual(report["model_calls"], 3)

    def test_real_episode_recovers_and_meters_every_call(self):
        model = FakeTextModel([
            ModelResponse(text="", truncated=True),
            ModelResponse(text="", truncated=True),
            tool_call_reply(ModelToolCall(id="sample", name="run_coordinate_search",
                                         arguments={"max_evaluations": 1})),
        ])
        points = []

        def fun(x):
            points.append(x.copy())
            return float(x @ x)

        result = minimize(fun, np.array([1.0, 2.0]), runner=NativeToolRunner(max_tokens=1024),
                          model=model, toolset="nexteval.toolset/1",
                          options={"maxfev": 2, "trace": "off"})
        self.assertIsNone(result.runner_error)
        self.assertEqual(result.nfev, len(points))
        self.assertEqual(result.nfev, 2)
        self.assertEqual(result.model["calls"], 3)
        self.assertEqual(result.runner_report["model_calls"], 3)
        self.assertEqual(result.runner_report["truncation_retries"], 2)


if __name__ == "__main__":
    unittest.main()
