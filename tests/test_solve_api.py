"""Public agent defaults, configuration migration, and numerical accounting."""
from __future__ import annotations

import json
import unittest
from unittest.mock import patch

import numpy as np

from nexteval import (
    DFOResult,
    FakeTextModel,
    ModelToolCall,
    ProviderConfigurationError,
    SolverOptions,
    minimize,
    solve,
)
from nexteval.models.fake import tool_call_reply
from nexteval.engine.autopilot import AutopilotRunner


def scripted_model():
    return FakeTextModel([
        tool_call_reply(ModelToolCall(id="read", name="get_situation", arguments={})),
        tool_call_reply(ModelToolCall(id="act", name="run_trust_region",
                                     arguments={"max_evaluations": 8})),
        tool_call_reply(ModelToolCall(id="stop", name="finalize", arguments={"reason": "done"})),
    ])


class AgentDefaultTests(unittest.TestCase):

    def test_default_requires_provider_before_first_objective_call(self):
        seen = []
        for entry in (solve, minimize):
            with patch.dict("os.environ", {}, clear=True):
                with self.assertRaises(ProviderConfigurationError):
                    entry(lambda x: seen.append(x) or float(x @ x), np.ones(2))
        self.assertEqual(seen, [])

    def test_default_is_a_complete_model_driven_task(self):
        calls = []
        result = solve(lambda x: calls.append(x.copy()) or float(x @ x), np.ones(2),
                       {"model": scripted_model(), "maxfev": 20,
                        "return_evaluation_history": True})
        self.assertIsInstance(result, DFOResult)
        self.assertGreaterEqual(result.model_request_count, 2)
        self.assertEqual(result.nfev, len(calls))
        self.assertEqual(result.nfev, len(result.history))
        self.assertEqual(result.fun, min(row["value"] for row in result.history))
        self.assertEqual(result.gateway_call_count, 3)
        self.assertEqual(result.controller_action_count, 1)
        self.assertGreater(result.method_step_count, result.controller_action_count)
        self.assertIsNone(result.runner_error)

    def test_repeated_fake_protocol_reproduces_numerical_results(self):
        results = [solve(lambda x: float(x @ x), np.ones(2),
                         {"model": scripted_model(), "maxfev": 15, "seed": 4})
                   for _ in range(2)]
        self.assertEqual(results[0].fun, results[1].fun)
        np.testing.assert_array_equal(results[0].x, results[1].x)

class ConfigurationTests(unittest.TestCase):
    def test_unknown_options_are_refused_before_evaluation(self):
        for options in ({"agent": "kernel"}, {"controller": "autopilot"},
                        {"completion": "model-based"}):
            calls = []
            with self.subTest(options=options), self.assertRaises(ValueError):
                solve(lambda x: calls.append(x) or 0., np.ones(2), options)
            self.assertEqual(calls, [])

    def test_mode_specific_settings_cannot_be_ignored(self):
        class Runner:
            def run(self, task, gateway):
                return {}
        cases = [
            dict(runner=Runner(), options={"runner_options": {"temperature": 0}}),
            dict(runner=AutopilotRunner(), toolset="nexteval.toolset/1", options={"runner_options": {}}),
        ]
        for kwargs in cases:
            calls = []
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                minimize(lambda x: calls.append(x) or 0., np.ones(2), **kwargs)
            self.assertEqual(calls, [])

    def test_option_and_keyword_model_conflict(self):
        with self.assertRaisesRegex(ValueError, "not both"):
            minimize(lambda x: float(x @ x), np.ones(2), model=scripted_model(),
                     options={"model": scripted_model()})

    def test_invalid_client_methods_are_rejected_before_first_evaluation(self):
        class BadClient:
            complete = 1
            def describe(self):
                return {"class": "bad"}

        class BadDescription:
            describe = None
            def complete(self, request):
                raise AssertionError("must not call")

        for client in (BadClient(), BadDescription(), object()):
            for route in ("keyword", "option"):
                calls = []
                kwargs = {"model": client} if route == "keyword" else {"options": {"model": client}}
                with self.subTest(client=client, route=route), self.assertRaisesRegex((TypeError, ValueError), "model"):
                    minimize(lambda x: calls.append(x) or 0., np.ones(2), **kwargs)
                self.assertEqual(calls, [])

    def test_character_quota_name_does_not_change_non_ascii_accounting(self):
        from types import SimpleNamespace
        from nexteval.engine.episode import DFOTaskEnvironment

        payload = {"ok": True, "data": "\u6c49\u5b57"}
        serialized = json.dumps(payload, ensure_ascii=False)
        self.assertLess(len(serialized), len(serialized.encode("utf-8")))
        environment = object.__new__(DFOTaskEnvironment)
        environment._options = SolverOptions(max_read_result_chars=len(serialized))
        environment._session = SimpleNamespace(chars_used=0)
        environment._state_read_bytes = 0
        self.assertEqual(environment._charge_read_bytes(payload), payload)
        self.assertEqual(environment._read_bytes, len(serialized))
        self.assertFalse(environment._charge_read_bytes(payload)["ok"])
        self.assertEqual(environment._read_bytes, len(serialized))


if __name__ == "__main__":
    unittest.main()
