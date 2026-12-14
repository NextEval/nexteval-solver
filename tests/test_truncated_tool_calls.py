"""Cut-off and provider-unparsed tool calls are never dispatched.

Regression for a failure observed on an Anthropic-compatible route: a reply
that reached ``max_tokens`` while a tool call was being written arrived as
``stop_reason: "max_tokens"`` with ``tool_use.input == {"raw_arguments":
"<partial JSON>"}``. The adapter accepted any mapping as arguments, the
runner skipped truncation recovery because a tool call was present, and a
cut-off ``finalize`` ended the episode with budget left and no reason.

Everything here is offline: scripted HTTP bodies or scripted models, and a
synthetic objective. No provider is contacted.
"""
from __future__ import annotations

import glob
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from nexteval import AnthropicCompatClient, NativeToolRunner, minimize
from nexteval.agent.contracts import (
    ModelRequest,
    ModelResponse,
    ModelToolCall,
    ToolSpec,
    provider_unparsed_arguments,
)
from nexteval.models.fake import FakeTextModel, tool_call_reply
from nexteval.models.openai_compat import _parse_tool_calls

RAW_FINALIZE = {"raw_arguments": '{"reason": "The last five campaigns stalled at the resol'}
RAW_CAMPAIGN = {"raw_arguments": '{"max_evaluations": 12, "radius_reference": "curr'}


def _tool_use(call_id, name, arguments):
    return {"type": "tool_use", "id": call_id, "name": name, "input": arguments}


def _body(blocks, stop_reason):
    return {
        "id": "msg", "model": "offline-model", "content": blocks, "stop_reason": stop_reason,
        "usage": {"input_tokens": 10,
                  "output_tokens": 1024 if stop_reason == "max_tokens" else 20},
    }


class ScriptedRoute:
    """``urllib.request.urlopen`` stand-in serving scripted Messages bodies."""

    def __init__(self, bodies):
        self.bodies = list(bodies)
        self.requests = []

    def __call__(self, request, **_kwargs):
        self.requests.append(json.loads(request.data.decode()))
        body = self.bodies[min(len(self.requests), len(self.bodies)) - 1]
        return io.BytesIO(json.dumps(body).encode())


def _client():
    return AnthropicCompatClient(base_url="https://route.invalid", model="offline-model",
                                 auth_token="OFFLINE_DUMMY_TOKEN", thinking="disabled")


class AnthropicAdapterTests(unittest.TestCase):
    def _complete(self, blocks, stop_reason, tools=()):
        route = ScriptedRoute([_body(blocks, stop_reason)])
        with patch("urllib.request.urlopen", side_effect=route):
            return _client().complete(ModelRequest(
                messages=({"role": "user", "content": "go"},), tools=tuple(tools)))

    def test_the_observed_shape_is_a_truncated_call(self):
        response = self._complete([{"type": "text", "text": "analysis"},
                                   _tool_use("u1", "finalize", RAW_FINALIZE)], "max_tokens")
        (call,) = response.tool_calls
        self.assertIs(response.truncated, True)
        self.assertEqual(call.arguments_error_kind, "truncated")
        self.assertEqual(call.arguments, {})
        self.assertIn("output limit", call.arguments_error)
        self.assertEqual(call.to_dict()["arguments_error_kind"], "truncated")
        meta = response.provider_meta
        self.assertEqual((meta["tool_calls_returned"], meta["tool_calls_undispatchable"]), (1, 1))
        self.assertEqual(meta["tool_call_argument_errors"], {"truncated": 1})

    def test_a_cut_off_last_block_is_incomplete_even_if_it_parsed(self):
        response = self._complete([_tool_use("u1", "run_trust_region",
                                             {"max_evaluations": 1})], "max_tokens")
        self.assertEqual(response.tool_calls[0].arguments_error_kind, "truncated")
        self.assertEqual(response.tool_calls[0].arguments, {})

    def test_the_wrapper_without_truncation_is_provider_unparsed(self):
        response = self._complete([_tool_use("u1", "finalize", RAW_FINALIZE)], "tool_use")
        call = response.tool_calls[0]
        self.assertEqual(call.arguments_error_kind, "provider_unparsed")
        self.assertEqual(call.arguments, {})
        self.assertIn("raw text", call.arguments_error)

    def test_calls_closed_before_the_cut_stay_dispatchable(self):
        response = self._complete([_tool_use("u1", "get_situation", {}),
                                   _tool_use("u2", "run_trust_region", RAW_CAMPAIGN)],
                                  "max_tokens")
        first, second = response.tool_calls
        self.assertIsNone(first.arguments_error)
        self.assertEqual(first.arguments, {})
        self.assertEqual(second.arguments_error_kind, "truncated")

    def test_a_cut_in_trailing_text_leaves_the_calls_complete(self):
        response = self._complete([_tool_use("u1", "get_situation", {}),
                                   {"type": "text", "text": "and then I will"}], "max_tokens")
        self.assertIs(response.truncated, True)
        self.assertIsNone(response.tool_calls[0].arguments_error)
        self.assertEqual(response.provider_meta["tool_calls_undispatchable"], 0)

    def test_a_declared_raw_arguments_parameter_is_a_parameter(self):
        tools = (ToolSpec(name="echo", description="d", input_schema={
            "type": "object", "properties": {"raw_arguments": {"type": "string"}}}),)
        response = self._complete([_tool_use("u1", "echo", {"raw_arguments": "text"})],
                                  "tool_use", tools=tools)
        self.assertIsNone(response.tool_calls[0].arguments_error)
        self.assertEqual(response.tool_calls[0].arguments, {"raw_arguments": "text"})

    def test_the_wrapper_predicate_is_narrow(self):
        self.assertTrue(provider_unparsed_arguments({"raw_arguments": "x"}))
        self.assertTrue(provider_unparsed_arguments({"raw_arguments": "x"}, ["reason"]))
        self.assertFalse(provider_unparsed_arguments({"raw_arguments": "x"}, ["raw_arguments"]))
        self.assertFalse(provider_unparsed_arguments({"raw_arguments": "x", "reason": "y"}))
        self.assertFalse(provider_unparsed_arguments({"raw_arguments": 3}))
        self.assertFalse(provider_unparsed_arguments({}))
        self.assertFalse(provider_unparsed_arguments("raw_arguments"))


class OpenAIAdapterTests(unittest.TestCase):
    @staticmethod
    def _entry(call_id, name, arguments):
        return {"id": call_id, "type": "function",
                "function": {"name": name, "arguments": arguments}}

    def test_a_cut_off_last_call_is_truncated(self):
        calls, unusable = _parse_tool_calls(
            [self._entry("a", "get_situation", "{}"),
             self._entry("b", "finalize", '{"reason": "conv')], finish_reason="length")
        self.assertIsNone(calls[0].arguments_error)
        self.assertEqual(calls[1].arguments_error_kind, "truncated")
        self.assertEqual(calls[1].arguments, {})
        self.assertEqual(unusable, 1)

    def test_a_complete_last_call_survives_a_length_stop(self):
        calls, unusable = _parse_tool_calls(
            [self._entry("a", "finalize", '{"reason": "done"}')], finish_reason="length")
        self.assertIsNone(calls[0].arguments_error)
        self.assertEqual((calls[0].arguments, unusable), ({"reason": "done"}, 0))

    def test_unreadable_json_without_a_length_stop_stays_unreadable(self):
        calls, _ = _parse_tool_calls([self._entry("a", "finalize", '{"reason": ')],
                                     finish_reason="tool_calls")
        self.assertEqual(calls[0].arguments_error_kind, "unreadable")

    def test_a_decoded_object_cannot_prove_a_cut_last_call_complete(self):
        # Defensive contract (a synthetic case):
        # a gateway that hands over an already
        # decoded object leaves no serialized text to check, and {} is exactly
        # what a cut-off call can look like.
        for name, arguments in (("finalize", {}), ("finalize", {"reason": "conv"}),
                                ("run_trust_region", {"max_evaluations": 3})):
            with self.subTest(name=name, arguments=arguments):
                calls, unusable = _parse_tool_calls([self._entry("a", name, arguments)],
                                                    finish_reason="length")
                self.assertEqual(calls[0].arguments_error_kind, "truncated")
                self.assertEqual((calls[0].arguments, unusable), ({}, 1))
                self.assertIn("already-decoded object", calls[0].arguments_error)

    def test_only_the_last_call_of_a_cut_reply_is_in_doubt(self):
        calls, unusable = _parse_tool_calls(
            [self._entry("a", "get_situation", {}),
             self._entry("b", "run_trust_region", '{"max_evaluations": 2}')],
            finish_reason="length")
        self.assertEqual([c.arguments_error for c in calls], [None, None])
        self.assertEqual(calls[1].arguments, {"max_evaluations": 2})
        self.assertEqual(unusable, 0)

    def test_a_decoded_object_outside_a_length_stop_is_accepted(self):
        for reason in ("tool_calls", "stop", None):
            with self.subTest(finish_reason=reason):
                calls, _ = _parse_tool_calls([self._entry("a", "finalize", {"reason": "done"})],
                                             finish_reason=reason)
                self.assertIsNone(calls[0].arguments_error)
                self.assertEqual(calls[0].arguments, {"reason": "done"})

    def test_the_wrapper_is_provider_unparsed(self):
        calls, unusable = _parse_tool_calls(
            [self._entry("a", "finalize", json.dumps(RAW_FINALIZE))],
            finish_reason="tool_calls", declared={"finalize": ("reason",)})
        self.assertEqual(calls[0].arguments_error_kind, "provider_unparsed")
        self.assertEqual((calls[0].arguments, unusable), ({}, 1))


class _Gateway:
    def __init__(self):
        self.done = False
        self.calls = []
        self.turns = 0

    def begin_turn(self):
        self.turns += 1

    def call(self, name, arguments):
        self.calls.append((name, dict(arguments)))
        self.done = name == "finalize"
        return {"ok": True, "terminated": self.done}


def _cut(name, call_id, kind="truncated"):
    return ModelToolCall(id=call_id, name=name, arguments={},
                         arguments_error="cut off", arguments_error_kind=kind)


def _reply(*calls, truncated):
    return ModelResponse(text="analysis", truncated=truncated, tool_calls=tuple(calls))


def _finalize(call_id="f", reason="done"):
    return tool_call_reply(ModelToolCall(id=call_id, name="finalize",
                                         arguments={"reason": reason}))


class RunnerRecoveryTests(unittest.TestCase):
    def _run(self, outputs, runner=None):
        runner = runner or NativeToolRunner(max_tokens=1024)
        model = FakeTextModel(outputs)
        gateway = _Gateway()
        runner.bind_model(model)
        report = runner.run({"tools": [], "budgets": {"max_tool_calls": 50}}, gateway)
        return model, gateway, report

    @staticmethod
    def _tool_results(request):
        return [json.loads(m["content"]) for m in request.messages if m.get("role") == "tool"]

    def test_a_cut_off_finalize_is_not_dispatched_and_recovers(self):
        model, gateway, report = self._run([
            _reply(_cut("finalize", "c1"), truncated=True), _finalize()])
        self.assertEqual(gateway.calls, [("finalize", {"reason": "done"})])
        self.assertEqual([r.max_tokens for r in model.requests], [1024, 2048])
        result = self._tool_results(model.requests[1])[-1]
        self.assertEqual((result["ok"], result["tool"], result["argument_problem"]),
                         (False, "finalize", "truncated"))
        self.assertIn("nothing was spent", result["error"])
        # The correction travels in the tool result; no second user turn.
        self.assertEqual(model.requests[1].messages[-1]["role"], "tool")
        self.assertEqual(gateway.turns, 1, "the cut-off reply declared no model turn")
        self.assertEqual(report["truncation_retries"], 1)
        self.assertEqual(report["malformed_tool_calls"], 1)
        self.assertEqual(report["unusable_tool_calls"], {"truncated": 1})
        self.assertEqual(report["truncated_replies"], 1)
        self.assertEqual(report["max_tokens_largest_requested"], 2048)

    def test_a_mixed_reply_runs_complete_calls_once_and_raises_the_next_limit(self):
        situation = ModelToolCall(id="s1", name="get_situation", arguments={})
        model, gateway, report = self._run([
            _reply(situation, _cut("run_trust_region", "c1"), truncated=True),
            # The model echoes the executed call id next to its reissued call.
            tool_call_reply(situation, ModelToolCall(
                id="t2", name="run_trust_region", arguments={"max_evaluations": 2})),
            _finalize(),
        ])
        self.assertEqual([name for name, _ in gateway.calls],
                         ["get_situation", "run_trust_region", "finalize"])
        self.assertEqual([r.max_tokens for r in model.requests], [1024, 2048, 1024])
        self.assertEqual(report["replays_served"], 1)
        self.assertEqual(report["truncation_retries"], 1)
        self.assertEqual(report["unusable_tool_calls"], {"truncated": 1})
        executed, refused = self._tool_results(model.requests[1])
        self.assertTrue(executed["ok"])
        self.assertEqual(refused["argument_problem"], "truncated")

    def test_partial_progress_does_not_consume_the_retry_allowance(self):
        situation = ModelToolCall(id="s1", name="get_situation", arguments={})
        model, gateway, report = self._run([
            _reply(situation, _cut("run_trust_region", "c1"), truncated=True),
            _reply(_cut("run_trust_region", "c2"), truncated=True),
            _reply(_cut("run_trust_region", "c3"), truncated=True),
            _finalize(),
        ])
        self.assertEqual([r.max_tokens for r in model.requests], [1024, 2048, 4096, 4096])
        self.assertEqual([name for name, _ in gateway.calls], ["get_situation", "finalize"])
        self.assertNotIn("stop", report)
        self.assertEqual(report["truncation_retries"], 3)
        self.assertEqual(report["unusable_tool_calls"], {"truncated": 3})

    def test_repeated_cut_off_calls_exhaust_recovery_without_dispatching(self):
        model, gateway, report = self._run([_reply(_cut("finalize", "c"), truncated=True)])
        self.assertEqual(gateway.calls, [])
        self.assertEqual(report["stop"], "model-truncation-exhausted")
        self.assertEqual([r.max_tokens for r in model.requests], [1024, 2048, 4096])
        self.assertEqual(report["malformed_tool_calls"], 3)
        self.assertEqual(report["truncation_retries"], 2)

    def test_a_truncated_reply_with_only_complete_calls_runs_them_all(self):
        a = ModelToolCall(id="a", name="get_situation", arguments={})
        b = ModelToolCall(id="b", name="get_state", arguments={})
        model, gateway, report = self._run([_reply(a, b, truncated=True), _finalize()])
        self.assertEqual([name for name, _ in gateway.calls],
                         ["get_situation", "get_state", "finalize"])
        self.assertEqual([r.max_tokens for r in model.requests], [1024, 1024])
        self.assertEqual(report["truncation_retries"], 0)
        self.assertEqual(report["truncated_replies"], 1)

    def test_unusable_calls_in_a_complete_reply_are_refused_without_recovery(self):
        for kind in ("unreadable", "provider_unparsed"):
            with self.subTest(kind=kind):
                bad = _cut("get_state", "x", kind=kind)
                model, gateway, report = self._run([_reply(bad, truncated=False), _finalize()])
                self.assertEqual(gateway.calls, [("finalize", {"reason": "done"})])
                self.assertEqual([r.max_tokens for r in model.requests], [1024, 1024])
                self.assertEqual(report["unusable_tool_calls"], {kind: 1})
                self.assertEqual(report["truncation_retries"], 0)
                result = self._tool_results(model.requests[1])[-1]
                self.assertEqual(result["argument_problem"], kind)
                self.assertIn("complete JSON object", result["error"])


class DefaultReplyLimitTests(unittest.TestCase):
    def test_the_default_limit_and_recovery_ceiling(self):
        described = NativeToolRunner().describe()
        self.assertEqual(described["max_tokens"], 4096)
        self.assertEqual(described["truncation_recovery"]["max_tokens"], 16384)
        model = FakeTextModel([_reply(_cut("finalize", "c"), truncated=True)])
        runner = NativeToolRunner()
        runner.bind_model(model)
        report = runner.run({"tools": [], "budgets": {"max_tool_calls": 5}}, _Gateway())
        self.assertEqual([r.max_tokens for r in model.requests], [4096, 8192, 16384])
        self.assertEqual((report["max_tokens_initial"], report["max_tokens_largest_requested"]),
                         (4096, 16384))
        self.assertEqual(report["stop"], "model-truncation-exhausted")


class OpenAIEndToEndTests(unittest.TestCase):
    """Real OpenAI-compatible adapter, runner and kernel, scripted HTTP."""

    @staticmethod
    def _choice(turn, finish, *calls):
        return {"id": "c", "model": "offline-model", "usage": {},
                "choices": [{"finish_reason": finish, "message": {
                    "role": "assistant", "content": "",
                    "tool_calls": [{"id": f"t{turn}-{i}", "type": "function",
                                    "function": {"name": name, "arguments": args}}
                                   for i, (name, args) in enumerate(calls)]}}]}

    def test_decoded_cut_calls_are_recovered_in_session_without_spending(self):
        from nexteval.models.openai_compat import OpenAICompatClient

        route = ScriptedRoute([
            self._choice(1, "length", ("finalize", {})),
            self._choice(2, "length", ("run_trust_region", {"max_evaluations": 2})),
            self._choice(3, "tool_calls", ("run_trust_region", '{"max_evaluations": 2}')),
            self._choice(4, "tool_calls", ("finalize", '{"reason": "done"}')),
        ])
        points = []

        def objective(x):
            points.append(np.array(x, dtype=float))
            return float(np.sum((np.asarray(x, dtype=float) - 1.0) ** 2))

        client = OpenAICompatClient(base_url="https://route.invalid/v1", model="offline-model",
                                    api_key="OFFLINE_DUMMY_TOKEN")
        with patch("urllib.request.urlopen", side_effect=route):
            result = minimize(objective, np.zeros(2), runner=NativeToolRunner(max_tokens=1024),
                              model=client, toolset="nexteval.toolset/1",
                              options={"maxfev": 20, "trace": "off"})
        self.assertEqual(len(route.requests), 4)
        self.assertEqual([r["max_tokens"] for r in route.requests], [1024, 2048, 4096, 1024])
        # Neither decoded cut call ran: the only evaluations are x0 and the
        # campaign that arrived as a complete JSON string.
        self.assertEqual(result.nfev, len(points))
        self.assertLessEqual(result.nfev, 3)
        self.assertEqual(result.status, 7)
        self.assertEqual(result.runner_report["unusable_tool_calls"], {"truncated": 2})
        self.assertEqual(result.runner_report["truncation_retries"], 2)
        refused = [json.loads(m["content"]) for m in route.requests[1]["messages"]
                   if m.get("role") == "tool"]
        self.assertEqual(refused[-1]["argument_problem"], "truncated")


class EndToEndTests(unittest.TestCase):
    """Real adapter, real runner, real kernel gateway, scripted HTTP."""

    def _minimize(self, bodies, **options):
        route = ScriptedRoute(bodies)
        points = []

        def objective(x):
            points.append(np.array(x, dtype=float))
            return float(np.sum((np.asarray(x, dtype=float) - 1.0) ** 2))

        with patch("urllib.request.urlopen", side_effect=route):
            result = minimize(objective, np.zeros(2), runner=NativeToolRunner(max_tokens=1024),
                              model=_client(), toolset="nexteval.toolset/1",
                              options={"maxfev": 20, "trace": "off", **options})
        return result, route, points

    @staticmethod
    def _last_tool_result(request):
        blocks = request["messages"][-1]["content"]
        return json.loads([b for b in blocks if b.get("type") == "tool_result"][-1]["content"])

    def test_a_cut_off_finalize_after_progress_does_not_end_the_task(self):
        result, route, points = self._minimize([
            _body([_tool_use("u1", "run_trust_region", {"max_evaluations": 3})], "tool_use"),
            _body([{"type": "text", "text": "a long analysis " * 40},
                   _tool_use("u2", "finalize", RAW_FINALIZE)], "max_tokens"),
            _body([_tool_use("u3", "finalize", {"reason": "converged"})], "tool_use"),
        ])
        self.assertEqual(result.status, 7)
        self.assertEqual(result.nfev, 4)
        self.assertEqual(result.nfev, len(points))
        self.assertEqual(len(route.requests), 3, "the cut-off finalize must not end the task")
        self.assertEqual([r["max_tokens"] for r in route.requests], [1024, 1024, 2048])
        self.assertEqual(self._last_tool_result(route.requests[2])["argument_problem"],
                         "truncated")
        self.assertEqual(result.runner_report["unusable_tool_calls"], {"truncated": 1})
        self.assertEqual(result.invalid_action_count, 0)

    def test_a_cut_off_campaign_spends_nothing_and_is_asked_again(self):
        result, route, points = self._minimize([
            _body([_tool_use("u1", "run_trust_region", RAW_CAMPAIGN)], "max_tokens"),
            _body([_tool_use("u2", "run_trust_region", {"max_evaluations": 2})], "tool_use"),
            _body([_tool_use("u3", "finalize", {"reason": "done"})], "tool_use"),
        ])
        self.assertEqual(result.status, 7)
        self.assertEqual(result.nfev, len(points))
        self.assertLessEqual(result.nfev, 3)
        self.assertEqual(result.invalid_action_count, 0, "the cut-off call never reached the gateway")
        self.assertEqual([r["max_tokens"] for r in route.requests], [1024, 2048, 1024])

    def test_a_first_reply_cut_off_finalize_does_not_end_the_task(self):
        result, route, points = self._minimize([
            _body([_tool_use("u1", "finalize", RAW_FINALIZE)], "max_tokens"),
            _body([_tool_use("u2", "run_trust_region", {"max_evaluations": 2})], "tool_use"),
            _body([_tool_use("u3", "finalize", {"reason": "done"})], "tool_use"),
        ])
        self.assertEqual(len(route.requests), 3)
        self.assertEqual(result.status, 7)
        self.assertEqual(result.nfev, len(points))

    def test_undispatchable_calls_are_visible_in_the_model_call_trace(self):
        with tempfile.TemporaryDirectory() as run_dir:
            self._minimize([
                _body([_tool_use("u1", "finalize", RAW_FINALIZE)], "max_tokens"),
                _body([_tool_use("u2", "finalize", {"reason": "done"})], "tool_use"),
            ], trace="trajectory", run_dir=run_dir)
            events = []
            for path in glob.glob(os.path.join(run_dir, "**", "events.jsonl"), recursive=True):
                with open(path) as handle:
                    events.extend(json.loads(line) for line in handle if line.strip())
        calls = [e for e in events if e.get("type") == "model_call"]
        self.assertEqual(len(calls), 2)
        first = calls[0]["payload"]
        self.assertEqual(first["tool_calls"],
                         {"returned": 1, "undispatchable": 1, "argument_errors": {"truncated": 1}})
        self.assertIs(first["truncated"], True)
        self.assertNotIn("raw_arguments", json.dumps(calls))


if __name__ == "__main__":
    unittest.main()
