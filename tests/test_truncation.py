"""Truncation at the provider boundary: controlling it, and reporting it.

A live run can fail largely through responses cut off at the completion
ceiling, invisibly unless the stack reports it. The mechanism: ``max_tokens``
caps thinking and answer together, thinking is emitted first, and
``thinking.budget_tokens`` is a target rather than a strict cap -- so a call
can be billed the entire ceiling and never begin its answer, and no
client-side arithmetic on the budget can prevent that. Asserted here, all
offline:

1. extended thinking is spent on the reasoning purposes only. Withholding it
   from a corrective turn is the one hard guarantee available that the turn's
   whole ceiling is free for its answer;
2. invalid budget/ceiling pairings and configurations without the declared
   output reserve are refused locally; the reserve is a startup guard, not a
   claim that provider thinking is capped;
3. both shipped adapters report truncation on the normalized
   ``ModelResponse.truncated``, a client that does not report it yields
   ``None`` -- unknown, not False -- and the metered trace event carries the
   normalized flag alongside the untouched raw provider metadata;
4. every call records the decoding parameters it was actually sent with, not
   the ones that were asked for -- extended thinking forces temperature 1, so
   a run configured at 0.0 was sampled at 1.0 and nothing said so;
5. how much of a completion was reasoning is captured where a metrics script
   finds it without knowing the adapter, and an endpoint that does not report
   it leaves ``None`` rather than a plausible-looking zero.

What a policy then *does* about it lives in ``test_repair.py``. The only
server used here is a loopback stub; nothing touches a network.
"""
from __future__ import annotations

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer


from nexteval import (
    ModelRequest,
    ModelResponse,
    TokenUsage,
)
from nexteval.models import (
    AnthropicCompatClient,
    FakeTextModel,
    OpenAICompatClient,
    ProviderConfigurationError,
    truncated_reply,
)

# A reply cut off mid-object: valid JSON never arrives, exactly as it looks in
# real truncated traces.
CUT_OFF = '{"tool": "direct_poll", "parameters": {"scale": 0.'


def _client(**kwargs) -> AnthropicCompatClient:
    """A client with no live endpoint: these tests build bodies, not requests."""

    return AnthropicCompatClient(
        base_url="http://127.0.0.1:1/api/v3",
        model="stub-model",
        auth_token="stub-token",
        **kwargs,
    )


class ThinkingBudgetValidityTests(unittest.TestCase):
    """2: invalid and under-reserved thinking configurations fail locally."""

    def test_a_budget_at_or_above_the_ceiling_is_refused(self) -> None:
        for max_tokens in (1024, 900):
            with self.subTest(max_tokens=max_tokens):
                client = _client(thinking="enabled", thinking_budget_tokens=1024)
                with self.assertRaises(ProviderConfigurationError) as caught:
                    client._build_body(
                        ModelRequest(messages=(), max_tokens=max_tokens)
                    )
                message = str(caught.exception)
                # Both numbers, so an operator sees what to change.
                self.assertIn(f"max_tokens={max_tokens}", message)
                self.assertIn("budget_tokens=1024", message)

    def test_the_refusal_does_not_promise_room_for_the_response(self) -> None:
        # The whole point of the rework: the message must not read as though
        # passing this check protects the answer from being crowded out.
        client = _client(thinking="enabled", thinking_budget_tokens=1024)
        with self.assertRaises(ProviderConfigurationError) as caught:
            client._build_body(ModelRequest(messages=(), max_tokens=1024))
        message = str(caught.exception)
        self.assertIn("target, not a cap", message)
        self.assertNotIn("reserve", message.lower())

    def test_no_request_is_built_when_the_budget_is_invalid(self) -> None:
        client = _client(thinking="enabled", thinking_budget_tokens=2048)
        with self.assertRaises(ProviderConfigurationError):
            client.complete(
                ModelRequest(
                    messages=({"role": "user", "content": "hi"},), max_tokens=2048
                )
            )

    def test_the_pilot_configuration_is_refused_by_default(self) -> None:
        client = _client(thinking="enabled", thinking_budget_tokens=1024)
        with self.assertRaises(ProviderConfigurationError) as caught:
            client._build_body(ModelRequest(messages=(), max_tokens=2048))
        message = str(caught.exception)
        self.assertIn("output_reserve_tokens=1536", message)
        self.assertIn("at least 2560", message)

    def test_headroom_equal_to_the_configured_reserve_passes(self) -> None:
        client = _client(
            thinking="enabled",
            thinking_budget_tokens=1024,
            output_reserve_tokens=512,
        )
        body = client._build_body(ModelRequest(messages=(), max_tokens=1536))
        self.assertEqual(body["thinking"], {"type": "enabled", "budget_tokens": 1024})

    def test_the_check_does_not_fire_when_thinking_is_off(self) -> None:
        for thinking in (None, "disabled", "auto"):
            with self.subTest(thinking=thinking):
                client = _client(thinking=thinking, thinking_budget_tokens=4096)
                body = client._build_body(ModelRequest(messages=(), max_tokens=16))
                self.assertNotIn("budget_tokens", body.get("thinking", {}))

    def test_output_reserve_is_configurable_and_described(self) -> None:
        client = _client(
            thinking="enabled", thinking_budget_tokens=1024,
            output_reserve_tokens=512,
        )
        body = client._build_body(ModelRequest(messages=(), max_tokens=1536))
        self.assertEqual(body["thinking"]["budget_tokens"], 1024)
        self.assertEqual(client.describe()["output_reserve_tokens"], 512)

    def test_a_nonsense_reserve_is_refused(self) -> None:
        with self.assertRaises(ProviderConfigurationError):
            _client(thinking="enabled", output_reserve_tokens=0)


class ThinkingPurposeTests(unittest.TestCase):
    """1: the adapter honours ``ModelRequest.purpose``.

    This is the load-bearing control. A corrective turn sent with thinking off
    is guaranteed the whole ``max_tokens`` for its answer; a corrective turn
    sent with thinking on has no such guarantee at any budget.
    """

    def _mode(self, client: AnthropicCompatClient, purpose: str) -> dict:
        body = client._build_body(
            ModelRequest(messages=(), max_tokens=4096, purpose=purpose)
        )
        return body

    def test_reasoning_purposes_think_and_corrective_purposes_do_not(self) -> None:
        client = _client(thinking="enabled", thinking_budget_tokens=1024)
        for purpose in ("attempt", "session"):
            with self.subTest(purpose=purpose):
                body = self._mode(client, purpose)
                self.assertEqual(body["thinking"]["type"], "enabled")
                self.assertEqual(body["thinking"]["budget_tokens"], 1024)
                # Extended thinking forces temperature 1.
                self.assertEqual(body["temperature"], 1.0)
        for purpose in ("repair", "session_repair"):
            with self.subTest(purpose=purpose):
                body = self._mode(client, purpose)
                self.assertEqual(body["thinking"], {"type": "disabled"})
                self.assertNotIn("budget_tokens", body["thinking"])
                # A formatting correction keeps the caller's temperature.
                self.assertEqual(body["temperature"], 0.0)

    def test_corrective_purposes_cannot_be_configured_to_think(self) -> None:
        with self.assertRaises(ProviderConfigurationError):
            _client(
                thinking="enabled",
                thinking_budget_tokens=1024,
                thinking_purposes=("repair",),
            )

    def test_auto_mode_still_hard_excludes_corrective_purposes(self) -> None:
        client = _client(thinking="auto")
        self.assertEqual(self._mode(client, "attempt")["thinking"], {"type": "auto"})
        for purpose in ("repair", "session_repair"):
            self.assertEqual(
                self._mode(client, purpose)["thinking"], {"type": "disabled"}
            )

    def test_an_empty_purpose_set_never_thinks(self) -> None:
        client = _client(
            thinking="enabled", thinking_budget_tokens=1024, thinking_purposes=()
        )
        self.assertEqual(self._mode(client, "attempt")["thinking"], {"type": "disabled"})

    def test_the_purpose_set_reads_the_environment(self) -> None:
        import os

        os.environ["NEXTEVAL_THINKING_PURPOSES"] = "attempt, session"
        try:
            client = _client(thinking="enabled", thinking_budget_tokens=1024)
            self.assertEqual(self._mode(client, "repair")["thinking"]["type"], "disabled")
            self.assertEqual(
                self._mode(client, "session")["thinking"]["type"], "enabled"
            )
            self.assertEqual(
                sorted(client.describe()["thinking_purposes"]), ["attempt", "session"]
            )
        finally:
            del os.environ["NEXTEVAL_THINKING_PURPOSES"]

    def test_a_corrective_turn_keeps_the_whole_ceiling_for_its_answer(self) -> None:
        # No thinking block with a budget goes out on this turn, so every one
        # of its max_tokens is available for text. That is the guarantee; it
        # holds at a max_tokens that would be invalid for an attempt.
        client = _client(thinking="enabled", thinking_budget_tokens=2048)
        body = client._build_body(
            ModelRequest(messages=(), max_tokens=512, purpose="repair")
        )
        self.assertEqual(body["thinking"], {"type": "disabled"})


def _anthropic_payload(
    stop_reason: object, present: bool = True, usage: dict | None = None
) -> dict:
    payload: dict = {
        "id": "msg_stub",
        "model": "stub-model",
        "content": [{"type": "text", "text": "hello"}],
        "usage": usage if usage is not None else {"input_tokens": 3, "output_tokens": 2},
    }
    if present:
        payload["stop_reason"] = stop_reason
    return payload


def _openai_payload(
    finish_reason: object, present: bool = True, usage: dict | None = None
) -> dict:
    choice: dict = {"index": 0, "message": {"role": "assistant", "content": "hello"}}
    if present:
        choice["finish_reason"] = finish_reason
    return {
        "id": "chatcmpl-stub",
        "model": "stub-model",
        "choices": [choice],
        "usage": usage
        if usage is not None
        else {"prompt_tokens": 3, "completion_tokens": 2},
    }


class _StubHandler(BaseHTTPRequestHandler):
    payload: dict = {}

    def do_POST(self) -> None:  # noqa: N802 (http.server API)
        length = int(self.headers.get("content-length", 0))
        if length:
            self.rfile.read(length)
        data = json.dumps(type(self).payload).encode("utf-8")
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args) -> None:
        pass


class NormalizedTruncationTests(unittest.TestCase):
    """3: one flag, whatever the provider calls it."""

    def setUp(self) -> None:
        self.server = HTTPServer(("127.0.0.1", 0), _StubHandler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def _anthropic(self) -> AnthropicCompatClient:
        return AnthropicCompatClient(
            base_url=f"http://127.0.0.1:{self.port}/api/v3",
            model="stub-model",
            auth_token="stub-token",
            timeout_s=5.0,
        )

    def _openai(self) -> OpenAICompatClient:
        return OpenAICompatClient(
            base_url=f"http://127.0.0.1:{self.port}/v1",
            model="stub-model",
            api_key="stub-key",
            timeout_s=5.0,
        )

    def test_anthropic_maps_stop_reason(self) -> None:
        cases = [("max_tokens", True), ("end_turn", False), ("tool_use", False)]
        for stop_reason, expected in cases:
            with self.subTest(stop_reason=stop_reason):
                _StubHandler.payload = _anthropic_payload(stop_reason)
                response = self._anthropic().complete(ModelRequest(messages=()))
                self.assertIs(response.truncated, expected)
                # The raw string survives untouched for audit.
                self.assertEqual(response.provider_meta["stop_reason"], stop_reason)

    def test_anthropic_reports_unknown_when_the_payload_says_nothing(self) -> None:
        _StubHandler.payload = _anthropic_payload(None, present=False)
        response = self._anthropic().complete(ModelRequest(messages=()))
        self.assertIsNone(response.truncated)

    def test_openai_maps_finish_reason(self) -> None:
        cases = [("length", True), ("stop", False), ("tool_calls", False)]
        for finish_reason, expected in cases:
            with self.subTest(finish_reason=finish_reason):
                _StubHandler.payload = _openai_payload(finish_reason)
                response = self._openai().complete(ModelRequest(messages=()))
                self.assertIs(response.truncated, expected)
                self.assertEqual(
                    response.provider_meta["finish_reason"], finish_reason
                )

    def test_openai_reports_unknown_when_the_payload_says_nothing(self) -> None:
        _StubHandler.payload = _openai_payload(None, present=False)
        response = self._openai().complete(ModelRequest(messages=()))
        self.assertIsNone(response.truncated)

    def test_a_client_that_does_not_report_truncation_yields_none(self) -> None:
        # The third-party TextModel case the Stable tier promises: a client
        # written before the field existed keeps working and says "unknown".
        model = FakeTextModel(["anything"])
        self.assertIsNone(model.complete(ModelRequest(messages=())).truncated)

    def test_the_fake_model_can_replay_a_truncated_reply(self) -> None:
        model = FakeTextModel([truncated_reply(CUT_OFF)])
        response = model.complete(ModelRequest(messages=()))
        self.assertIs(response.truncated, True)
        self.assertEqual(response.text, CUT_OFF)
        self.assertEqual(response.provider_meta["stop_reason"], "max_tokens")

    def test_a_scripted_model_response_is_replayed_verbatim(self) -> None:
        scripted = ModelResponse(text="x", reasoning="r", truncated=False)
        model = FakeTextModel([scripted])
        self.assertIs(model.complete(ModelRequest(messages=())), scripted)


class EffectiveDecodingTests(unittest.TestCase):
    """A record of what was requested is not a record of what was sent."""

    def setUp(self) -> None:
        self.server = HTTPServer(("127.0.0.1", 0), _StubHandler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        _StubHandler.payload = _anthropic_payload("end_turn")

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def _anthropic(self, **kwargs) -> AnthropicCompatClient:
        return AnthropicCompatClient(
            base_url=f"http://127.0.0.1:{self.port}/api/v3",
            model="stub-model",
            auth_token="stub-token",
            timeout_s=5.0,
            **kwargs,
        )

    def _meta(self, client, purpose: str = "attempt", temperature: float = 0.0):
        response = client.complete(
            ModelRequest(
                messages=({"role": "user", "content": "hi"},),
                max_tokens=4096,
                temperature=temperature,
                purpose=purpose,
            )
        )
        return response.provider_meta

    def test_a_thinking_call_records_the_temperature_it_was_forced_to(self) -> None:
        meta = self._meta(
            self._anthropic(thinking="enabled", thinking_budget_tokens=1024)
        )
        self.assertEqual(meta["temperature_requested"], 0.0)
        self.assertEqual(meta["temperature_effective"], 1.0)
        self.assertEqual(meta["thinking_effective"], "enabled")

    def test_a_corrective_call_records_the_temperature_it_kept(self) -> None:
        # No thinking on this purpose, so no override: the two agree.
        meta = self._meta(
            self._anthropic(thinking="enabled", thinking_budget_tokens=1024),
            purpose="repair",
        )
        self.assertEqual(meta["temperature_requested"], 0.0)
        self.assertEqual(meta["temperature_effective"], 0.0)
        self.assertEqual(meta["thinking_effective"], "disabled")

    def test_without_thinking_the_two_agree_and_the_mode_is_absent(self) -> None:
        meta = self._meta(self._anthropic(), temperature=0.3)
        self.assertEqual(meta["temperature_requested"], 0.3)
        self.assertEqual(meta["temperature_effective"], 0.3)
        self.assertIsNone(meta["thinking_effective"])

    def test_the_requested_value_is_still_recoverable(self) -> None:
        # The whole point: neither value is lost, whatever the override did.
        meta = self._meta(
            self._anthropic(thinking="enabled", thinking_budget_tokens=1024),
            temperature=0.2,
        )
        self.assertEqual(meta["temperature_requested"], 0.2)
        self.assertEqual(meta["temperature_effective"], 1.0)
        self.assertNotEqual(
            meta["temperature_requested"], meta["temperature_effective"]
        )

    def test_the_openai_adapter_records_the_same_pair(self) -> None:
        _StubHandler.payload = _openai_payload("stop")
        client = OpenAICompatClient(
            base_url=f"http://127.0.0.1:{self.port}/v1",
            model="stub-model",
            api_key="stub-key",
            timeout_s=5.0,
        )
        response = client.complete(
            ModelRequest(messages=(), max_tokens=64, temperature=0.4)
        )
        self.assertEqual(response.provider_meta["temperature_requested"], 0.4)
        self.assertEqual(response.provider_meta["temperature_effective"], 0.4)


class ThinkingTokenTests(unittest.TestCase):
    """5: measure what cannot be bounded, and never invent a zero.

    A thinking budget is a target, not a cap, so the share of a completion
    that went to reasoning is knowable only afterwards and only if the
    endpoint says. Whether it said is itself a fact worth keeping: an earlier
    archive cannot answer whether its gateway reported these details, because
    the adapter extracted two integers out of the usage object and dropped the
    rest before anything was written down.
    """

    def setUp(self) -> None:
        self.server = HTTPServer(("127.0.0.1", 0), _StubHandler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def _anthropic_usage(self, usage: dict):
        _StubHandler.payload = _anthropic_payload("end_turn", usage=usage)
        client = AnthropicCompatClient(
            base_url=f"http://127.0.0.1:{self.port}/api/v3",
            model="stub-model",
            auth_token="stub-token",
            timeout_s=5.0,
        )
        return client.complete(ModelRequest(messages=()))

    def _openai_usage(self, usage: dict):
        _StubHandler.payload = _openai_payload("stop", usage=usage)
        client = OpenAICompatClient(
            base_url=f"http://127.0.0.1:{self.port}/v1",
            model="stub-model",
            api_key="stub-key",
            timeout_s=5.0,
        )
        return client.complete(ModelRequest(messages=()))

    def test_the_reported_count_is_captured(self) -> None:
        response = self._anthropic_usage(
            {
                "input_tokens": 30,
                "output_tokens": 2048,
                "output_tokens_details": {"thinking_tokens": 1900},
            }
        )
        self.assertEqual(response.usage.thinking, 1900)

    def test_an_endpoint_that_does_not_report_it_says_unknown_not_zero(self) -> None:
        # A real gateway's shape. "It did not say" must not become "it did
        # not think": the second reading turns an unmeasured run into a cheap
        # one.
        response = self._anthropic_usage({"input_tokens": 3, "output_tokens": 2048})
        self.assertIsNone(response.usage.thinking)
        self.assertIsNot(response.usage.thinking, 0)

    def test_a_reported_zero_stays_a_zero(self) -> None:
        response = self._anthropic_usage(
            {
                "input_tokens": 3,
                "output_tokens": 40,
                "output_tokens_details": {"thinking_tokens": 0},
            }
        )
        self.assertEqual(response.usage.thinking, 0)
        self.assertIsNotNone(response.usage.thinking)

    def test_a_non_numeric_report_is_unknown(self) -> None:
        for reported in ("many", True, None, {}):
            with self.subTest(reported=reported):
                response = self._anthropic_usage(
                    {
                        "input_tokens": 3,
                        "output_tokens": 40,
                        "output_tokens_details": {"thinking_tokens": reported},
                    }
                )
                self.assertIsNone(response.usage.thinking)

    def test_the_openai_adapter_fills_the_same_field(self) -> None:
        # Different provider spelling, same normalized field: a metrics script
        # never has to know which adapter produced the run.
        response = self._openai_usage(
            {
                "prompt_tokens": 30,
                "completion_tokens": 900,
                "completion_tokens_details": {"reasoning_tokens": 700},
            }
        )
        self.assertEqual(response.usage.thinking, 700)
        plain = self._openai_usage({"prompt_tokens": 3, "completion_tokens": 9})
        self.assertIsNone(plain.usage.thinking)

    def test_the_count_is_part_of_the_completion_not_added_to_it(self) -> None:
        usage = TokenUsage(prompt=10, completion=100, thinking=60)
        self.assertEqual(usage.total, 110)
        self.assertEqual(usage.to_dict()["thinking"], 60)
        # Unknown is serialized explicitly; a key that disappears when unknown
        # would read as "this call did no thinking".
        self.assertIn("thinking", TokenUsage(prompt=1, completion=1).to_dict())
        self.assertIsNone(TokenUsage(prompt=1, completion=1).to_dict()["thinking"])

    def test_the_stable_field_is_appended_so_old_construction_still_works(self) -> None:
        self.assertIsNone(TokenUsage(4, 5).thinking)
        self.assertEqual(TokenUsage(4, 5).total, 9)

    def test_untrusted_raw_usage_is_not_copied_into_provider_meta(self) -> None:
        response = self._anthropic_usage(
            {
                "input_tokens": 3,
                "output_tokens": 40,
                "cache_read_input_tokens": 7,
                "authorization": "Bearer SECRET",
                "reasoning_text": "private reasoning",
                "output_tokens_details": {"thinking_tokens": 11},
            }
        )
        self.assertNotIn("usage_raw", response.provider_meta)
        self.assertEqual(response.usage.thinking, 11)
        openai = self._openai_usage(
            {"prompt_tokens": 3, "completion_tokens": 9, "authorization": "SECRET"}
        )
        self.assertNotIn("usage_raw", openai.provider_meta)


class MeteringTests(unittest.TestCase):
    def test_provider_meta_redaction_is_recursive(self) -> None:
        from nexteval.engine.metering import _redact_meta

        cleaned = _redact_meta(
            {
                "provider": "fake",
                "usage_raw": {
                    "authorization": "Bearer SECRET",
                    "nested": {"reasoning_text": "private", "count": 3},
                },
            }
        )
        serialized = json.dumps(cleaned)
        self.assertNotIn("SECRET", serialized)
        self.assertNotIn("private", serialized)
        self.assertEqual(cleaned["usage_raw"]["nested"]["count"], 3)

if __name__ == "__main__":
    unittest.main()
