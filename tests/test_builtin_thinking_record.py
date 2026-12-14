"""The built-in adapters report sent and observed thinking separately.

``thinking_sent`` is the control a request carried; ``thinking_observed`` is
what came back, and says so when a provider does not report reasoning tokens
(no returned reasoning is then not proof that none happened). Counts only.
Offline: scripted HTTP bodies.
"""
import io
import json
import unittest
from unittest.mock import patch

from nexteval import AnthropicCompatClient
from nexteval.agent.contracts import ModelRequest
from nexteval.models.openai_compat import OpenAICompatClient

REQUEST = ModelRequest(messages=({"role": "user", "content": "go"},))


def _complete(client, body):
    with patch("urllib.request.urlopen", side_effect=lambda *_a, **_k: io.BytesIO(
            json.dumps(body).encode())):
        return client.complete(REQUEST)


class AnthropicThinkingRecordTests(unittest.TestCase):
    def _meta(self, thinking, content, usage=None):
        client = AnthropicCompatClient(base_url="https://route.invalid", model="m",
                                       auth_token="OFFLINE_DUMMY_TOKEN", thinking=thinking)
        return _complete(client, {"content": content, "stop_reason": "end_turn",
                                  "model": "m", "usage": usage or {}}).provider_meta

    def test_disabled_with_no_reported_count_is_not_called_zero(self):
        meta = self._meta("disabled", [{"type": "text", "text": "ok"}])
        self.assertEqual((meta["thinking_requested"], meta["thinking_sent"]),
                         ("disabled", "disabled"))
        self.assertEqual(meta["thinking_effective"], meta["thinking_sent"], "compatibility alias")
        self.assertEqual(meta["thinking_observed"], "none_returned_unreported")
        self.assertIsNone(meta["thinking_tokens_reported"])

    def test_a_reported_zero_and_returned_reasoning_are_distinguished(self):
        meta = self._meta("disabled", [{"type": "text", "text": "ok"}],
                          usage={"output_tokens": 3,
                                 "output_tokens_details": {"thinking_tokens": 0}})
        self.assertEqual((meta["thinking_observed"], meta["thinking_tokens_reported"]),
                         ("none_returned", 0))
        meta = self._meta("disabled", [{"type": "thinking", "thinking": "secret"},
                                       {"type": "text", "text": "ok"}])
        self.assertEqual(meta["thinking_observed"], "returned")
        self.assertNotIn("secret", json.dumps(meta))

    def test_an_omitted_control_is_reported_as_omitted(self):
        meta = self._meta(None, [{"type": "text", "text": "ok"}])
        self.assertIsNone(meta["thinking_sent"])


class OpenAIThinkingRecordTests(unittest.TestCase):
    def _meta(self, message, usage=None, extra_body=None):
        client = OpenAICompatClient(base_url="https://route.invalid/v1", model="m",
                                    api_key="OFFLINE_DUMMY_TOKEN", extra_body=extra_body)
        return _complete(client, {"choices": [{"finish_reason": "stop", "message": message}],
                                  "model": "m", "usage": usage or {}}).provider_meta

    def test_the_extra_body_control_and_the_observation_are_recorded(self):
        meta = self._meta({"role": "assistant", "content": "ok"},
                          extra_body={"thinking": {"type": "disabled"}})
        self.assertEqual(meta["thinking_sent"], "disabled")
        self.assertEqual(meta["thinking_observed"], "none_returned_unreported")
        meta = self._meta({"role": "assistant", "content": "ok", "reasoning_content": "hmm"})
        self.assertEqual((meta["thinking_sent"], meta["thinking_observed"]), (None, "returned"))
        meta = self._meta({"role": "assistant", "content": "ok"},
                          usage={"completion_tokens_details": {"reasoning_tokens": 0}})
        self.assertEqual(meta["thinking_observed"], "none_returned")


if __name__ == "__main__":
    unittest.main()
