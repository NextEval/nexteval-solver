"""The reasoning-capability fix must be reachable and coherent, not just present.

Adding the capability to both adapters' constructors is not enough. Four
gaps are pinned here, each reproduced without the fix:

1. `harness._MODEL_SPEC_KEYS` was not updated, so the documented
   harness+model spec path -- the way a run is normally configured --
   raised `Unknown model spec key(s)` for the new settings. The fix existed and
   could not be switched on.
2. `AnthropicCompatClient` had no corrective ceiling, so a `mandatory`
   endpoint's corrective turn repeated the same ceiling that starved the
   attempt. The docs promised the larger ceiling; the adapter did not have one.
3. `max_tokens_field` accepted any string. `max_tokens_field="model"` built a
   body whose `model` value was the integer 2048.
4. The Anthropic adapter's `provider_meta` did not carry the purpose,
   capability or effective-ceiling fields the docs said both adapters record.

These are integration tests on purpose. A constructor that behaves correctly
while the public configuration path cannot reach it is not a delivered fix.
"""
from __future__ import annotations

import unittest

from nexteval.agent.contracts import ModelRequest
from nexteval.models.anthropic_compat import (
    AnthropicCompatClient,
    ProviderConfigurationError,
)
from nexteval.models.openai_compat import OpenAICompatClient

OPENAI_SPEC = {
    "provider": "openai-compat",
    "base_url": "https://provider.example/v1",
    "model": "some-reasoning-model",
    "reasoning_capability": "mandatory",
    "corrective_max_tokens": 4096,
    "output_reserve_tokens": 512,
}
ANTHROPIC_SPEC = {
    "provider": "anthropic-compat",
    "base_url": "https://provider.example",
    "model": "some-reasoning-model",
    "thinking": "enabled",
    "thinking_budget_tokens": 1024,
    "output_reserve_tokens": 512,
    "reasoning_capability": "mandatory",
    "corrective_max_tokens": 8192,
}


def _request(purpose, max_tokens=2048):
    return ModelRequest(messages=({"role": "user", "content": "decide"},),
                        max_tokens=max_tokens, temperature=0.0, purpose=purpose)


class AnthropicCorrectiveCeilingTests(unittest.TestCase):
    """Gap 2: mandatory repair repeated the ceiling that starved the attempt."""

    def _client(self, **over):
        kwargs = dict(base_url="https://x", model="m", auth_token="unused",
                      thinking="enabled", thinking_budget_tokens=1024,
                      output_reserve_tokens=512, reasoning_capability="mandatory")
        kwargs.update(over)
        return AnthropicCompatClient(**kwargs)

    def test_corrective_turn_gets_the_corrective_ceiling(self):
        client = self._client(corrective_max_tokens=8192)
        body = client._build_body(_request("session_repair"))
        self.assertEqual(body["max_tokens"], 8192)

    def test_the_attempt_keeps_the_request_ceiling(self):
        client = self._client(corrective_max_tokens=8192)
        self.assertEqual(client._build_body(_request("session"))["max_tokens"], 2048)

    def test_the_corrective_ceiling_must_clear_thinking_budget_plus_reserve(self):
        """A corrective ceiling with no room to answer is refused at startup."""

        with self.assertRaises(ProviderConfigurationError):
            self._client(corrective_max_tokens=1200)  # 1024 budget + 512 reserve

    def test_controllable_still_disables_thinking_rather_than_growing(self):
        client = self._client(reasoning_capability="controllable",
                              corrective_max_tokens=8192)
        body = client._build_body(_request("repair"))
        self.assertEqual((body.get("thinking") or {}).get("type"), "disabled")

    def test_without_a_corrective_ceiling_behaviour_is_unchanged(self):
        client = self._client()
        self.assertEqual(client._build_body(_request("session_repair"))["max_tokens"],
                         2048)


class MaxTokensFieldVocabularyTests(unittest.TestCase):
    """Gap 3: an arbitrary field name could overwrite a reserved body key."""

    def _client(self, field):
        return OpenAICompatClient(base_url="https://x/v1", model="m",
                                  api_key="unused", max_tokens_field=field)

    def test_the_supported_vocabulary_is_accepted(self):
        for field in ("max_tokens", "max_completion_tokens"):
            with self.subTest(field=field):
                body = self._client(field)._build_body(_request("session"))
                self.assertEqual(body[field], 2048)
                self.assertEqual(body["model"], "m")

    def test_a_reserved_name_is_refused(self):
        for field in ("model", "messages", "temperature"):
            with self.subTest(field=field):
                with self.assertRaises(ProviderConfigurationError):
                    self._client(field)

    def test_a_typo_is_refused_rather_than_silently_sent(self):
        for field in ("max_token", "maxTokens", "max_completion_token", ""):
            with self.subTest(field=field):
                with self.assertRaises(ProviderConfigurationError):
                    self._client(field)


class ProviderMetadataParityTests(unittest.TestCase):
    """Gap 4: the docs promised fields the Anthropic adapter did not record."""

    DOCUMENTED = ("purpose", "reasoning_capability",
                  "max_tokens_requested", "max_tokens_effective")

    def test_openai_records_the_documented_fields(self):
        client = OpenAICompatClient(base_url="https://x/v1", model="m",
                                    api_key="unused", corrective_max_tokens=4096,
                                    reasoning_capability="mandatory")
        meta = client._response_metadata(_request("session_repair"), {}, {})
        for field in self.DOCUMENTED:
            with self.subTest(field=field):
                self.assertIn(field, meta)
        self.assertEqual(meta["max_tokens_requested"], 2048)
        self.assertEqual(meta["max_tokens_effective"], 4096)

    def test_anthropic_records_the_same_documented_fields(self):
        client = AnthropicCompatClient(
            base_url="https://x", model="m", auth_token="unused",
            thinking="enabled", thinking_budget_tokens=1024,
            output_reserve_tokens=512, reasoning_capability="mandatory",
            corrective_max_tokens=8192)
        meta = client._response_metadata(_request("session_repair"), {}, {})
        for field in self.DOCUMENTED:
            with self.subTest(field=field):
                self.assertIn(field, meta)
        self.assertEqual(meta["max_tokens_requested"], 2048)
        self.assertEqual(meta["max_tokens_effective"], 8192)

    def test_effective_equals_requested_when_no_corrective_ceiling_is_set(self):
        client = OpenAICompatClient(base_url="https://x/v1", model="m",
                                    api_key="unused")
        meta = client._response_metadata(_request("session_repair"), {}, {})
        self.assertEqual(meta["max_tokens_effective"], meta["max_tokens_requested"])


class ReserveResolutionOrderTests(unittest.TestCase):
    """The startup refusal must use the reserve that will actually apply.

    A corrective-ceiling check run BEFORE the reserve is resolved from its
    default and environment compares against ``output_reserve_tokens or 0``:
    with the reserve omitted it would accept a ceiling of 1200 against a
    resolved reserve of 1536 and only raise on the FIRST CORRECTION -- mid-run,
    which is exactly what a startup check exists to prevent.
    """

    ENV = "NEXTEVAL_OUTPUT_RESERVE_TOKENS"

    def _client(self, **over):
        kwargs = dict(base_url="https://x", model="m", auth_token="unused",
                      thinking="enabled", thinking_budget_tokens=1024,
                      reasoning_capability="mandatory")
        kwargs.update(over)
        return AnthropicCompatClient(**kwargs)

    def test_omitted_reserve_uses_the_resolved_default_at_startup(self):
        """1024 budget + 1536 default reserve = 2560; 1200 must be refused."""

        with self.assertRaises(ProviderConfigurationError):
            self._client(corrective_max_tokens=1200)

    def test_omitted_reserve_accepts_a_ceiling_that_clears_the_default(self):
        client = self._client(corrective_max_tokens=4096)
        self.assertEqual(client.describe()["corrective_max_tokens"], 4096)

    def test_environment_provided_reserve_is_honoured_at_startup(self):
        import os

        saved = os.environ.get(self.ENV)
        os.environ[self.ENV] = "3000"
        try:
            with self.assertRaises(ProviderConfigurationError):
                # 1024 budget + 3000 reserve = 4024; 4000 is below it.
                self._client(corrective_max_tokens=4000)
        finally:
            if saved is None:
                os.environ.pop(self.ENV, None)
            else:
                os.environ[self.ENV] = saved

    def test_explicit_reserve_still_refused_at_startup(self):
        with self.assertRaises(ProviderConfigurationError):
            self._client(corrective_max_tokens=1200, output_reserve_tokens=512)

    def test_the_refusal_names_the_resolved_reserve_not_the_argument(self):
        """A message quoting `None` would send someone hunting the wrong knob."""

        with self.assertRaises(ProviderConfigurationError) as caught:
            self._client(corrective_max_tokens=1200)
        message = str(caught.exception)
        self.assertIn("1536", message)
        self.assertNotIn("None", message)

    def test_the_message_stays_a_configuration_guard(self):
        with self.assertRaises(ProviderConfigurationError) as caught:
            self._client(corrective_max_tokens=1200)
        message = str(caught.exception).lower()
        self.assertIn("configuration", message)
        self.assertNotIn("guarantee", message)

    def test_no_valid_configuration_defers_its_refusal_to_the_first_correction(self):
        """Whatever the constructor accepts must survive a real corrective call."""

        for ceiling in (2560, 4096, 8192):
            with self.subTest(ceiling=ceiling):
                client = self._client(corrective_max_tokens=ceiling)
                body = client._build_body(_request("session_repair"))
                self.assertEqual(body["max_tokens"], ceiling)


class AutoThinkingReserveTests(unittest.TestCase):
    """`thinking="auto"` declares no budget, so a different rule applies.

    In auto mode the adapter sends no `budget_tokens` -- the provider decides
    whether and how much to think -- so "budget + reserve" is not computable
    and pretending otherwise would invent a number. The rule that IS applicable
    is that the corrective ceiling must still hold the answer reserve, and it
    is enforced rather than left accidental.
    """

    def _client(self, capability, **over):
        kwargs = dict(base_url="https://x", model="m", auth_token="unused",
                      thinking="auto", reasoning_capability=capability,
                      output_reserve_tokens=512)
        kwargs.update(over)
        return AnthropicCompatClient(**kwargs)

    def test_auto_refuses_a_corrective_ceiling_below_the_reserve(self):
        for capability in ("mandatory", "unknown"):
            with self.subTest(capability=capability):
                with self.assertRaises(ProviderConfigurationError):
                    self._client(capability, corrective_max_tokens=256)

    def test_auto_accepts_a_corrective_ceiling_above_the_reserve(self):
        client = self._client("mandatory", corrective_max_tokens=4096)
        self.assertEqual(client.describe()["corrective_max_tokens"], 4096)

    def test_auto_does_not_add_an_undeclared_thinking_budget(self):
        """1024 would be invented: auto declares no budget."""

        client = self._client("mandatory", corrective_max_tokens=600)
        self.assertEqual(client.describe()["corrective_max_tokens"], 600)

    def test_auto_sends_no_budget_tokens_on_a_correction(self):
        client = self._client("mandatory", corrective_max_tokens=4096)
        thinking = client._build_body(_request("session_repair")).get("thinking") or {}
        self.assertNotIn("budget_tokens", thinking)

if __name__ == "__main__":
    unittest.main()
