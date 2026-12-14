"""Mandatory-thinking OpenAI-compatible models must not starve the action.

The failure this pins, reported from a live GLM 5.3 Flash endpoint: the model
can no longer be told to stop reasoning, reasoning is emitted first and shares
the completion ceiling with the answer, so a 2048-token ceiling is consumed by
reasoning and no actionable text is returned. The existing one-shot repair then
sends the *same* parameters and the model reasons again.

`OpenAICompatClient._build_body` never read `ModelRequest.purpose`, so the
corrective turn was byte-identical to the attempt in every parameter that
matters. The Anthropic adapter had purpose-aware thinking control; this one did
not. And for a mandatory-thinking model, "disable thinking on the repair" --
the Anthropic recovery -- is not available at all, so the recovery assumption
itself is wrong, not just missing.

What is pinned here is deliberately general. There is no model or provider name in any
assertion: the axis is a declared provider capability, because the next model
with this behavior will have a different name.

Nothing here stores hidden reasoning. Only token counts, lengths and structured
outcome metadata are asserted.
"""
from __future__ import annotations

import unittest

from nexteval.agent.contracts import ModelRequest
from nexteval.models.anthropic_compat import (
    CORRECTIVE_PURPOSES,
    ProviderConfigurationError,
)
from nexteval.models.openai_compat import OpenAICompatClient

BASE = "https://provider.example/v1"


def client(**kwargs):
    kwargs.setdefault("api_key", "unused-offline")
    return OpenAICompatClient(
        base_url=BASE, model="some-reasoning-model", **kwargs)


def request(purpose="session", max_tokens=2048):
    return ModelRequest(
        messages=({"role": "user", "content": "decide"},),
        max_tokens=max_tokens, temperature=0.0, purpose=purpose)


class PurposeAwarenessTests(unittest.TestCase):
    """The attempt and the corrective turn must be distinguishable."""

    def test_every_corrective_purpose_gets_the_corrective_ceiling(self):
        model = client(reasoning_capability="mandatory", corrective_max_tokens=8192)
        for purpose in sorted(CORRECTIVE_PURPOSES):
            with self.subTest(purpose=purpose):
                self.assertEqual(
                    model._build_body(request(purpose=purpose))["max_tokens"], 8192)

    def test_non_corrective_purposes_keep_the_request_ceiling(self):
        model = client(reasoning_capability="mandatory", corrective_max_tokens=8192)
        for purpose in ("attempt", "session"):
            with self.subTest(purpose=purpose):
                self.assertEqual(
                    model._build_body(request(purpose=purpose))["max_tokens"], 2048)


class PreflightRefusalTests(unittest.TestCase):
    def test_mandatory_with_a_ceiling_below_its_reserve_is_refused_at_startup(self):
        with self.assertRaises(ProviderConfigurationError) as caught:
            client(reasoning_capability="mandatory",
                   corrective_max_tokens=256, output_reserve_tokens=512)
        self.assertIn("reserve", str(caught.exception).lower())

    def test_a_request_ceiling_below_the_reserve_is_refused(self):
        model = client(reasoning_capability="mandatory", output_reserve_tokens=1024)
        with self.assertRaises(ProviderConfigurationError):
            model._build_body(request(purpose="session", max_tokens=512))

    def test_an_unknown_capability_name_is_refused_rather_than_assumed(self):
        with self.assertRaises(ProviderConfigurationError):
            client(reasoning_capability="probably-fine")

    def test_the_reserve_is_not_claimed_to_stop_provider_reasoning(self):
        """The guard is a configuration check, and the message must say so."""

        with self.assertRaises(ProviderConfigurationError) as caught:
            client(reasoning_capability="mandatory",
                   corrective_max_tokens=100, output_reserve_tokens=800)
        message = str(caught.exception).lower()
        self.assertIn("configuration", message)
        self.assertNotIn("guarantee", message)


class DescribeAndFingerprintTests(unittest.TestCase):
    def test_capability_and_ceilings_appear_in_describe(self):
        model = client(reasoning_capability="mandatory", corrective_max_tokens=8192,
                       output_reserve_tokens=512)
        described = model.describe()
        self.assertEqual(described["reasoning_capability"], "mandatory")
        self.assertEqual(described["corrective_max_tokens"], 8192)
        self.assertEqual(described["output_reserve_tokens"], 512)

    def test_describe_carries_no_secret(self):
        described = client(reasoning_capability="unknown").describe()
        self.assertNotIn("unused-offline", repr(described))
        self.assertNotIn("api_key", described)


class AnthropicAdapterCapabilityTests(unittest.TestCase):
    """The same defect, measured on the Anthropic-shaped route.

    `thinking={"type": "disabled"}` is not merely ineffective against a
    mandatory endpoint. Measured against a mandatory-thinking endpoint it
    is rejected outright:

        HTTP 400 InvalidParameter: thinking.type `disabled` ...

    So the adapter's corrective turn would fail as a PROVIDER ERROR, losing
    the decision to a transport failure instead of to the formatting problem
    the repair exists to fix. That is strictly worse than not repairing.
    """

    def _client(self, capability):
        from nexteval.models.anthropic_compat import AnthropicCompatClient

        return AnthropicCompatClient(
            base_url=BASE, model="some-reasoning-model", auth_token="unused-offline",
            thinking="enabled", thinking_budget_tokens=1024,
            output_reserve_tokens=512, reasoning_capability=capability)

    def test_controllable_still_disables_thinking_on_a_correction(self):
        client = self._client("controllable")
        for purpose in sorted(CORRECTIVE_PURPOSES):
            with self.subTest(purpose=purpose):
                self.assertEqual(client._thinking_mode(purpose), "disabled")

    def test_mandatory_never_sends_the_rejected_disable_directive(self):
        client = self._client("mandatory")
        for purpose in sorted(CORRECTIVE_PURPOSES):
            with self.subTest(purpose=purpose):
                self.assertNotEqual(client._thinking_mode(purpose), "disabled")

    def test_capability_appears_in_describe(self):
        self.assertEqual(
            self._client("mandatory").describe()["reasoning_capability"],
            "mandatory")

    def test_an_unknown_capability_name_is_refused(self):
        with self.assertRaises(ProviderConfigurationError):
            self._client("probably-fine")

if __name__ == "__main__":
    unittest.main()
