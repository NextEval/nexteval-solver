"""Captured prompts must never carry reasoning, credentials, or identity.

Prompt capture is the one trace feature that can turn a debug artefact into a
disclosure, so these are the tests that gate it. Defaults are pinned too: a
capture level that switched itself on would be the same failure as one that
leaked.
"""
from __future__ import annotations

import json
import unittest

from nexteval.trace.config import PRESETS, TraceConfig
from nexteval.trace.sanitize import (
    PROMPT_MODES,
    REDACTED,
    fingerprint,
    is_credential_env_name,
    redact_credentials,
    sanitize_exchange,
    strip_reasoning,
)


class CredentialEnvNameTests(unittest.TestCase):
    def test_credential_names_are_recognised_by_whole_token(self):
        for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "GITHUB_TOKEN",
                     "AWS_SECRET_ACCESS_KEY", "OPENAI_API_KEY", "DATABASE_PASSWORD",
                     "PGPASSWORD", "CLAUDE_CODE_OAUTH_TOKEN", "x-api-key", "MY_CREDENTIALS"):
            self.assertTrue(is_credential_env_name(name), name)

    def test_settings_with_credential_substrings_are_not_credentials(self):
        for name in ("TOKENIZERS_PARALLELISM", "MAX_TOKENS", "CLAUDE_CODE_MAX_OUTPUT_TOKENS",
                     "KEYRING_BACKEND", "SSH_AUTH_SOCK", "SECRETARY_MODE", "PWD", "HOME",
                     "TERM", "PATH", ""):
            self.assertFalse(is_credential_env_name(name), name)

SECRET = "sk-ant-" + "A" * 40
PREFIXED_SECRET = "ark-" + "b" * 32


class DefaultsTests(unittest.TestCase):
    def test_capture_is_off_by_default(self):
        self.assertEqual(TraceConfig().prompts, "off")

    def test_no_preset_below_develop_captures_anything(self):
        for preset in ("off", "summary", "trajectory", "debug"):
            with self.subTest(preset=preset):
                self.assertEqual(TraceConfig.from_preset(preset).prompts, "off")

    def test_develop_captures_fingerprints_not_bodies(self):
        self.assertEqual(TraceConfig.from_preset("develop").prompts, "fingerprint")

    def test_no_preset_at_all_records_bodies(self):
        """Recording what the model was sent has to be asked for explicitly."""

        for preset in PRESETS:
            with self.subTest(preset=preset):
                self.assertNotEqual(TraceConfig.from_preset(preset).prompts, "body")

    def test_unknown_mode_is_refused(self):
        with self.assertRaises(ValueError):
            TraceConfig(prompts="everything")

    def test_deny_tokens_are_counted_not_recorded(self):
        """Writing the identity into the manifest would defeat the redaction."""

        config = TraceConfig(prompts="body", prompt_deny_tokens=("BEALE",))
        self.assertEqual(config.to_dict()["prompt_deny_tokens"], 1)
        self.assertNotIn("BEALE", json.dumps(config.to_dict()))


class ReasoningTests(unittest.TestCase):
    def test_thinking_blocks_are_dropped(self):
        content = [{"type": "thinking", "thinking": "secret plan"},
                   {"type": "text", "text": "the answer"}]
        kept, dropped = strip_reasoning(content)
        self.assertEqual(dropped, 1)
        self.assertEqual(kept, [{"type": "text", "text": "the answer"}])

    def test_every_reasoning_spelling_is_dropped(self):
        for kind in ("thinking", "redacted_thinking", "reasoning",
                     "reasoning_content", "extended_thinking"):
            with self.subTest(kind=kind):
                _, dropped = strip_reasoning([{"type": kind, "text": "x"}])
                self.assertEqual(dropped, 1, f"{kind} survived")

    def test_plain_text_is_never_treated_as_reasoning(self):
        kept, dropped = strip_reasoning("just an answer")
        self.assertEqual((kept, dropped), ("just an answer", 0))

    def test_reasoning_never_reaches_a_captured_record(self):
        record = sanitize_exchange(
            messages=[{"role": "user", "content": [
                {"type": "thinking", "thinking": "hidden chain of thought"},
                {"type": "text", "text": "visible"}]}],
            response_content=[{"type": "thinking", "thinking": "more hidden"},
                              {"type": "text", "text": "reply"}],
            mode="body")
        blob = json.dumps(record)
        self.assertNotIn("hidden chain of thought", blob)
        self.assertNotIn("more hidden", blob)
        self.assertIn("visible", blob)

    def test_the_presence_of_reasoning_is_still_recorded(self):
        """Dropped silently would hide that the provider was reasoning at all."""

        record = sanitize_exchange(
            messages=[{"role": "user", "content": [
                {"type": "thinking", "thinking": "x"}]}],
            mode="body")
        self.assertEqual(record["request"][0]["reasoning_blocks_dropped"], 1)


class CredentialTests(unittest.TestCase):
    def test_a_provider_token_is_redacted(self):
        self.assertNotIn(SECRET, redact_credentials(f"key={SECRET} rest"))
        self.assertIn(REDACTED, redact_credentials(f"key={SECRET} rest"))

    def test_several_vendors(self):
        for secret in (SECRET, PREFIXED_SECRET, "gsk_" + "c" * 30, "AKIA" + "D" * 16):
            with self.subTest(secret=secret[:8]):
                self.assertNotIn(secret, redact_credentials(f"x {secret} y"))

    def test_an_authorization_header_is_redacted(self):
        text = "Authorization: Bearer abc123def456"
        self.assertNotIn("abc123def456", redact_credentials(text))

    def test_ordinary_words_are_not_redacted(self):
        """The anchors exist because a loose pattern corrupted an archive."""

        for benign in ("task-agent", "task-instructions", "sk-", "ark",
                       "arkangel", "a task-agent runs here"):
            with self.subTest(text=benign):
                self.assertEqual(redact_credentials(benign), benign)

    def test_a_credential_in_a_prompt_never_reaches_the_record(self):
        record = sanitize_exchange(
            messages=[{"role": "user", "content": f"use {SECRET} please"}],
            response_text=f"ok {PREFIXED_SECRET}", mode="body")
        blob = json.dumps(record)
        self.assertNotIn(SECRET, blob)
        self.assertNotIn(PREFIXED_SECRET, blob)

    def test_a_credential_in_tool_call_arguments_is_redacted(self):
        record = sanitize_exchange(
            messages=[], tool_calls=[{"name": "f", "arguments": f'{{"k": "{SECRET}"}}'}],
            mode="body")
        self.assertNotIn(SECRET, json.dumps(record))


class LabelledCredentialTests(unittest.TestCase):
    """A credential with no vendor prefix, recognised only by its label.

    ``metering`` applies ``redact_credentials`` to provider error text
    precisely because "a provider error can quote the request URL or an
    echoed header, and either can carry a credential". A labelled pattern
    anchored on ``\\b`` does not match after an underscore: it would catch a
    bare ``api_key=...`` and miss
    ``ANTHROPIC_API_KEY=...``, the form an environment variable actually
    has. It also did not know the labels
    ``metering._SENSITIVE_META_KEYS`` already drops from provider metadata,
    nor a token carried in a URL query string.
    """

    OPAQUE = "OPAQUEVALUE123456"

    def test_the_environment_variable_form_is_redacted(self):
        """``\\b`` fails after an underscore; the env name is the real shape."""

        for text in (f"ANTHROPIC_API_KEY={self.OPAQUE}",
                     f"VENDOR_API_KEY: {self.OPAQUE}",
                     f"ANTHROPIC_AUTH_TOKEN={self.OPAQUE}",
                     f"PREFIXED_SECRET={self.OPAQUE}"):
            with self.subTest(label=text.split("=")[0].split(":")[0]):
                self.assertNotIn(self.OPAQUE, redact_credentials(text))

    def test_the_metering_vocabulary_is_covered(self):
        """A word worth dropping from a dict key is worth dropping from text."""

        for label in ("api_key", "auth_token", "access_token", "refresh_token",
                      "client_secret", "private_key", "password", "credential"):
            with self.subTest(label=label):
                self.assertNotIn(
                    self.OPAQUE, redact_credentials(f"{label}={self.OPAQUE}"))

    def test_a_token_in_a_url_query_is_redacted(self):
        """The exact case the metering comment names: an echoed request URL."""

        text = f"HTTP 401 for https://host/v1/messages?access_token={self.OPAQUE}"
        self.assertNotIn(self.OPAQUE, redact_credentials(text))

    def test_an_assignment_separator_is_required_for_these_labels(self):
        """Prose keeps its words; only an assignment loses its line."""

        for benign in ("the secret sauce of the method",
                       "credentials are read from the environment",
                       "no password was supplied",
                       "tokens: 500 remaining",
                       '{"prompt_tokens": 128, "completion_tokens": 64}'):
            with self.subTest(text=benign):
                self.assertEqual(redact_credentials(benign), benign)

    def test_run_identity_and_digests_survive(self):
        """Redaction must not eat the fields a trace is read by."""

        for benign in ("run_id 3f2a1c9e-7b4d-4a6f-9c1e-2d8b5a0f7e63",
                       "prompt_sha256 " + "9f" * 32,
                       "model_call_limit=60",
                       "max_tokens: 1024"):
            with self.subTest(text=benign):
                self.assertEqual(redact_credentials(benign), benign)

    def test_the_header_labels_still_need_no_separator(self):
        self.assertNotIn(
            self.OPAQUE, redact_credentials(f"Authorization Bearer {self.OPAQUE}"))


class IdentityTests(unittest.TestCase):
    def test_a_denied_token_redacts_the_whole_record(self):
        """A prompt that names the problem is compromised as a whole."""

        record = sanitize_exchange(
            messages=[{"role": "user", "content": "minimise BEALE from x0"}],
            mode="body", deny_tokens=("BEALE",))
        self.assertTrue(record["request"][0]["identity_redacted"])
        self.assertNotIn("BEALE", json.dumps(record))
        self.assertNotIn("x0", json.dumps(record))

    def test_matching_is_case_insensitive(self):
        record = sanitize_exchange(
            messages=[{"role": "user", "content": "solve beale now"}],
            mode="body", deny_tokens=("BEALE",))
        self.assertNotIn("beale", json.dumps(record).lower())

    def test_a_denied_token_in_the_response_is_redacted(self):
        record = sanitize_exchange(
            messages=[], response_text="this is clearly Rosenbrock",
            mode="body", deny_tokens=("rosenbrock",))
        self.assertTrue(record["response"]["identity_redacted"])
        self.assertNotIn("Rosenbrock", json.dumps(record))

    def test_identity_redaction_applies_in_fingerprint_mode_too(self):
        record = sanitize_exchange(
            messages=[{"role": "user", "content": "BEALE"}],
            mode="fingerprint", deny_tokens=("BEALE",))
        self.assertNotIn("BEALE", json.dumps(record))

    def test_an_unrelated_prompt_is_untouched(self):
        record = sanitize_exchange(
            messages=[{"role": "user", "content": "minimise the objective"}],
            mode="body", deny_tokens=("BEALE",))
        self.assertNotIn("identity_redacted", record["request"][0])


class ModeTests(unittest.TestCase):
    def test_off_records_nothing_at_all(self):
        self.assertEqual(
            sanitize_exchange(messages=[{"role": "user", "content": "secret-ish"}],
                              response_text="reply", mode="off"),
            {})

    def test_fingerprint_records_no_content(self):
        record = sanitize_exchange(
            messages=[{"role": "user", "content": "a distinctive prompt"}],
            response_text="a distinctive reply", mode="fingerprint")
        blob = json.dumps(record)
        self.assertNotIn("distinctive", blob)
        self.assertIn("fingerprint", blob)

    def test_fingerprint_is_stable_and_sensitive(self):
        self.assertEqual(fingerprint("abc"), fingerprint("abc"))
        self.assertNotEqual(fingerprint("abc"), fingerprint("abd"))

    def test_fingerprint_detects_a_changed_prompt(self):
        first = sanitize_exchange(messages=[{"role": "user", "content": "v1"}],
                                  mode="fingerprint")
        second = sanitize_exchange(messages=[{"role": "user", "content": "v2"}],
                                   mode="fingerprint")
        self.assertNotEqual(first["request"][0]["fingerprint"],
                            second["request"][0]["fingerprint"])

    def test_body_records_the_sanitized_text(self):
        record = sanitize_exchange(
            messages=[{"role": "user", "content": "plain question"}],
            response_text="plain answer", mode="body")
        self.assertEqual(record["request"][0]["content"], "plain question")
        self.assertEqual(record["response"]["content"], "plain answer")

    def test_an_unknown_mode_raises_rather_than_capturing_nothing(self):
        with self.assertRaises(ValueError):
            sanitize_exchange(messages=[], mode="verbose")

    def test_every_declared_mode_is_accepted(self):
        for mode in PROMPT_MODES:
            with self.subTest(mode=mode):
                sanitize_exchange(messages=[], mode=mode)

    def test_tool_calls_and_actions_are_observable(self):
        record = sanitize_exchange(
            messages=[], response_text="",
            tool_calls=[{"name": "submit_action",
                         "arguments": '{"tool": "poll_set"}'}],
            mode="body")
        self.assertEqual(record["response"]["tool_calls"][0]["name"], "submit_action")
        self.assertIn("poll_set", record["response"]["tool_calls"][0]["arguments"])


class MeteringIntegrationTests(unittest.TestCase):
    """Capture must be wired at the one place every provider call passes."""

    def _meter(self, **kwargs):
        from nexteval.agent.contracts import ModelRequest, TokenUsage
        from nexteval.engine.metering import MeteredTextModel

        class Response:
            truncated = False
            latency_s = 0.0
            provider_meta = {}
            raw_content = [{"type": "thinking", "thinking": "hidden"},
                           {"type": "text", "text": "answer"}]
            tool_calls = ()

            def __init__(self):
                self.text = "answer"
                self.usage = TokenUsage(prompt=1, completion=1)

        class Inner:
            def complete(self, request):
                return Response()

            def describe(self):
                return {"provider": "stub"}

        events = []
        meter = MeteredTextModel(Inner(), max_calls=None, max_tokens=None,
                                 on_event=lambda kind, payload: events.append((kind, payload)),
                                 **kwargs)
        meter.complete(ModelRequest(
            messages=({"role": "user", "content": f"prompt with {SECRET}"},),
            max_tokens=64))
        return events

    def test_default_metering_records_no_prompt(self):
        (_, payload), = self._meter()
        blob = json.dumps(payload, default=str)
        self.assertNotIn("prompt with", blob)
        self.assertNotIn("request", payload)

    def test_capture_reaches_the_event_when_enabled(self):
        (_, payload), = self._meter(prompt_capture="body")
        self.assertIn("request", payload)
        self.assertEqual(payload["prompt_mode"], "body")

    def test_captured_event_carries_no_credential_or_reasoning(self):
        (_, payload), = self._meter(prompt_capture="body")
        blob = json.dumps(payload, default=str)
        self.assertNotIn(SECRET, blob)
        self.assertNotIn("hidden", blob)

    def test_identity_tokens_are_honoured_through_the_meter(self):
        (_, payload), = self._meter(prompt_capture="body",
                                    prompt_deny_tokens=("prompt with",))
        self.assertNotIn("prompt with", json.dumps(payload, default=str))

    def test_a_provider_error_message_is_redacted(self):
        from nexteval.agent.contracts import ModelRequest
        from nexteval.engine.metering import MeteredTextModel

        class Failing:
            def complete(self, request):
                raise RuntimeError(f"POST https://host/v1?key={SECRET} failed")

            def describe(self):
                return {}

        events = []
        meter = MeteredTextModel(Failing(), max_calls=None, max_tokens=None,
                                 on_event=lambda k, p: events.append(p))
        with self.assertRaises(RuntimeError):
            meter.complete(ModelRequest(messages=(), max_tokens=8))
        self.assertNotIn(SECRET, json.dumps(events, default=str))




class ToolCallArgumentTests(unittest.TestCase):
    """Arguments are a disclosure surface too, not just message text.

    A tool call carries the point the agent chose and, in a leaky task, could
    carry the objective's name. Redaction that only looked at message content
    would miss all of it.
    """

    def test_a_denied_token_in_response_tool_arguments_is_redacted(self):
        record = sanitize_exchange(
            messages=[], response_text="",
            tool_calls=[{"name": "execute_action",
                         "arguments": '{"tool": "poll_set", "note": "BEALE"}'}],
            mode="body", deny_tokens=("BEALE",))
        self.assertNotIn("BEALE", json.dumps(record))

    def test_a_denied_token_in_request_tool_arguments_is_redacted(self):
        record = sanitize_exchange(
            messages=[{"role": "assistant", "content": "",
                       "tool_calls": [{"name": "execute_action",
                                       "arguments": '{"problem": "Rosenbrock"}'}]}],
            mode="body", deny_tokens=("rosenbrock",))
        self.assertNotIn("Rosenbrock", json.dumps(record))

    def test_redaction_is_case_insensitive_in_arguments(self):
        record = sanitize_exchange(
            messages=[], tool_calls=[{"name": "f", "arguments": '{"p": "beale"}'}],
            mode="body", deny_tokens=("BEALE",))
        self.assertNotIn("beale", json.dumps(record).lower())

    def test_arguments_survive_when_nothing_is_denied(self):
        record = sanitize_exchange(
            messages=[], tool_calls=[{"name": "f", "arguments": '{"count": 1}'}],
            mode="body", deny_tokens=("BEALE",))
        self.assertIn("count", json.dumps(record))

    def test_fingerprint_mode_also_redacts_denied_arguments(self):
        record = sanitize_exchange(
            messages=[], tool_calls=[{"name": "f", "arguments": '{"p": "BEALE"}'}],
            mode="fingerprint", deny_tokens=("BEALE",))
        self.assertNotIn("BEALE", json.dumps(record))

    def test_a_credential_in_request_tool_arguments_is_redacted(self):
        record = sanitize_exchange(
            messages=[{"role": "assistant", "content": "",
                       "tool_calls": [{"name": "f",
                                       "arguments": '{"k": "%s"}' % SECRET}]}],
            mode="body")
        self.assertNotIn(SECRET, json.dumps(record))


class ProviderErrorCaptureTests(unittest.TestCase):
    """A failed call is recorded too, and its message can carry a secret."""

    def _emit(self, exception, **kwargs):
        from nexteval.agent.contracts import ModelRequest
        from nexteval.engine.metering import MeteredTextModel

        class Failing:
            def complete(self, request):
                raise exception

            def describe(self):
                return {}

        events = []
        meter = MeteredTextModel(Failing(), max_calls=None, max_tokens=None,
                                 on_event=lambda kind, payload: events.append(payload),
                                 **kwargs)
        with self.assertRaises(type(exception)):
            meter.complete(ModelRequest(
                messages=({"role": "user", "content": "hi"},), max_tokens=8))
        return events

    def test_the_error_is_recorded_at_all(self):
        events = self._emit(RuntimeError("upstream exploded"))
        self.assertEqual(len(events), 1)
        self.assertFalse(events[0]["ok"])
        self.assertIn("upstream exploded", events[0]["error"])

    def test_a_credential_in_the_error_is_redacted(self):
        events = self._emit(RuntimeError(f"POST https://h/v1?key={SECRET} failed"))
        self.assertNotIn(SECRET, json.dumps(events, default=str))

    def test_an_authorization_header_in_the_error_is_redacted(self):
        events = self._emit(RuntimeError("rejected: Authorization: Bearer abc123def"))
        self.assertNotIn("abc123def", json.dumps(events, default=str))

    def test_the_error_path_records_no_prompt_even_when_capture_is_on(self):
        """A failed call has no response; the request must not leak instead."""

        events = self._emit(RuntimeError("boom"), prompt_capture="body")
        self.assertNotIn("request", events[0])


class FingerprintArgumentTests(unittest.TestCase):
    """Fingerprint mode must not write argument VALUES anywhere.

    Found in a live trace: message content was correctly reduced to a digest
    while tool_calls[].arguments was written in full -- parameter values, the
    chosen direction, and a 330-character free-text rationale. A "light" trace
    was carrying the heaviest thing in the exchange.
    """

    CALL = {"name": "execute_action",
            "arguments": {"tool": "direction_step",
                          "parameters": {"length": "2.0",
                                         "direction": [0.9032984, -0.9804634]},
                          "rationale": "Step along the last successful "
                                       "direction toward the valley floor."}}

    def _record(self, mode="fingerprint", deny=()):
        return sanitize_exchange(
            messages=[{"role": "assistant", "content": "", "tool_calls": [self.CALL]}],
            response_content=[], tool_calls=[self.CALL],
            mode=mode, deny_tokens=deny)

    def test_no_coordinate_appears_anywhere(self):
        blob = json.dumps(self._record())
        for fragment in ("0.9032984", "-0.9804634", "0.903", "2.0"):
            with self.subTest(fragment=fragment):
                self.assertNotIn(fragment, blob)

    def test_no_rationale_text_appears(self):
        blob = json.dumps(self._record())
        self.assertNotIn("valley floor", blob)
        self.assertNotIn("last successful", blob)

    def test_no_raw_arguments_key_is_emitted(self):
        record = self._record()
        for call in record["request"][0]["tool_calls"]:
            self.assertNotIn("arguments", call)
        for call in record["response"]["tool_calls"]:
            self.assertNotIn("arguments", call)

    def test_the_shape_and_digest_are_kept(self):
        call = self._record()["request"][0]["tool_calls"][0]
        self.assertEqual(call["name"], "execute_action")
        self.assertIn("arguments_fingerprint", call)
        self.assertGreater(call["arguments_chars"], 0)
        self.assertEqual(call["arguments_shape"]["parameters"]["length"],
                         "numeric_string")

    def test_the_digest_still_distinguishes_two_calls(self):
        other = {"name": "execute_action",
                 "arguments": {"tool": "poll_set", "parameters": {"count": 2}}}
        a = sanitize_exchange(messages=[], tool_calls=[self.CALL],
                              mode="fingerprint")
        b = sanitize_exchange(messages=[], tool_calls=[other], mode="fingerprint")
        self.assertNotEqual(a["response"]["tool_calls"][0]["arguments_fingerprint"],
                            b["response"]["tool_calls"][0]["arguments_fingerprint"])

    def test_body_mode_still_records_the_values(self):
        """The fix must not turn body mode into fingerprint mode."""

        blob = json.dumps(self._record(mode="body"))
        self.assertIn("0.9032984", blob)
        self.assertIn("valley floor", blob)


class NestedArgumentRedactionTests(unittest.TestCase):
    """Deny tokens and credentials must reach nested argument values."""

    def _nested(self, leaf):
        return {"name": "execute_action",
                "arguments": {"tool": "poll_set",
                              "parameters": {"note": {"deep": [leaf]}}}}

    def test_a_denied_token_nested_two_levels_down_is_removed(self):
        record = sanitize_exchange(
            messages=[], tool_calls=[self._nested("solving BEALE now")],
            mode="body", deny_tokens=("BEALE",))
        self.assertNotIn("BEALE", json.dumps(record))

    def test_a_credential_nested_two_levels_down_is_redacted(self):
        record = sanitize_exchange(
            messages=[], tool_calls=[self._nested(SECRET)],
            mode="body", deny_tokens=())
        self.assertNotIn(SECRET, json.dumps(record))

    def test_nested_redaction_applies_on_the_request_side_too(self):
        call = self._nested(SECRET)
        record = sanitize_exchange(
            messages=[{"role": "assistant", "content": "", "tool_calls": [call]}],
            mode="body")
        self.assertNotIn(SECRET, json.dumps(record))

    def test_a_model_tool_call_object_is_not_silently_dropped(self):
        """Response-side calls arrive as objects, not mappings."""

        from nexteval.agent.contracts import ModelToolCall

        record = sanitize_exchange(
            messages=[], mode="body",
            tool_calls=[ModelToolCall(id="c1", name="execute_action",
                                      arguments={"tool": "poll_set"})])
        self.assertEqual(len(record["response"]["tool_calls"]), 1)
        self.assertEqual(record["response"]["tool_calls"][0]["name"],
                         "execute_action")


if __name__ == "__main__":
    unittest.main()
