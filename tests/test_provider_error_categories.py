"""Typed provider failures through mocked urlopen; no sockets or live providers."""
from __future__ import annotations

import io
import json
import traceback
import unittest
import urllib.error
from unittest.mock import patch

from nexteval.agent.contracts import ModelRequest
from nexteval.models import (
    AnthropicCompatClient,
    OpenAICompatClient,
    ProviderRequestError,
)
from nexteval.models.anthropic_compat import _classify_http_error

_TOKEN = "stub-secret-provider-token"
_REQUEST = ModelRequest(messages=({"role": "user", "content": "hi"},))
_QUOTA_CODES = ("insufficient_quota", "quota_exceeded", "billing_hard_limit_reached")
_RATE_LIMIT_CODES = ("rate_limit", "rate_limit_exceeded", "rate_limit_error")


def _clients(token=_TOKEN, base_url="https://provider.invalid"):
    return (
        AnthropicCompatClient(
            base_url=base_url, model="stub-model", auth_token=token,
            thinking="disabled", timeout_s=7.0,
        ),
        OpenAICompatClient(
            base_url=base_url, model="stub-model", api_key=token, timeout_s=7.0,
        ),
    )


class ProviderRequestErrorTests(unittest.TestCase):
    def test_old_constructor_defaults_to_unknown_without_parsing_the_message(self):
        message = "HTTP 503: transport rate_limit_exceeded"
        error = ProviderRequestError(message)
        self.assertIsInstance(error, RuntimeError)
        self.assertEqual(error.args, (message,))
        self.assertEqual(str(error), message)
        self.assertEqual(error.category, "unknown")
        self.assertIsNone(error.status_code)
        self.assertFalse(error.retryable)

    def test_retryable_depends_only_on_explicit_category(self):
        for category in (
            "transport", "server", "rate_limit", "quota", "auth", "bad_request",
            "bad_response", "unknown", "custom", "SERVER", "",
        ):
            with self.subTest(category=category):
                error = ProviderRequestError("sanitized", category=category, status_code=429)
                self.assertEqual(error.category, category)
                self.assertEqual(error.status_code, 429)
                self.assertIs(error.retryable, category in {"transport", "server", "rate_limit"})

    def test_metadata_is_keyword_only(self):
        with self.assertRaises(TypeError):
            ProviderRequestError("sanitized", "server", 503)

    def test_shared_classifier_has_fail_closed_defaults(self):
        self.assertEqual(_classify_http_error(429, "rate_limit_exceeded"), "unknown")
        self.assertEqual(_classify_http_error(503, "not JSON"), "server")
        self.assertEqual(
            _classify_http_error(429, json.dumps({"error": {"type": "rate_limit_error"}})),
            "rate_limit",
        )


class ProviderErrorCategoryTests(unittest.TestCase):
    def _assert_failure(self, client, *, failure=None, body=None, category, status=None):
        if failure is not None:
            wire = patch("urllib.request.urlopen", side_effect=failure)
        else:
            wire = patch("urllib.request.urlopen", return_value=io.BytesIO(body))
        with wire as urlopen, self.assertRaises(ProviderRequestError) as caught:
            client.complete(_REQUEST)
        urlopen.assert_called_once()
        self.assertEqual(urlopen.call_args.args[0].get_method(), "POST")
        self.assertEqual(urlopen.call_args.kwargs, {"timeout": 7.0})
        error = caught.exception
        self.assertEqual(error.category, category)
        self.assertEqual(error.status_code, status)
        self.assertIs(error.retryable, category in {"transport", "server", "rate_limit"})
        self.assertIsNone(error.__cause__)
        self.assertTrue(error.__suppress_context__ or error.__context__ is None)
        self.assertNotIn(_TOKEN, str(error))
        self.assertNotIn(_TOKEN, repr(error))
        self.assertNotIn(_TOKEN, "".join(traceback.format_exception(error)))
        return error

    def _assert_http(self, status, body, category):
        raw = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        for client in _clients():
            with self.subTest(adapter=type(client).__name__, status=status, body=body):
                failure = urllib.error.HTTPError(
                    "https://provider.invalid", status, f"reason echoes {_TOKEN}",
                    {}, io.BytesIO(raw),
                )
                error = self._assert_failure(
                    client, failure=failure, category=category, status=status,
                )
                self.assertTrue(str(error).startswith(f"HTTP {status} from https://"))

    def test_auth_statuses(self):
        for status in (401, 403):
            self._assert_http(status, {"error": {"code": "rate_limit_exceeded"}}, "auth")

    def test_all_5xx_statuses_are_server_errors(self):
        for status in range(500, 600):
            self._assert_http(status, b"not JSON", "server")

    def test_bad_request_statuses(self):
        for status in (400, 404, 422):
            self._assert_http(status, {"error": {"code": "rate_limit_error"}}, "bad_request")

    def test_other_http_statuses_fail_closed(self):
        for status in (402, 408, 409, 418, 499, 600):
            self._assert_http(status, {"error": {"code": "rate_limit_error"}}, "unknown")

    def test_quota_429_is_not_retryable(self):
        for code in _QUOTA_CODES:
            for key in ("code", "type"):
                for value in (code, code.upper()):
                    self._assert_http(429, {"error": {key: value}}, "quota")

    def test_explicit_rate_limit_429_is_retryable(self):
        for code in _RATE_LIMIT_CODES:
            for key in ("code", "type"):
                for value in (code, code.upper()):
                    self._assert_http(429, {"error": {key: value}}, "rate_limit")

    def test_quota_wins_over_conflicting_rate_limit_field(self):
        for code, kind in (
            ("insufficient_quota", "rate_limit_error"),
            ("rate_limit_exceeded", "quota_exceeded"),
        ):
            self._assert_http(429, {"error": {"code": code, "type": kind}}, "quota")

    def test_unclassified_429_is_unknown_and_not_retryable(self):
        for body in (
            b"", b"not JSON", b"rate_limit_error", b"\xff",
            b'{"error": {"code": "rate_limit_error"}',
            b"[" * 2000 + b"0" + b"]" * 2000,
            b'{"error": {"code": ' + b"9" * 5000 + b"}}",
            None, [], "rate_limit_error", 429, {},
            {"code": "rate_limit_exceeded", "type": "rate_limit_error"},
            {"error": "rate_limit_exceeded"},
            {"error": [{"code": "rate_limit_exceeded"}]},
            {"error": {"code": None, "type": True}},
            {"error": {"code": ["rate_limit_exceeded"], "type": {"rate_limit": True}}},
            {"error": {"code": 429, "type": "resource_exhausted"}},
            {"error": {"code": "unknown", "message": "rate_limit_error: retry later"}},
            {"error": {"message": "insufficient_quota"}},
            {"error": {"code": "prefix_rate_limit_exceeded"}},
            {"error": {"type": "rate_limit_error_suffix"}},
            {"error": {"code": "rate limit exceeded"}},
            {"error": {"code": " rate_limit_error "}},
        ):
            self._assert_http(429, body, "unknown")

    def test_human_message_does_not_override_structured_code(self):
        self._assert_http(429, {"error": {
            "code": "rate_limit_exceeded", "message": "insufficient_quota; billing limit",
        }}, "rate_limit")
        self._assert_http(429, {"error": {
            "code": "insufficient_quota", "message": "rate limit exceeded; retry later",
        }}, "quota")

    def test_classification_uses_json_before_redaction_and_truncation(self):
        for code, category in (("insufficient_quota", "quota"), ("rate_limit_error", "rate_limit")):
            body = {"error": {"message": f"Bearer {_TOKEN}: " + "x" * 400, "code": code}}
            self._assert_http(429, body, category)

    def test_http_messages_are_capped_and_credentials_are_redacted(self):
        for token in (_TOKEN, "short"):
            for client in _clients(token, f"https://provider.invalid/{token}"):
                with self.subTest(adapter=type(client).__name__, token=token):
                    body = json.dumps({"error": {
                        "message": f"Bearer {token}: " + "x" * 400,
                        "code": "insufficient_quota",
                    }}).encode()
                    error = self._assert_failure(
                        client, failure=urllib.error.HTTPError(
                            "https://provider.invalid", 429, token, {}, io.BytesIO(body),
                        ), category="quota", status=429,
                    )
                    self.assertNotIn(token, str(error))
                    self.assertIn("<redacted-credential>", str(error))
                    self.assertLessEqual(len(str(error)), 300)

    def test_url_userinfo_query_and_fragment_are_not_reported(self):
        base = "https://username:password@provider.invalid/v1?api_key=query-secret#fragment-secret"
        for client in _clients(base_url=base):
            with self.subTest(adapter=type(client).__name__):
                error = self._assert_failure(
                    client, failure=urllib.error.HTTPError(
                        base, 401, "unauthorized", {}, io.BytesIO(b"{}"),
                    ), category="auth", status=401,
                )
                for secret in ("username", "password", "query-secret", "fragment-secret"):
                    self.assertNotIn(secret, str(error))

    def test_unreadable_http_error_body_keeps_status_classification(self):
        class UnreadableBody(io.BytesIO):
            def read(self, *args):
                raise OSError(f"body read failed: {_TOKEN}")

        for status, category in ((429, "unknown"), (503, "server")):
            for client in _clients():
                with self.subTest(adapter=type(client).__name__, status=status):
                    self._assert_failure(
                        client, failure=urllib.error.HTTPError(
                            "https://provider.invalid", status, "failure", {}, UnreadableBody(),
                        ), category=category, status=status,
                    )

    def test_url_timeout_and_os_errors_are_sanitized_transport_errors(self):
        for failure_type in (urllib.error.URLError, TimeoutError, OSError):
            for client in _clients():
                with self.subTest(adapter=type(client).__name__, failure=failure_type.__name__):
                    error = self._assert_failure(
                        client, failure=failure_type(f"failure echoes Bearer {_TOKEN}"),
                        category="transport",
                    )
                    self.assertIn("Transport error", str(error))
                    self.assertIn("<redacted-credential>", str(error))

    def test_response_read_failure_is_transport(self):
        class UnreadableResponse(io.BytesIO):
            def read(self, *args):
                raise OSError(f"response read failed: {_TOKEN}")

        for client in _clients():
            with self.subTest(adapter=type(client).__name__):
                with (
                    patch("urllib.request.urlopen", return_value=UnreadableResponse()) as urlopen,
                    self.assertRaises(ProviderRequestError) as caught,
                ):
                    client.complete(_REQUEST)
                urlopen.assert_called_once()
                self.assertEqual(caught.exception.category, "transport")
                self.assertTrue(caught.exception.retryable)
                self.assertNotIn(_TOKEN, str(caught.exception))

    def test_malformed_json_encoding_and_nonobject_json_are_not_retryable(self):
        for body in (
            b"", f"not JSON: {_TOKEN}".encode(), f'{{"secret": "{_TOKEN}"'.encode(),
            b"\xff", b"[]", b"null", b"true", b"123", json.dumps(_TOKEN).encode(),
            b"[" * 2000 + b"0" + b"]" * 2000, b"9" * 5000,
        ):
            for client in _clients():
                with self.subTest(adapter=type(client).__name__, body=body):
                    self._assert_failure(client, body=body, category="bad_response")

    def test_json_exception_detail_is_sanitized(self):
        for client in _clients():
            with self.subTest(adapter=type(client).__name__):
                self._assert_failure(
                    client, failure=json.JSONDecodeError(f"echo {_TOKEN}", "", 0),
                    category="bad_response",
                )

    def test_success_still_sends_one_post_and_returns_the_response(self):
        body = json.dumps({
            "content": [{"type": "text", "text": "hello"}],
            "choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
        }).encode()
        for client in _clients():
            with self.subTest(adapter=type(client).__name__):
                with patch("urllib.request.urlopen", return_value=io.BytesIO(body)) as urlopen:
                    response = client.complete(_REQUEST)
                urlopen.assert_called_once()
                self.assertEqual(urlopen.call_args.args[0].get_method(), "POST")
                self.assertEqual(response.text, "hello")
                self.assertEqual(client.describe()["requests_per_complete"], 1)
                self.assertNotIn(_TOKEN, repr(client))
                self.assertNotIn(_TOKEN, json.dumps(dict(client.describe())))


if __name__ == "__main__":
    unittest.main()
