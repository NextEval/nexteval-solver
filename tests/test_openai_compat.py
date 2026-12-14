"""OpenAICompatClient wire behavior and error hygiene, loopback only."""
from __future__ import annotations

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from nexteval.agent.contracts import ModelRequest
from nexteval.models import (
    AnthropicCompatClient,
    AzureOpenAICompatClient,
    OpenAICompatClient,
    ProviderConfigurationError,
    ProviderRequestError,
)
from nexteval.models.openai_compat import (
    _azure_chat_completions_url,
    _chat_completions_url,
)


def _ok_payload(text: str, reasoning: str | None = None) -> dict:
    message: dict = {"role": "assistant", "content": text}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    return {
        "id": "chatcmpl-stub",
        "model": "stub-model",
        "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 4},
    }


class _StubHandler(BaseHTTPRequestHandler):
    script: list[tuple[int, bytes | None]] = []
    default: tuple[int, bytes | None] = (200, json.dumps(_ok_payload("hi")).encode())
    requests: list[dict] = []

    def do_POST(self) -> None:  # noqa: N802 (http.server API)
        length = int(self.headers.get("content-length", 0))
        body = json.loads(self.rfile.read(length)) if length else {}
        type(self).requests.append(
            {
                "path": self.path,
                "authorization": self.headers.get("authorization"),
                "api_key": self.headers.get("api-key"),
                "body": body,
            }
        )
        status, payload = (
            type(self).script.pop(0) if type(self).script else type(self).default
        )
        data = payload or b""
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        if data:
            self.wfile.write(data)

    def log_message(self, *args) -> None:
        pass


class UrlTests(unittest.TestCase):
    def test_chat_completions_resolution(self) -> None:
        cases = {
            "https://api.deepseek.com": "https://api.deepseek.com/chat/completions",
            "https://api.deepseek.com/v1": "https://api.deepseek.com/v1/chat/completions",
            "https://gateway.example/api/v3": (
                "https://gateway.example/api/v3/chat/completions"
            ),
            "https://x.example/chat/completions": "https://x.example/chat/completions",
        }
        for base, expected in cases.items():
            self.assertEqual(_chat_completions_url(base), expected, base)

    def test_azure_deployment_url(self) -> None:
        self.assertEqual(
            _azure_chat_completions_url(
                "https://resource.openai.azure.com", "my deployment", "2024-10-21"
            ),
            "https://resource.openai.azure.com/openai/deployments/my%20deployment/"
            "chat/completions?api-version=2024-10-21",
        )
        self.assertEqual(
            _azure_chat_completions_url(
                "https://resource.openai.azure.com/openai/deployments/deploy",
                "ignored",
                "2024-10-21",
            ),
            "https://resource.openai.azure.com/openai/deployments/deploy/"
            "chat/completions?api-version=2024-10-21",
        )


class OpenAICompatClientTests(unittest.TestCase):
    def setUp(self) -> None:
        _StubHandler.script = []
        _StubHandler.default = (200, json.dumps(_ok_payload("hi")).encode())
        _StubHandler.requests = []
        self.server = HTTPServer(("127.0.0.1", 0), _StubHandler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def _client(self, **kwargs) -> OpenAICompatClient:
        return OpenAICompatClient(
            base_url=f"http://127.0.0.1:{self.port}",
            model="stub-model",
            api_key="stub-openai-token",
            timeout_s=5.0,
            **kwargs,
        )

    def test_one_complete_is_exactly_one_post(self) -> None:
        _StubHandler.script = [(429, b"{}")]
        client = self._client()
        request = ModelRequest(messages=({"role": "user", "content": "hi"},))
        with self.assertRaises(ProviderRequestError):
            client.complete(request)
        self.assertEqual(len(_StubHandler.requests), 1)
        response = client.complete(request)
        self.assertEqual(len(_StubHandler.requests), 2)
        self.assertEqual(response.text, "hi")
        self.assertEqual(response.usage.prompt, 12)
        self.assertEqual(response.usage.completion, 4)
        sent = _StubHandler.requests[0]
        self.assertEqual(sent["path"], "/chat/completions")
        self.assertEqual(sent["authorization"], "Bearer stub-openai-token")
        self.assertEqual(sent["body"]["model"], "stub-model")

    def test_reasoning_content_is_preserved(self) -> None:
        _StubHandler.default = (
            200,
            json.dumps(_ok_payload("answer", reasoning="chain of thought")).encode(),
        )
        response = self._client().complete(
            ModelRequest(messages=({"role": "user", "content": "hi"},))
        )
        self.assertEqual(response.text, "answer")
        self.assertEqual(response.reasoning, "chain of thought")
        self.assertEqual(response.provider_meta["reasoning_chars"], len("chain of thought"))

    def test_extra_body_is_sent_but_cannot_override_reserved_fields(self) -> None:
        client = self._client(extra_body={"thinking": {"type": "disabled"}})
        client.complete(ModelRequest(messages=({"role": "user", "content": "x"},)))
        body = _StubHandler.requests[-1]["body"]
        self.assertEqual(body["thinking"], {"type": "disabled"})
        with self.assertRaises(ProviderConfigurationError):
            self._client(extra_body={"model": "sneaky"})

    def test_error_body_echoing_the_token_is_redacted(self) -> None:
        echo = json.dumps({"error": "bad auth: Bearer stub-openai-token"}).encode()
        _StubHandler.script = [(401, echo)]
        with self.assertRaises(ProviderRequestError) as caught:
            self._client().complete(
                ModelRequest(messages=({"role": "user", "content": "hi"},))
            )
        text = str(caught.exception)
        self.assertNotIn("stub-openai-token", text)
        self.assertIn("<redacted-credential>", text)

    def test_anthropic_client_redacts_echoed_token_too(self) -> None:
        echo = json.dumps({"error": "echo stub-anthropic-token"}).encode()
        _StubHandler.script = [(400, echo)]
        client = AnthropicCompatClient(
            base_url=f"http://127.0.0.1:{self.port}/api/v3",
            model="stub-model",
            auth_token="stub-anthropic-token",
            timeout_s=5.0,
        )
        with self.assertRaises(ProviderRequestError) as caught:
            client.complete(ModelRequest(messages=({"role": "user", "content": "x"},)))
        self.assertNotIn("stub-anthropic-token", str(caught.exception))

    def test_describe_carries_no_secret(self) -> None:
        described = dict(self._client(extra_body={"thinking": {"type": "enabled"}}).describe())
        serialized = json.dumps(described)
        self.assertNotIn("stub-openai-token", serialized)
        self.assertEqual(described["requests_per_complete"], 1)
        self.assertEqual(described["extra_body_keys"], ["thinking"])

    def test_missing_configuration_is_a_configuration_error(self) -> None:
        import os

        saved = {
            key: os.environ.pop(key, None)
            for key in (
                "NEXTEVAL_OPENAI_BASE_URL",
                "OPENAI_BASE_URL",
                "NEXTEVAL_OPENAI_MODEL",
                "OPENAI_MODEL",
                "NEXTEVAL_OPENAI_API_KEY",
                "OPENAI_API_KEY",
            )
        }
        try:
            with self.assertRaises(ProviderConfigurationError):
                OpenAICompatClient()
        finally:
            for key, value in saved.items():
                if value is not None:
                    os.environ[key] = value


class AzureOpenAICompatClientTests(unittest.TestCase):
    def setUp(self) -> None:
        _StubHandler.script = []
        _StubHandler.default = (200, json.dumps(_ok_payload("hi")).encode())
        _StubHandler.requests = []
        self.server = HTTPServer(("127.0.0.1", 0), _StubHandler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def _client(self, **kwargs) -> AzureOpenAICompatClient:
        return AzureOpenAICompatClient(
            endpoint=f"http://127.0.0.1:{self.port}",
            deployment="stub deployment",
            api_version="2024-10-21",
            api_key="stub-azure-token",
            timeout_s=5.0,
            **kwargs,
        )

    def test_azure_wire_contract_uses_deployment_and_api_key(self) -> None:
        response = self._client().complete(
            ModelRequest(messages=({"role": "user", "content": "hi"},))
        )
        self.assertEqual(response.text, "hi")
        sent = _StubHandler.requests[-1]
        self.assertEqual(
            sent["path"],
            "/openai/deployments/stub%20deployment/chat/completions?"
            "api-version=2024-10-21",
        )
        self.assertEqual(sent["api_key"], "stub-azure-token")
        self.assertIsNone(sent["authorization"])
        self.assertNotIn("model", sent["body"])

    def test_azure_description_is_safe_and_explicit(self) -> None:
        described = dict(self._client().describe())
        serialized = json.dumps(described)
        self.assertNotIn("stub-azure-token", serialized)
        self.assertEqual(described["provider"], "azure-openai")
        self.assertEqual(described["deployment"], "stub deployment")
        self.assertEqual(described["api_version"], "2024-10-21")
        self.assertEqual(described["auth_scheme"], "api-key")


if __name__ == "__main__":
    unittest.main()
