"""AnthropicCompatClient wire-level behavior against a loopback stub.

Proves the review-required guarantee: one ``complete()`` is exactly one HTTP
POST (no internal retries), so ``model_call_limit`` is a strict upper bound on
actual provider wire requests even under retryable failures. Loopback only —
no external network.
"""
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer


from nexteval.agent import ModelRequest, ToolSpec
from nexteval.models import AnthropicCompatClient, ProviderRequestError
from nexteval.models.anthropic_compat import _messages_url


def _ok_payload(text: str) -> dict:
    return {
        "id": "msg_stub",
        "model": "stub-model",
        "stop_reason": "end_turn",
        "content": [{"type": "text", "text": text}],
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }


class _StubHandler(BaseHTTPRequestHandler):
    script: list[tuple[int, dict | None]] = []
    default: tuple[int, dict | None] = (200, _ok_payload("hello"))
    requests: list[dict] = []

    def do_POST(self) -> None:  # noqa: N802 (http.server API)
        length = int(self.headers.get("content-length", 0))
        body = json.loads(self.rfile.read(length)) if length else {}
        type(self).requests.append(
            {
                "path": self.path,
                "authorization": self.headers.get("authorization"),
                "x_api_key": self.headers.get("x-api-key"),
                "body": body,
            }
        )
        status, payload = (
            type(self).script.pop(0) if type(self).script else type(self).default
        )
        if status != 200 or payload is None:
            self.send_response(status)
            self.send_header("content-length", "0")
            self.end_headers()
            return
        data = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args) -> None:  # Silence test output.
        pass


class MessagesUrlTests(unittest.TestCase):
    def test_url_resolution(self) -> None:
        cases = {
            "https://gateway.example/api/v3": (
                "https://gateway.example/api/v3/v1/messages"
            ),
            "https://gateway.example/api/coding": (
                "https://gateway.example/api/coding/v1/messages"
            ),
            "https://gateway.example/api/coding/": (
                "https://gateway.example/api/coding/v1/messages"
            ),
            "https://api.anthropic.com": "https://api.anthropic.com/v1/messages",
            "https://example.com/v1": "https://example.com/v1/messages",
            "https://example.com/v1/": "https://example.com/v1/messages",
        }
        for base, expected in cases.items():
            self.assertEqual(_messages_url(base), expected, base)


class StubServerTests(unittest.TestCase):
    def setUp(self) -> None:
        _StubHandler.script = []
        _StubHandler.default = (200, _ok_payload("hello"))
        _StubHandler.requests = []
        self.server = HTTPServer(("127.0.0.1", 0), _StubHandler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def _client(self) -> AnthropicCompatClient:
        return AnthropicCompatClient(
            base_url=f"http://127.0.0.1:{self.port}/api/v3",
            model="stub-model",
            auth_token="stub-token",
            timeout_s=5.0,
        )

    def test_one_complete_is_exactly_one_http_request(self) -> None:
        _StubHandler.script = [(429, None)]  # Unclassified 429 fails closed.
        client = self._client()
        request = ModelRequest(messages=({"role": "user", "content": "hi"},))

        with self.assertRaises(ProviderRequestError) as caught:
            client.complete(request)
        self.assertEqual(caught.exception.category, "unknown")
        self.assertEqual(caught.exception.status_code, 429)
        self.assertFalse(caught.exception.retryable)
        self.assertEqual(len(_StubHandler.requests), 1)

        response = client.complete(request)
        self.assertEqual(len(_StubHandler.requests), 2)
        self.assertEqual(response.text, "hello")
        self.assertEqual(response.usage.prompt, 10)
        self.assertEqual(response.usage.completion, 5)

        first = _StubHandler.requests[0]
        self.assertEqual(first["path"], "/api/v3/v1/messages")
        self.assertEqual(first["authorization"], "Bearer stub-token")
        self.assertEqual(first["x_api_key"], "stub-token")
        self.assertEqual(first["body"]["model"], "stub-model")

    def test_transport_error_is_one_metered_failure(self) -> None:
        client = AnthropicCompatClient(
            base_url=f"http://127.0.0.1:{self.port}/api/v3",
            model="stub-model",
            auth_token="stub-token",
            timeout_s=0.5,
        )
        self.server.shutdown()  # Refuse further connections.
        self.server.server_close()
        with self.assertRaises(ProviderRequestError):
            client.complete(ModelRequest(messages=({"role": "user", "content": "hi"},)))
        # Restart a dummy server so tearDown has something to close.
        self.server = HTTPServer(("127.0.0.1", 0), _StubHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def test_describe_reports_single_request_semantics_without_secrets(self) -> None:
        described = dict(self._client().describe())
        self.assertEqual(described["requests_per_complete"], 1)
        self.assertNotIn("stub-token", json.dumps(described))

    def test_opt_in_thinking_is_sent_and_returned_reasoning_is_preserved(self) -> None:
        _StubHandler.default = (
            200,
            {
                "id": "msg_thinking",
                "model": "stub-model",
                "stop_reason": "end_turn",
                "content": [
                    {"type": "thinking", "thinking": "inspect geometry first"},
                    {"type": "text", "text": "answer"},
                ],
                "usage": {"input_tokens": 11, "output_tokens": 7},
            },
        )
        client = AnthropicCompatClient(
            base_url=f"http://127.0.0.1:{self.port}/api/v3",
            model="stub-model",
            auth_token="stub-token",
            thinking="enabled",
            thinking_budget_tokens=256,
            output_reserve_tokens=512,
        )
        response = client.complete(
            ModelRequest(
                messages=({"role": "user", "content": "hi"},),
                temperature=0.0,
            )
        )
        request_body = _StubHandler.requests[-1]["body"]
        self.assertEqual(
            request_body["thinking"], {"type": "enabled", "budget_tokens": 256}
        )
        self.assertEqual(request_body["temperature"], 1.0)
        self.assertEqual(response.text, "answer")
        self.assertEqual(response.reasoning, "inspect geometry first")
        self.assertEqual(response.provider_meta["reasoning_blocks"], 1)

    def test_native_tools_round_trip(self) -> None:
        """ToolSpec -> wire `tools`; tool turns -> content blocks; tool_use -> ModelToolCall."""

        _StubHandler.default = (
            200,
            {
                "id": "msg_tools",
                "model": "stub-model",
                "stop_reason": "tool_use",
                "content": [
                    {"type": "text", "text": "reading the diagnostic"},
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "read_diagnostic",
                        "input": {"name": "progress"},
                    },
                ],
                "usage": {"input_tokens": 12, "output_tokens": 7},
            },
        )
        client = self._client()
        spec = ToolSpec(
            name="read_diagnostic",
            description="read one diagnostic",
            input_schema={"type": "object", "properties": {"name": {"type": "string"}},
                          "additionalProperties": False, "required": ["name"]},
        )
        first = client.complete(
            ModelRequest(
                messages=(
                    {"role": "system", "content": "policy"},
                    {"role": "user", "content": "decide"},
                ),
                tools=(spec,),
                tool_choice="auto",
            )
        )
        body = _StubHandler.requests[-1]["body"]
        self.assertEqual(body["tools"], [spec.to_dict()])
        self.assertEqual(body["tool_choice"], {"type": "auto"})
        self.assertEqual(len(first.tool_calls), 1)
        call = first.tool_calls[0]
        self.assertEqual((call.id, call.name), ("toolu_1", "read_diagnostic"))
        self.assertEqual(dict(call.arguments), {"name": "progress"})
        self.assertEqual(first.text, "reading the diagnostic")

        # Continue the conversation with the assistant tool_call turn and two
        # provider-neutral tool results; they must become tool_use/tool_result
        # blocks, with consecutive tool turns folded into ONE user message.
        client.complete(
            ModelRequest(
                messages=(
                    {"role": "user", "content": "decide"},
                    {"role": "assistant", "content": first.text,
                     "tool_calls": [call.to_dict(),
                                    {"id": "toolu_2", "name": "read_memory",
                                     "arguments": {}}]},
                    {"role": "tool", "tool_call_id": "toolu_1",
                     "content": '{"ok": true}'},
                    {"role": "tool", "tool_call_id": "toolu_2",
                     "content": '{"ok": true, "data": {"entries": []}}'},
                ),
                tools=(spec,),
            )
        )
        body = _StubHandler.requests[-1]["body"]
        assistant = body["messages"][1]
        self.assertEqual(assistant["role"], "assistant")
        kinds = [block["type"] for block in assistant["content"]]
        self.assertEqual(kinds, ["text", "tool_use", "tool_use"])
        self.assertEqual(assistant["content"][1]["id"], "toolu_1")
        self.assertEqual(assistant["content"][1]["input"], {"name": "progress"})
        results = body["messages"][2]
        self.assertEqual(results["role"], "user")
        self.assertEqual(
            [block["type"] for block in results["content"]],
            ["tool_result", "tool_result"],
        )
        self.assertEqual(results["content"][0]["tool_use_id"], "toolu_1")
        self.assertEqual(len(body["messages"]), 3)  # tool turns folded, not split

    def test_required_and_named_tool_choice_map_to_provider_forms(self) -> None:
        client = self._client()
        spec = ToolSpec(name="t", description="d",
                        input_schema={"type": "object", "properties": {}})
        client.complete(ModelRequest(
            messages=({"role": "user", "content": "x"},),
            tools=(spec,), tool_choice="required"))
        self.assertEqual(_StubHandler.requests[-1]["body"]["tool_choice"],
                         {"type": "any"})
        client.complete(ModelRequest(
            messages=({"role": "user", "content": "x"},),
            tools=(spec,), tool_choice="t"))
        self.assertEqual(_StubHandler.requests[-1]["body"]["tool_choice"],
                         {"type": "tool", "name": "t"})

    def test_text_only_requests_are_wire_identical_to_before(self) -> None:
        client = self._client()
        client.complete(ModelRequest(messages=({"role": "user", "content": "hi"},)))
        body = _StubHandler.requests[-1]["body"]
        self.assertNotIn("tools", body)
        self.assertNotIn("tool_choice", body)
        self.assertEqual(body["messages"], [{"role": "user", "content": "hi"}])


if __name__ == "__main__":
    unittest.main()
