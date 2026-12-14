"""Verbatim replay of provider content blocks across multi-turn tool use.

Extended thinking returns SIGNED ``thinking``/``redacted_thinking`` blocks and
requires the complete, unmodified blocks back in the last assistant message
when tool results are returned. Text extracted into ``ModelResponse.reasoning``
cannot satisfy that: a signature does not survive normalization, and a turn
rebuilt from ``text`` + ``tool_calls`` is a different turn.

The defect this file exists to catch is INVISIBLE TO A SINGLE CALL -- it only
appears when an assistant turn carrying thinking blocks is sent back. So the
central test here is a two-call round trip, and the assertion is on the bytes
of the SECOND request body.

Loopback stub only; no external network, no provider account, no objective.
"""
import ast
import json
import pathlib
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from nexteval.agent import ModelRequest, ToolSpec
from nexteval.models import AnthropicCompatClient

SIGNATURE = "ErUBCkYIBBgCIkDkxQ3sLpZ1zY7O9wQ2fake+signature+bytes/for+test=="
REDACTED_PAYLOAD = "EroBCkYIBBgCIkC0opaque+redacted+blob+that+must+never+be+read"


def _thinking_tool_payload() -> dict:
    """A reply with thinking + redacted_thinking + text + tool_use."""

    return {
        "id": "msg_stub_1",
        "model": "stub-model",
        "stop_reason": "tool_use",
        "content": [
            {
                "type": "thinking",
                "thinking": "Consider the axis directions first.",
                "signature": SIGNATURE,
            },
            {"type": "redacted_thinking", "data": REDACTED_PAYLOAD},
            {"type": "text", "text": "Calling the probe."},
            {
                "type": "tool_use",
                "id": "toolu_01",
                "name": "dummy_probe",
                "input": {},
            },
        ],
        "usage": {
            "input_tokens": 11,
            "output_tokens": 7,
            "output_tokens_details": {"thinking_tokens": 4},
        },
    }


def _plain_text_payload(text: str = "done") -> dict:
    return {
        "id": "msg_stub_2",
        "model": "stub-model",
        "stop_reason": "end_turn",
        "content": [{"type": "text", "text": text}],
        "usage": {"input_tokens": 12, "output_tokens": 3},
    }


class _StubHandler(BaseHTTPRequestHandler):
    script: list[dict] = []
    default: dict = _plain_text_payload()
    requests: list[dict] = []

    def do_POST(self) -> None:  # noqa: N802 (http.server API)
        length = int(self.headers.get("content-length", 0))
        raw = self.rfile.read(length) if length else b"{}"
        type(self).requests.append({"raw": raw, "body": json.loads(raw)})
        payload = type(self).script.pop(0) if type(self).script else type(self).default
        data = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args) -> None:  # Silence test output.
        pass


class _StubServerCase(unittest.TestCase):
    def setUp(self) -> None:
        _StubHandler.script = []
        _StubHandler.default = _plain_text_payload()
        _StubHandler.requests = []
        self.server = HTTPServer(("127.0.0.1", 0), _StubHandler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def _client(self, **kwargs) -> AnthropicCompatClient:
        options = {
            "base_url": f"http://127.0.0.1:{self.port}/api/v3",
            "model": "stub-model",
            "auth_token": "stub-token",
            "timeout_s": 5.0,
        }
        options.update(kwargs)
        return AnthropicCompatClient(**options)

    @staticmethod
    def _tool() -> ToolSpec:
        return ToolSpec(
            name="dummy_probe",
            description="A no-op probe used only to force a tool_use block.",
            input_schema={"type": "object", "properties": {}},
        )


class RawContentCaptureTests(_StubServerCase):
    def test_provider_blocks_are_captured_verbatim(self) -> None:
        _StubHandler.script = [_thinking_tool_payload()]
        response = self._client().complete(
            ModelRequest(
                messages=({"role": "user", "content": "go"},),
                max_tokens=64,
                purpose="session",
                tools=(self._tool(),),
            )
        )
        self.assertEqual(
            list(response.raw_content), _thinking_tool_payload()["content"]
        )

    def test_signature_survives_capture(self) -> None:
        _StubHandler.script = [_thinking_tool_payload()]
        response = self._client().complete(
            ModelRequest(
                messages=({"role": "user", "content": "go"},),
                max_tokens=64,
                purpose="session",
            )
        )
        thinking = [b for b in response.raw_content if b.get("type") == "thinking"]
        self.assertEqual(len(thinking), 1)
        self.assertEqual(thinking[0]["signature"], SIGNATURE)

    def test_redacted_thinking_survives_and_is_not_decoded(self) -> None:
        """The opaque blob is carried, never interpreted or rendered."""

        _StubHandler.script = [_thinking_tool_payload()]
        response = self._client().complete(
            ModelRequest(
                messages=({"role": "user", "content": "go"},),
                max_tokens=64,
                purpose="session",
            )
        )
        redacted = [
            b for b in response.raw_content if b.get("type") == "redacted_thinking"
        ]
        self.assertEqual(len(redacted), 1)
        self.assertEqual(redacted[0]["data"], REDACTED_PAYLOAD)
        # The readable projection must NOT absorb the redacted blob: a
        # redacted block has no readable text, and inventing one would be a
        # claim about content the provider deliberately withheld.
        self.assertNotIn(REDACTED_PAYLOAD, response.reasoning)
        self.assertNotIn(REDACTED_PAYLOAD, response.text)

    def test_normalized_projections_still_populated(self) -> None:
        """raw_content is ADDITIVE: text/reasoning/tool_calls are unchanged."""

        _StubHandler.script = [_thinking_tool_payload()]
        response = self._client().complete(
            ModelRequest(
                messages=({"role": "user", "content": "go"},),
                max_tokens=64,
                purpose="session",
            )
        )
        self.assertEqual(response.text, "Calling the probe.")
        self.assertIn("axis directions", response.reasoning)
        self.assertEqual(len(response.tool_calls), 1)
        self.assertEqual(response.tool_calls[0].name, "dummy_probe")
        self.assertEqual(response.usage.thinking, 4)

    def test_mutating_the_handed_blocks_cannot_corrupt_the_response(self) -> None:
        """The replay buffer is not aliased to caller-visible scratch."""

        _StubHandler.script = [_thinking_tool_payload()]
        response = self._client().complete(
            ModelRequest(
                messages=({"role": "user", "content": "go"},),
                max_tokens=64,
                purpose="session",
            )
        )
        copied = [dict(block) for block in response.raw_content]
        copied[0]["signature"] = "tampered"
        self.assertEqual(response.raw_content[0]["signature"], SIGNATURE)


class VerbatimReplayTests(_StubServerCase):
    def test_two_call_dummy_tool_round_trip(self) -> None:
        """THE test: an assistant turn with thinking blocks is replayed intact.

        Call 1 returns thinking + redacted_thinking + text + tool_use.
        We return a tool_result. Call 2's body must carry call 1's blocks
        byte-identical, in the original order, as the assistant content.
        """

        _StubHandler.script = [_thinking_tool_payload(), _plain_text_payload()]
        client = self._client()
        tools = (self._tool(),)

        first = client.complete(
            ModelRequest(
                messages=({"role": "user", "content": "start"},),
                max_tokens=64,
                purpose="session",
                tools=tools,
            )
        )
        self.assertTrue(first.raw_content, "call 1 returned no raw content")

        # Exactly what NativeToolRunner assembles for the next turn.
        assistant = {
            "role": "assistant",
            "content": first.text,
            "tool_calls": [c.to_dict() for c in first.tool_calls],
            "raw_content": first.raw_content,
        }
        client.complete(
            ModelRequest(
                messages=(
                    {"role": "user", "content": "start"},
                    assistant,
                    {
                        "role": "tool",
                        "tool_call_id": first.tool_calls[0].id,
                        "content": "probe ok",
                    },
                ),
                max_tokens=64,
                purpose="session",
                tools=tools,
            )
        )

        self.assertEqual(len(_StubHandler.requests), 2)
        sent = _StubHandler.requests[1]["body"]["messages"]
        assistant_turns = [m for m in sent if m["role"] == "assistant"]
        self.assertEqual(len(assistant_turns), 1)
        self.assertEqual(
            assistant_turns[0]["content"], _thinking_tool_payload()["content"]
        )

    def test_replayed_blocks_keep_order_with_thinking_first(self) -> None:
        """Thinking must precede tool_use; order is the provider's, not ours."""

        _StubHandler.script = [_thinking_tool_payload(), _plain_text_payload()]
        client = self._client()
        first = client.complete(
            ModelRequest(
                messages=({"role": "user", "content": "start"},),
                max_tokens=64,
                purpose="session",
                tools=(self._tool(),),
            )
        )
        client.complete(
            ModelRequest(
                messages=(
                    {"role": "user", "content": "start"},
                    {
                        "role": "assistant",
                        "content": first.text,
                        "tool_calls": [c.to_dict() for c in first.tool_calls],
                        "raw_content": first.raw_content,
                    },
                ),
                max_tokens=64,
                purpose="session",
            )
        )
        blocks = _StubHandler.requests[1]["body"]["messages"][-1]["content"]
        kinds = [b["type"] for b in blocks]
        self.assertEqual(
            kinds, ["thinking", "redacted_thinking", "text", "tool_use"]
        )
        self.assertLess(kinds.index("thinking"), kinds.index("tool_use"))

    def test_signature_reaches_the_wire_unmodified(self) -> None:
        _StubHandler.script = [_thinking_tool_payload(), _plain_text_payload()]
        client = self._client()
        first = client.complete(
            ModelRequest(
                messages=({"role": "user", "content": "start"},),
                max_tokens=64,
                purpose="session",
            )
        )
        client.complete(
            ModelRequest(
                messages=(
                    {"role": "user", "content": "start"},
                    {
                        "role": "assistant",
                        "content": first.text,
                        "raw_content": first.raw_content,
                    },
                ),
                max_tokens=64,
                purpose="session",
            )
        )
        self.assertIn(SIGNATURE, _StubHandler.requests[1]["raw"].decode("utf-8"))


class NonReplayRegressionTests(_StubServerCase):
    """Every path that carries no raw content must be byte-identical."""

    def _body_for(self, messages, **kwargs) -> dict:
        _StubHandler.requests = []
        _StubHandler.script = [_plain_text_payload()]
        self._client().complete(
            ModelRequest(messages=messages, max_tokens=64, purpose="session", **kwargs)
        )
        return _StubHandler.requests[0]["body"]

    def test_assistant_with_tool_calls_only_is_reconstructed_as_before(self) -> None:
        messages = (
            {"role": "user", "content": "start"},
            {
                "role": "assistant",
                "content": "calling",
                "tool_calls": [
                    {"id": "toolu_9", "name": "dummy_probe", "arguments": {"k": 1}}
                ],
            },
            {"role": "tool", "tool_call_id": "toolu_9", "content": "ok"},
        )
        body = self._body_for(messages)
        assistant = [m for m in body["messages"] if m["role"] == "assistant"][0]
        self.assertEqual(
            assistant["content"],
            [
                {"type": "text", "text": "calling"},
                {
                    "type": "tool_use",
                    "id": "toolu_9",
                    "name": "dummy_probe",
                    "input": {"k": 1},
                },
            ],
        )

    def test_empty_raw_content_falls_back_to_reconstruction(self) -> None:
        """An empty tuple must not select the replay branch."""

        with_empty = self._body_for(
            (
                {"role": "user", "content": "start"},
                {
                    "role": "assistant",
                    "content": "calling",
                    "tool_calls": [
                        {"id": "toolu_9", "name": "dummy_probe", "arguments": {}}
                    ],
                    "raw_content": (),
                },
            )
        )
        without = self._body_for(
            (
                {"role": "user", "content": "start"},
                {
                    "role": "assistant",
                    "content": "calling",
                    "tool_calls": [
                        {"id": "toolu_9", "name": "dummy_probe", "arguments": {}}
                    ],
                },
            )
        )
        self.assertEqual(with_empty, without)

    def test_text_only_conversation_body_unchanged(self) -> None:
        body = self._body_for(
            (
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hi"},
                {"role": "user", "content": "again"},
            )
        )
        self.assertEqual(
            body["messages"],
            [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hi"},
                {"role": "user", "content": "again"},
            ],
        )
        self.assertEqual(body["system"], "sys")

    def test_response_without_thinking_has_empty_raw_content_for_replay(self) -> None:
        """A plain reply still captures blocks, but replay stays a no-op path.

        raw_content is populated for any reply (it is just "what the provider
        sent"), so the guarantee that matters is the one above: replaying a
        reconstructed turn and a raw turn must agree when there is nothing
        signed to preserve.
        """

        _StubHandler.script = [_plain_text_payload("plain")]
        response = self._client().complete(
            ModelRequest(
                messages=({"role": "user", "content": "go"},),
                max_tokens=64,
                purpose="session",
            )
        )
        self.assertEqual(
            list(response.raw_content), [{"type": "text", "text": "plain"}]
        )
        self.assertEqual(response.reasoning, "")


class OpacityTests(unittest.TestCase):
    """raw_content is carried, never interpreted, outside the adapter."""

    SRC = pathlib.Path(__file__).resolve().parents[1] / "src" / "nexteval"

    def test_runner_only_forwards_raw_content(self) -> None:
        path = self.SRC / "agent" / "task_runner.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        reads = []
        for node in ast.walk(tree):
            # Any attribute/subscript READ of raw_content other than the
            # single assignment that forwards it is an inspection.
            if isinstance(node, ast.Attribute) and node.attr == "raw_content":
                if not isinstance(node.ctx, ast.Load):
                    continue
                reads.append(node.lineno)
        # Exactly two loads: the `if response.raw_content:` guard and the
        # forwarding assignment. Nothing indexes, iterates or branches on
        # block contents.
        self.assertEqual(len(reads), 2, f"unexpected raw_content reads at {reads}")
        source = path.read_text(encoding="utf-8")
        for forbidden in ("signature", "redacted_thinking", '"thinking"'):
            self.assertNotIn(forbidden, source)

    def test_no_module_branches_on_signature_contents(self) -> None:
        for path in self.SRC.rglob("*.py"):
            source = path.read_text(encoding="utf-8")
            self.assertNotIn(
                "signature ==", source, f"{path} compares a signature value"
            )
            self.assertNotIn(
                "verify_signature", source, f"{path} claims to verify a signature"
            )

    def test_no_hidden_cot_vocabulary(self) -> None:
        for path in self.SRC.rglob("*.py"):
            source = path.read_text(encoding="utf-8").lower()
            for forbidden in ("chain_of_thought", "hidden_reasoning"):
                self.assertNotIn(forbidden, source, f"{path} uses {forbidden!r}")

    def test_contract_field_is_optional_and_last(self) -> None:
        """Third-party TextModels that predate the field keep working."""

        from nexteval.agent.contracts import ModelResponse

        response = ModelResponse(text="ok")
        self.assertEqual(response.raw_content, ())
        fields = [f.name for f in ModelResponse.__dataclass_fields__.values()]
        self.assertEqual(fields[-1], "raw_content")


if __name__ == "__main__":
    unittest.main()
