"""Opt-in real SDK/CLI test against a loopback fake API; no paid model.

RUN_CLAUDE_WIRE_TESTS=1 python -m unittest discover -s tests -p test_claude_wire.py -v
Install the claude-code extra first. The ordinary offline suite skips this.

The fake Messages API scripts one reply per request: a list of tool calls
(``stop_reason: tool_use``) or an empty list for a text-only reply
(``stop_reason: end_turn``). The last entry repeats once the script is used up.
"""
import http.server
import json
import os
import tempfile
import threading
import unittest
from unittest.mock import patch

from nexteval import ClaudeCodeTaskRunner, minimize
from nexteval.interop import claude_task

LINE = ("run_line_search", {"direction": "coordinate", "max_evaluations": 2})
FINALIZE = ("finalize", {"reason": "wire test finished"})
IDLE_TEXT = "Working on it; no tool call in this reply."


class API(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, script=None):
        super().__init__(("127.0.0.1", 0), Handler)
        self.requests = []
        self.script = script or [[LINE], [FINALIZE]]


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["content-length"])))
        path = self.path.split("?", 1)[0]
        if path.endswith("count_tokens"):
            body = b'{"input_tokens":10}'
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if not path.endswith("messages"):
            self.send_error(404)
            return
        self.server.requests.append(payload)
        index = len(self.server.requests)
        calls = self.server.script[min(index - 1, len(self.server.script) - 1)]
        frames = [
            ("message_start", {"type": "message_start", "message": {
                "id": f"msg_{index}", "type": "message", "role": "assistant",
                "model": payload["model"], "content": [], "stop_reason": None,
                "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 0}}}),
        ]
        if not calls:
            frames.extend([
                ("content_block_start", {"type": "content_block_start", "index": 0,
                    "content_block": {"type": "text", "text": ""}}),
                ("content_block_delta", {"type": "content_block_delta", "index": 0,
                    "delta": {"type": "text_delta", "text": IDLE_TEXT}}),
                ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            ])
        for block, (name, arguments) in enumerate(calls):
            frames.extend([
                ("content_block_start", {"type": "content_block_start", "index": block,
                    "content_block": {"type": "tool_use", "id": f"tool_{index}_{block}",
                                      "name": "mcp__nexteval__" + name, "input": {}}}),
                ("content_block_delta", {"type": "content_block_delta", "index": block,
                    "delta": {"type": "input_json_delta", "partial_json": json.dumps(arguments)}}),
                ("content_block_stop", {"type": "content_block_stop", "index": block}),
            ])
        stop_reason = "tool_use" if calls else "end_turn"
        frames.extend([
            ("message_delta", {"type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                "usage": {"output_tokens": 10}}),
            ("message_stop", {"type": "message_stop"}),
        ])
        body = "".join(f"event: {kind}\ndata: {json.dumps(data)}\n\n"
                       for kind, data in frames).encode()
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@unittest.skipUnless(os.environ.get("RUN_CLAUDE_WIRE_TESTS") == "1", "opt-in SDK/CLI test")
class ClaudeWireTests(unittest.TestCase):
    def run_wire(self, script=None, *, maxfev=10, max_turns=3, **runner_kwargs):
        api = API(script)
        thread = threading.Thread(target=api.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
                "NX_TEST_HOME": directory, "NX_TEST_KEY": "local-fake-not-a-real-key",
                "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost",
            }):
                runner = ClaudeCodeTaskRunner(
                    model="claude-sonnet-4-5", base_url=f"http://127.0.0.1:{api.server_port}",
                    env_from={"ANTHROPIC_API_KEY": "NX_TEST_KEY",
                              "ANTHROPIC_AUTH_TOKEN": "NX_TEST_KEY",
                              "HOME": "NX_TEST_HOME", "CLAUDE_CONFIG_DIR": "NX_TEST_HOME"},
                    thinking={"type": "disabled"}, max_turns=max_turns, timeout_s=60,
                    **runner_kwargs,
                )
                options = {"maxfev": maxfev, "user_instructions": "Wire test guidance."}
                result = minimize(lambda x: float(x @ x), [1., 2.], runner=runner,
                                  options=options)
            return result, api.requests
        finally:
            api.shutdown()
            api.server_close()
            thread.join(timeout=2)

    def test_tool_delivery_line_search_and_finalize(self):
        result, requests = self.run_wire()
        self.assertIsNone(result.runner_error, result)
        self.assertEqual(result.nfev, 3, result)
        report = result.runner_report
        self.assertEqual(report["stop"], "completed", result)
        receipt = report["tool_registration"]
        self.assertTrue(receipt["matched"])
        self.assertEqual(receipt["runtime"]["cli_version"], report["cli_version"])
        self.assertTrue(report["cli_version"])
        self.assertEqual(len(requests), 2, "A model call followed terminal finalize")
        # The real CLI runs the PreToolUse gate for MCP tools: one declared
        # turn per assistant message with tools, no gate errors.
        self.assertEqual((report["turns_declared"], report["gate_errors"]), (2, 0))
        self.assertEqual((report["queries"], report["corrections_sent"]), (1, 0))
        for request in requests:
            self.assertEqual(sorted(t["name"] for t in request["tools"]), receipt["expected"])
            line = next(t for t in request["tools"] if t["name"].endswith("__run_line_search"))
            self.assertNotIn("allOf", line["input_schema"])
            self.assertIn("direction_vector", line["description"])
            self.assertIn("Wire test guidance.", json.dumps(request["messages"]))

    def test_batched_actions_share_one_turn_and_next_turn_resets(self):
        result, requests = self.run_wire([[LINE, LINE], [LINE], [FINALIZE]])
        self.assertIsNone(result.runner_error, result)
        self.assertEqual(result.nfev, 5)
        self.assertEqual(result.deferred_action_count, 1)
        self.assertEqual(result.runner_report["gateway_calls"], 4)
        self.assertEqual(result.runner_report["turns_declared"], 3)
        self.assertEqual(len(requests), 3)

    def test_convertible_number_uses_the_shared_gateway_validation(self):
        result, requests = self.run_wire([
            [("run_line_search", {"direction": "coordinate", "max_evaluations": "2"})],
            [FINALIZE],
        ])
        self.assertIsNone(result.runner_error, result)
        self.assertEqual(result.nfev, 3, result)
        self.assertEqual(result.runner_report["gateway_calls"], 2)
        self.assertEqual(len(requests), 2)

    def test_idle_reply_is_corrected_in_the_same_session(self):
        result, requests = self.run_wire([[], [LINE], [FINALIZE]])
        self.assertIsNone(result.runner_error, result)
        report = result.runner_report
        self.assertEqual(report["stop"], "completed", result)
        self.assertEqual((report["queries"], report["idle_replies"], report["corrections_sent"]),
                         (2, 1, 1))
        self.assertEqual(result.nfev, 3)
        self.assertEqual(len(requests), 3)
        # The correction continued the SAME conversation: the second request
        # carries the earlier text-only assistant reply and the correction.
        second = json.dumps(requests[1]["messages"])
        self.assertIn(IDLE_TEXT, second)
        self.assertIn(claude_task.IDLE_CORRECTION_TEXT, second)
        self.assertEqual(second.count("Wire test guidance."), 1)

    def test_repeated_idle_replies_stop_without_finalize(self):
        result, requests = self.run_wire([[], []])
        self.assertEqual(result.status, 9)
        self.assertEqual(result.runner_report["stop"], "model-no-tool-progress")
        self.assertEqual(len(requests), 2)
        self.assertEqual(result.nfev, 1)

    def test_total_turn_limit_stops_without_a_finalize(self):
        result, requests = self.run_wire([[LINE]], maxfev=50, max_turns=2)
        self.assertEqual(result.status, 9)
        report = result.runner_report
        self.assertEqual(report["stop"], "turn-limit")
        self.assertEqual(report["assistant_messages"], 2)
        self.assertEqual(report["corrections_sent"], 0)
        self.assertEqual(len(requests), 2)

    def test_turn_limit_counts_across_a_correction(self):
        # The CLI resets its own counter per query. The runner's post-tool
        # gate now stops at the total bound across the SAME SDK session.
        result, requests = self.run_wire([[], [LINE], [LINE], [LINE]], maxfev=50, max_turns=2)
        report = result.runner_report
        self.assertEqual((report["queries"], report["corrections_sent"]), (2, 1))
        self.assertEqual(report["stop"], "turn-limit")
        self.assertEqual(len(requests), 2)
        self.assertEqual(result.nfev, 3)
        self.assertEqual(result.status, 9)
