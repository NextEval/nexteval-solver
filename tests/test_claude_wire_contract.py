"""Opt-in real SDK/CLI checks of what Claude Code actually puts on the wire.

RUN_CLAUDE_WIRE_TESTS=1 python -m unittest discover -s tests -p test_claude_wire_contract.py -v

Set NEXTEVAL_TEST_CLAUDE_CLI=/path/to/claude to check a CLI other than the
SDK's bundled one.

A loopback fake Messages API records every request body; the CLI runs with a
fake key, a temporary HOME and a 127.0.0.1 base URL. No provider is contacted
and nothing is paid. Covered: the requested thinking control is transmitted
for Claude and non-Claude model ids (the CLI's own ``--thinking disabled``
sends no field for a model id it does not recognise), returned reasoning under
a disabled request fails closed, and every tool schema on the wire keeps the
portable projection's names, types, enums, numeric bounds and conditional
constraints.
"""
import http.server
import json
import os
import tempfile
import threading
import unittest
from unittest.mock import patch

from nexteval import ClaudeCodeTaskRunner, minimize
from nexteval.agent.tool_export import portable_tool_specs

LINE = ("run_line_search", {"direction": "coordinate", "max_evaluations": 2})
FINALIZE = ("finalize", {"reason": "wire contract finished"})


class API(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, script):
        super().__init__(("127.0.0.1", 0), Handler)
        self.requests = []
        self.script = script


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def _send(self, body, content_type):
        self.send_response(200)
        self.send_header("content-type", content_type)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["content-length"])))
        path = self.path.split("?", 1)[0]
        if path.endswith("count_tokens"):
            self._send(b'{"input_tokens":10}', "application/json")
            return
        self.server.requests.append(payload)
        index = len(self.server.requests)
        turn = self.server.script[min(index - 1, len(self.server.script) - 1)]
        frames = [("message_start", {"type": "message_start", "message": {
            "id": f"msg_{index}", "type": "message", "role": "assistant",
            "model": payload["model"], "content": [], "stop_reason": None,
            "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 0}}})]
        block = 0
        if turn.get("think"):
            frames.extend([
                ("content_block_start", {"type": "content_block_start", "index": block,
                                         "content_block": {"type": "thinking", "thinking": ""}}),
                ("content_block_delta", {"type": "content_block_delta", "index": block,
                                         "delta": {"type": "thinking_delta",
                                                   "thinking": "private reasoning"}}),
                ("content_block_delta", {"type": "content_block_delta", "index": block,
                                         "delta": {"type": "signature_delta",
                                                   "signature": "fake-signature"}}),
                ("content_block_stop", {"type": "content_block_stop", "index": block}),
            ])
            block += 1
        for name, arguments in turn["calls"]:
            frames.extend([
                ("content_block_start", {"type": "content_block_start", "index": block,
                                         "content_block": {"type": "tool_use",
                                                           "id": f"tool_{index}_{block}",
                                                           "name": "mcp__nexteval__" + name,
                                                           "input": {}}}),
                ("content_block_delta", {"type": "content_block_delta", "index": block,
                                         "delta": {"type": "input_json_delta",
                                                   "partial_json": json.dumps(arguments)}}),
                ("content_block_stop", {"type": "content_block_stop", "index": block}),
            ])
            block += 1
        frames.extend([
            ("message_delta", {"type": "message_delta",
                               "delta": {"stop_reason": "tool_use", "stop_sequence": None},
                               "usage": {"output_tokens": 10}}),
            ("message_stop", {"type": "message_stop"}),
        ])
        body = "".join(f"event: {kind}\ndata: {json.dumps(data)}\n\n" for kind, data in frames)
        self._send(body.encode(), "text/event-stream")


class Recording(ClaudeCodeTaskRunner):
    def run(self, task, gateway):
        self.task = task
        return super().run(task, gateway)


@unittest.skipUnless(os.environ.get("RUN_CLAUDE_WIRE_TESTS") == "1", "opt-in SDK/CLI test")
class ClaudeWireContractTests(unittest.TestCase):
    def run_wire(self, script, *, model="deepseek-v4-flash", thinking=None, env=None,
                 env_from=None):
        api = API(script)
        self.last_requests = api.requests
        thread = threading.Thread(target=api.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
                "NX_TEST_HOME": directory, "NX_TEST_KEY": "local-fake-not-a-real-key",
                "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost",
                **(env or {}),
            }):
                runner = Recording(
                    model=model, base_url=f"http://127.0.0.1:{api.server_port}",
                    env_from={"ANTHROPIC_API_KEY": "NX_TEST_KEY",
                              "ANTHROPIC_AUTH_TOKEN": "NX_TEST_KEY",
                              "HOME": "NX_TEST_HOME", "CLAUDE_CONFIG_DIR": "NX_TEST_HOME",
                              **(env_from or {})},
                    thinking=thinking or {"type": "disabled"}, max_turns=4, timeout_s=60,
                    # Another installed CLI may be checked the same way.
                    cli_path=os.environ.get("NEXTEVAL_TEST_CLAUDE_CLI") or None)
                result = minimize(lambda x: float(x @ x), [1., 2.], runner=runner,
                                  options={"maxfev": 10})
            return result, api.requests, runner
        finally:
            api.shutdown()
            api.server_close()
            thread.join(timeout=2)

    def test_disabled_thinking_is_transmitted_for_any_model_id(self):
        for model in ("deepseek-v4-flash", "claude-sonnet-4-5"):
            with self.subTest(model=model):
                result, requests, _ = self.run_wire(
                    [{"calls": [LINE]}, {"calls": [FINALIZE]}], model=model)
                self.assertIsNone(result.runner_error, result)
                self.assertEqual(len(requests), 2)
                self.assertEqual([r.get("thinking") for r in requests],
                                 [{"type": "disabled"}] * 2)
                report = result.runner_report
                self.assertEqual(report["thinking_wire_control"], {"type": "disabled"})
                self.assertEqual(report["thinking_blocks_observed"], 0)
                self.assertTrue(report["cli_version"])

    def test_an_enabled_budget_is_transmitted_exactly(self):
        result, requests, _ = self.run_wire(
            [{"calls": [LINE]}, {"calls": [FINALIZE]}],
            thinking={"type": "enabled", "budget_tokens": 2048})
        self.assertIsNone(result.runner_error, result)
        self.assertEqual([r.get("thinking") for r in requests],
                         [{"type": "enabled", "budget_tokens": 2048}] * 2)

    def test_other_extra_body_fields_are_kept(self):
        result, requests, _ = self.run_wire(
            [{"calls": [LINE]}, {"calls": [FINALIZE]}],
            env={"CLAUDE_CODE_EXTRA_BODY": json.dumps({"metadata": {"user_id": "wire-test"}})})
        self.assertIsNone(result.runner_error, result)
        for request in requests:
            self.assertEqual(request.get("thinking"), {"type": "disabled"})
            self.assertEqual(request.get("metadata", {}).get("user_id"), "wire-test")

    def test_an_explicit_adaptive_request_is_never_sent_as_disabled(self):
        # Regression: an ambient disabled
        # extra body silently replaced an explicit adaptive request on the wire.
        disabled = json.dumps({"thinking": {"type": "disabled"}})
        for label, kwargs in (
            ("inherited", {"env": {"CLAUDE_CODE_EXTRA_BODY": disabled}}),
            ("mapped", {"env": {"NX_BODY": disabled},
                        "env_from": {"CLAUDE_CODE_EXTRA_BODY": "NX_BODY"}}),
        ):
            with self.subTest(source=label):
                with self.assertRaisesRegex(ValueError, "CLAUDE_CODE_EXTRA_BODY"):
                    self.run_wire([{"calls": [LINE]}, {"calls": [FINALIZE]}],
                                  thinking={"type": "adaptive"}, **kwargs)
                self.assertEqual(self.last_requests, [], "nothing reached the wire")

    def test_an_explicit_adaptive_request_reaches_the_wire(self):
        result, requests, _ = self.run_wire([{"calls": [LINE]}, {"calls": [FINALIZE]}],
                                            thinking={"type": "adaptive"})
        self.assertIsNone(result.runner_error, result)
        self.assertEqual([(r.get("thinking") or {}).get("type") for r in requests],
                         ["adaptive"] * 2)

    def test_a_mapped_extra_body_is_merged_with_the_requested_control(self):
        result, requests, _ = self.run_wire(
            [{"calls": [LINE]}, {"calls": [FINALIZE]}],
            env={"NX_BODY": json.dumps({"metadata": {"user_id": "mapped-body"}})},
            env_from={"CLAUDE_CODE_EXTRA_BODY": "NX_BODY"})
        self.assertIsNone(result.runner_error, result)
        for request in requests:
            self.assertEqual(request.get("thinking"), {"type": "disabled"})
            self.assertEqual(request.get("metadata", {}).get("user_id"), "mapped-body")

    def test_returned_reasoning_under_disabled_fails_closed(self):
        result, _, _ = self.run_wire([{"think": True, "calls": [LINE]},
                                             {"calls": [FINALIZE]}])
        self.assertEqual(result.status, 9)
        self.assertIn("harness-error", result.runner_error)
        self.assertEqual(result.runner_report["stop"], "harness-error")
        self.assertIn("requested disabled", result.runner_report["sdk_error"])
        self.assertGreaterEqual(result.runner_report["thinking_blocks_observed"], 1)
        self.assertEqual(result.nfev, 1, "the tool call of the offending reply never ran")
        self.assertNotIn("private reasoning", json.dumps(result.runner_report))

    def test_wire_tool_schemas_keep_the_portable_projection(self):
        result, requests, runner = self.run_wire([{"calls": [LINE]}, {"calls": [FINALIZE]}])
        self.assertIsNone(result.runner_error, result)
        expected = {"mcp__nexteval__" + spec.name: spec
                    for spec in portable_tool_specs(runner.task["tools"])}
        for request in requests:
            wire = {tool["name"]: tool for tool in request["tools"]}
            self.assertEqual(set(wire), set(expected))
            for name, spec in expected.items():
                with self.subTest(tool=name):
                    self.assertEqual(wire[name]["description"], spec.description)
                    schema = wire[name]["input_schema"]
                    canonical = dict(spec.input_schema)
                    self.assertEqual(schema.get("properties"), canonical.get("properties"))
                    self.assertEqual(sorted(schema.get("required", [])),
                                     sorted(canonical.get("required", [])))
                    self.assertEqual(schema.get("additionalProperties"),
                                     canonical.get("additionalProperties"))
        line = next(t for t in requests[0]["tools"] if t["name"].endswith("__run_line_search"))
        bounds = line["input_schema"]["properties"]["max_evaluations"]
        self.assertEqual((bounds["minimum"], bounds["maximum"]), (1, 50))
        self.assertIn("allOf", line["description"])
        self.assertIn("direction_vector", line["description"])


if __name__ == "__main__":
    unittest.main()
