"""Every runtime's tool list is the task's, in meaning and in content hash.

A configured ``tool_schema_sha256`` proves nothing about what a runtime was
handed or sent. Each projection -- the Anthropic and OpenAI request bodies the
built-in adapters actually send, the MCP tools handed to the Claude SDK and the
dynamic tools handed to the Codex app server -- is mapped back to the portable
form and must hash to the task's ``tool_schema_sha256``; numeric bounds, enums
and the conditional constraint of ``run_line_search`` must survive in each.
Offline: scripted HTTP bodies and fake SDK/app-server connections.
"""
from __future__ import annotations

import io
import json
import unittest
from unittest.mock import patch

import numpy as np

from nexteval import (
    AnthropicCompatClient,
    ClaudeCodeTaskRunner,
    CodexTaskRunner,
    ModelToolCall,
    NativeToolRunner,
    ToolCallingTaskRunner,
    minimize,
)
from nexteval.agent.contracts import ModelRequest, ToolSpec
from nexteval.agent.tool_export import (
    canonical_from_projection,
    tool_projection_receipt,
    tool_schema_fingerprint,
)
from nexteval.models.fake import FakeTextModel, tool_call_reply
from nexteval.models.openai_compat import OpenAICompatClient
from tests.test_claude_task_runner import fake_runtime, fake_sdk
from tests.test_codex_task_runner import fake_connection, response

LINE = ("run_line_search", {"direction": "coordinate", "max_evaluations": 2})
FINISH = ("finalize", {"reason": "done"})


class Capture:
    def bind_model(self, model):
        pass

    def describe(self):
        return {"class": "Capture", "harness_id": "test", "contract": "test/1"}

    def run(self, task, gateway):
        self.task = task
        gateway.call("finalize", {})
        return {"scripted": True}


def _task():
    runner = Capture()
    minimize(lambda x: float(x @ x), [1.0, 2.0], runner=runner, toolset="nexteval.toolset/1",
             options={"maxfev": 5, "trace": "off"})
    return runner.task


class ProjectionParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.task = _task()
        cls.canonical_hash = cls.task["tool_schema_sha256"]
        cls.specs = tuple(ToolSpec(name=t["name"], description=t["description"],
                                   input_schema=t["input_schema"]) for t in cls.task["tools"])

    def _assert_semantics(self, canonical):
        line = next(t for t in canonical if t["name"] == "run_line_search")
        bounds = line["input_schema"]["properties"]["max_evaluations"]
        self.assertEqual((bounds["minimum"], bounds["maximum"]), (1, 50))
        self.assertIn("Gateway-validated parameter metadata", bounds["description"])
        self.assertIn("coordinate", line["input_schema"]["properties"]["direction"]["enum"])
        self.assertIn('"required":["direction_vector"]', line["description"])
        self.assertFalse(line["input_schema"]["additionalProperties"])

    def test_the_task_hash_is_the_portable_hash(self):
        self.assertEqual(tool_schema_fingerprint(self.task["tools"]), self.canonical_hash)
        self.assertEqual(len(self.task["tools"]), 20)
        self._assert_semantics(canonical_from_projection("portable", self.task["tools"]))

    def test_the_anthropic_request_body_carries_the_task_tools(self):
        sent = []

        def urlopen(request, **_kwargs):
            sent.append(json.loads(request.data))
            return io.BytesIO(json.dumps({"content": [{"type": "text", "text": "ok"}],
                                          "stop_reason": "end_turn", "model": "m",
                                          "usage": {}}).encode())

        client = AnthropicCompatClient(base_url="https://route.invalid", model="m",
                                       auth_token="OFFLINE_DUMMY_TOKEN")
        with patch("urllib.request.urlopen", side_effect=urlopen):
            meta = client.complete(ModelRequest(messages=({"role": "user", "content": "go"},),
                                                tools=self.specs)).provider_meta
        canonical = canonical_from_projection("anthropic-messages", sent[0]["tools"])
        self.assertEqual(tool_schema_fingerprint(canonical), self.canonical_hash)
        self.assertEqual(meta["tools_sent"]["canonical_sha256"], self.canonical_hash)
        self.assertEqual(meta["tools_sent"]["count"], 20)
        self._assert_semantics(canonical)

    def test_the_openai_request_body_carries_the_task_tools(self):
        sent = []

        def urlopen(request, **_kwargs):
            sent.append(json.loads(request.data))
            return io.BytesIO(json.dumps({"choices": [{"finish_reason": "stop", "message": {
                "role": "assistant", "content": "ok"}}], "model": "m", "usage": {}}).encode())

        client = OpenAICompatClient(base_url="https://route.invalid/v1", model="m",
                                    api_key="OFFLINE_DUMMY_TOKEN")
        with patch("urllib.request.urlopen", side_effect=urlopen):
            meta = client.complete(ModelRequest(messages=({"role": "user", "content": "go"},),
                                                tools=self.specs)).provider_meta
        canonical = canonical_from_projection("openai-functions", sent[0]["tools"])
        self.assertEqual(tool_schema_fingerprint(canonical), self.canonical_hash)
        self.assertEqual(meta["tools_sent"]["canonical_sha256"], self.canonical_hash)
        self.assertNotEqual(meta["tools_sent"]["sha256"], self.canonical_hash,
                            "the projection hash identifies the wire format")
        self._assert_semantics(canonical)

    def test_external_runtimes_are_handed_the_task_tools(self):
        options = {"maxfev": 10, "seed": 3}
        sdk, claude_state = fake_sdk(script=[[[LINE], [FINISH]]])
        with patch.dict("sys.modules", {"claude_agent_sdk": sdk}), fake_runtime():
            claude = minimize(lambda x: float(x @ x), [1., 2.], runner=ClaudeCodeTaskRunner(),
                              options=options)
        connection, codex_state = fake_connection([
            response("r1", [LINE]) + response("r2", [FINISH])])
        runner = CodexTaskRunner(model="test-model", effort="medium")
        with patch("nexteval.interop.codex_task._Connection", connection), \
                patch.object(runner, "preflight"), \
                patch.object(runner, "_binary", return_value="codex"), \
                patch.object(runner, "_configuration", return_value={}):
            codex = minimize(lambda x: float(x @ x), [1., 2.], runner=runner, options=options)
        handed = [{"name": t.name, "description": t.description, "input_schema": t.input_schema}
                  for t in claude_state.options.mcp_servers["nexteval"]["tools"]]
        start = next(p for m, p in codex_state.requests if m == "thread/start")
        for label, result, projection, tools in (
            ("claude", claude, "claude-mcp",
             [{**t, "name": "mcp__nexteval__" + t["name"]} for t in handed]),
            ("codex", codex, "codex-dynamic-tools", start["dynamicTools"]),
        ):
            with self.subTest(runtime=label):
                receipt = result.runner_report["tool_projection"]
                self.assertEqual(receipt, tool_projection_receipt(projection, tools))
                self.assertEqual(receipt["canonical_sha256"],
                                 result.runner_report["tool_schema_sha256"])
                self.assertEqual(receipt["count"], 20)  # nexteval.toolset/1, the default
                self._assert_semantics(canonical_from_projection(projection, tools))

    def test_the_builtin_runner_reports_wire_parity(self):
        bodies = [
            {"content": [{"type": "tool_use", "id": "u1", "name": LINE[0], "input": LINE[1]}],
             "stop_reason": "tool_use", "model": "m", "usage": {}},
            {"content": [{"type": "tool_use", "id": "u2", "name": FINISH[0], "input": FINISH[1]}],
             "stop_reason": "tool_use", "model": "m", "usage": {}},
        ]
        seen = []

        def urlopen(request, **_kwargs):
            seen.append(1)
            return io.BytesIO(json.dumps(bodies[min(len(seen), 2) - 1]).encode())

        client = AnthropicCompatClient(base_url="https://route.invalid", model="m",
                                       auth_token="OFFLINE_DUMMY_TOKEN", thinking="disabled")
        with patch("urllib.request.urlopen", side_effect=urlopen):
            result = minimize(lambda x: float(np.asarray(x) @ np.asarray(x)), [1.0, 2.0],
                              runner=NativeToolRunner(), model=client, toolset="nexteval.toolset/1",
                              options={"maxfev": 10, "trace": "off"})
        wire = result.runner_report["tools_wire"]
        self.assertEqual(wire["canonical_sha256"], [result.runner_report["tool_schema_sha256"]])
        self.assertIs(wire["matches_task"], True)

    def test_a_client_that_does_not_report_leaves_parity_unknown(self):
        model = FakeTextModel([tool_call_reply(ModelToolCall(id="f", name="finalize",
                                                             arguments={}))])
        result = minimize(lambda x: float(x @ x), [1.0, 2.0], runner=ToolCallingTaskRunner(),
                          model=model, options={"maxfev": 5})
        self.assertEqual(result.runner_report["tools_wire"],
                         {"canonical_sha256": [], "matches_task": None})


if __name__ == "__main__":
    unittest.main()
