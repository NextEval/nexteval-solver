"""Real Codex CLI against a loopback fake Responses API; no paid requests.

RUN_CODEX_WIRE_TESTS=1 python -m unittest discover -s tests -p test_codex_wire.py -v
"""
import http.server
import json
import os
import re
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch

from nexteval import CodexTaskRunner, minimize


class API(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, script):
        super().__init__(("127.0.0.1", 0), Handler)
        self.requests = []
        self.script = script


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        self.send_error(404)

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["content-length"])))
        if not self.path.rstrip("/").endswith("/responses"):
            self.send_error(404)
            return
        self.server.requests.append(payload)
        index = len(self.server.requests)
        calls = (self.server.script(payload, index) if callable(self.server.script) else
                 self.server.script[min(index - 1, len(self.server.script) - 1)])
        output = []
        response = {"id": f"resp_{index}", "object": "response", "created_at": 1,
                    "model": payload["model"], "status": "in_progress", "output": []}
        frames = [{"type": "response.created", "response": response}]
        if calls:
            for block, (name, arguments) in enumerate(calls):
                item = {"type": "function_call", "id": f"fc_{index}_{block}",
                        "call_id": f"call_{index}_{block}", "name": name,
                        "arguments": json.dumps(arguments), "status": "completed"}
                if isinstance(arguments, str):
                    item = {"type": "custom_tool_call", "id": f"ct_{index}_{block}",
                            "call_id": f"call_{index}_{block}", "name": name,
                            "input": arguments, "status": "completed"}
                    frames.extend([
                        {"type": "response.output_item.added", "output_index": block,
                         "item": {**item, "status": "in_progress", "input": ""}},
                        {"type": "response.custom_tool_call_input.delta", "output_index": block,
                         "item_id": item["id"], "delta": arguments},
                        {"type": "response.output_item.done", "output_index": block, "item": item},
                    ])
                    output.append(item)
                    continue
                frames.extend([
                    {"type": "response.output_item.added", "output_index": block,
                     "item": {**item, "status": "in_progress", "arguments": ""}},
                    {"type": "response.function_call_arguments.delta", "output_index": block,
                     "item_id": item["id"], "delta": item["arguments"]},
                    {"type": "response.function_call_arguments.done", "output_index": block,
                     "item_id": item["id"], "arguments": item["arguments"]},
                    {"type": "response.output_item.done", "output_index": block, "item": item},
                ])
                output.append(item)
        else:
            item = {"type": "message", "id": f"msg_{index}", "role": "assistant",
                    "status": "completed", "content": [{"type": "output_text",
                    "text": "I will continue.", "annotations": []}]}
            frames.extend([
                {"type": "response.output_item.added", "output_index": 0,
                 "item": {**item, "status": "in_progress", "content": []}},
                {"type": "response.output_text.delta", "item_id": item["id"],
                 "output_index": 0, "content_index": 0, "delta": "I will continue."},
                {"type": "response.output_item.done", "output_index": 0, "item": item},
            ])
            output.append(item)
        frames.append({"type": "response.completed", "response": {
            **response, "status": "completed", "output": output,
            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15,
                      "input_tokens_details": {"cached_tokens": 0},
                      "output_tokens_details": {"reasoning_tokens": 0}},
        }})
        body = "".join(f"event: {frame['type']}\ndata: {json.dumps(frame)}\n\n"
                       for frame in frames).encode()
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@unittest.skipUnless(os.environ.get("RUN_CODEX_WIRE_TESTS") == "1", "opt-in CLI test")
class CodexWireTests(unittest.TestCase):
    def run_wire(self, script, *, model="gpt-5.5", **options):
        api = API(script)
        thread = threading.Thread(target=api.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
                "NX_TEST_HOME": directory, "NX_TEST_KEY": "local-fake-not-a-real-key",
                "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost",
            }):
                runner = CodexTaskRunner(
                    model=model, effort="medium",
                    cli_path=os.environ.get("NEXTEVAL_TEST_CODEX_CLI", "codex"),
                    base_url=f"http://127.0.0.1:{api.server_port}/v1",
                    env_from={"OPENAI_API_KEY": "NX_TEST_KEY", "HOME": "NX_TEST_HOME",
                              "CODEX_HOME": "NX_TEST_HOME"},
                    max_turns=5, timeout_s=25,
                )
                runner.preflight()
                result = minimize(lambda x: float(x @ x), [1., 2.], runner=runner,
                                  options={"maxfev": 10,
                                           "user_instructions": "Wire test guidance.", **options})
            return result, api.requests
        finally:
            api.shutdown()
            api.server_close()
            thread.join(timeout=2)

    def test_code_mode_nested_action_and_finalize(self):
        result, requests = self.run_wire([
            [("exec", 'text(await tools.run_line_search({direction:"coordinate",'
                       'max_evaluations:2}));')],
            [("exec", 'text(await tools.finalize({reason:"wire test finished"}));')],
        ], model="gpt-5.6-sol")
        self.assertIsNone(result.runner_error, result)
        self.assertEqual(result.nfev, 3, result)
        self.assertEqual(result.runner_report["gateway_calls"], 2)
        self.assertEqual(result.runner_report["stop"], "completed")
        self.assertEqual(len(requests), 2)
        self.assertEqual(result.runner_report["tool_protocol"]["observed_tool_mode"], "code_mode")
        self.assertEqual(result.runner_report["tool_protocol"]["nested_calls"], 2)
        wire = json.dumps(requests[0])
        for name in result.runner_report["tool_registration"]["expected"]:
            self.assertIn(name, wire)
        self.assertIn("Wire test guidance.", wire)

    def test_code_mode_batch_cannot_bypass_one_action_allowance(self):
        action = 'text(await tools.run_line_search({direction:"coordinate",max_evaluations:2}));'
        result, requests = self.run_wire([
            [("exec", 'text(await tools.get_state({}));' + action + action)],
            [("exec", action)],
            [("exec", 'text(await tools.finalize({reason:"finished"}));')],
        ], model="gpt-5.6-sol")
        self.assertIsNone(result.runner_error, result)
        self.assertEqual(result.nfev, 5)
        self.assertEqual(result.deferred_action_count, 1)
        self.assertEqual(result.runner_report["turns_declared"], 3)
        self.assertEqual(len(requests), 3)

    def test_code_mode_idle_correction_keeps_session(self):
        result, requests = self.run_wire([
            [], [("exec", 'text(await tools.finalize({reason:"finished"}));')],
        ], model="gpt-5.6-sol")
        self.assertIsNone(result.runner_error, result)
        self.assertEqual(result.runner_report["queries"], 2)
        self.assertEqual(result.runner_report["corrections_sent"], 1)
        self.assertIn("Continue by calling a tool", json.dumps(requests[-1]))

    def test_code_mode_concurrent_actions_share_one_allowance(self):
        result, _ = self.run_wire([
            [("exec", 'text(await Promise.all([tools.run_line_search({direction:"coordinate",'
                       'max_evaluations:2}), tools.run_line_search({direction:"coordinate",'
                       'max_evaluations:2})]));')],
            [("exec", 'text(await tools.finalize({reason:"finished"}));')],
        ], model="gpt-5.6-sol")
        self.assertIsNone(result.runner_error, result)
        self.assertEqual(result.nfev, 3)
        self.assertEqual(result.deferred_action_count, 1)

    def test_code_mode_yield_and_wait_accepts_nested_callback(self):
        cells = []

        def script(payload, index):
            if index == 1:
                return [("exec", '// @exec: {"yield_time_ms": 1}\n'
                         'await new Promise(resolve => setTimeout(resolve, 500));'
                         'text(await tools.run_line_search({direction:"coordinate",'
                         'max_evaluations:2}));')]
            if index == 2:
                match = re.search(r"Script running with cell ID ([\w-]+)", json.dumps(payload))
                if match:
                    cells.append(match[1])
                    return [("wait", {"cell_id": match[1], "yield_time_ms": 1000})]
            return [("exec", 'text(await tools.finalize({reason:"finished"}));')]

        result, requests = self.run_wire(script, model="gpt-5.6-sol")
        self.assertTrue(cells, "CLI did not produce the expected yield receipt")
        self.assertIsNone(result.runner_error, result)
        self.assertEqual(result.nfev, 3)
        self.assertEqual(result.runner_report["gateway_calls"], 2)
        self.assertEqual(len(requests), 3)

    def test_catalog_code_mode_model_families(self):
        cli = os.environ.get("NEXTEVAL_TEST_CODEX_CLI", "codex")
        version = subprocess.run([cli, "--version"], text=True, capture_output=True,
                                 timeout=10, check=True).stdout.strip()
        models = ["gpt-5.6-terra", "gpt-5.6-luna"]
        if version == "codex-cli 0.156.1":
            models.extend(["gpt-6-sol", "gpt-6-luna", "gpt-6-astra"])
        for model in models:
            with self.subTest(model=model):
                result, requests = self.run_wire([
                    [("exec", 'text(await tools.run_line_search({direction:"coordinate",'
                               'max_evaluations:2}));')],
                    [("exec", 'text(await tools.finalize({reason:"finished"}));')],
                ], model=model)
                self.assertIsNone(result.runner_error, result)
                self.assertEqual(result.nfev, 3)
                self.assertEqual(result.runner_report["actual_models"], [model])
                self.assertEqual(len(requests), 2)

    def test_all_tools_line_search_and_finalize(self):
        result, requests = self.run_wire([
            [("run_line_search", {"direction": "coordinate", "max_evaluations": 2})],
            [("finalize", {"reason": "wire test finished"})],
        ])
        self.assertIsNone(result.runner_error, result)
        self.assertEqual(result.nfev, 3, result)
        self.assertEqual(result.runner_report["stop"], "completed", result)
        self.assertEqual(result.runner_report["queries"], 1)
        receipt = result.runner_report["tool_registration"]
        self.assertIsNone(receipt["matched"])
        self.assertEqual(len(requests), 2, "Unexpected model request after finalization")
        for request in requests:
            self.assertEqual(sorted(t["name"] for t in request["tools"]),
                             sorted(receipt["expected"]))
            line = next(t for t in request["tools"] if t["name"] == "run_line_search")
            self.assertNotIn("allOf", line["parameters"])
            self.assertIn("direction_vector", line["description"])
            self.assertIn("Wire test guidance.", json.dumps(request["input"]))

    def test_wire_tool_schemas_keep_the_portable_projection(self):
        from nexteval.agent.tool_export import portable_tool_specs

        captured = {}
        original = CodexTaskRunner.run

        def run(runner, task, gateway):
            captured["task"] = task
            return original(runner, task, gateway)

        with patch.object(CodexTaskRunner, "run", run):
            result, requests = self.run_wire([
                [("run_line_search", {"direction": "coordinate", "max_evaluations": 2})],
                [("finalize", {"reason": "wire test finished"})],
            ])
        self.assertIsNone(result.runner_error, result)
        expected = {spec.name: spec for spec in portable_tool_specs(captured["task"]["tools"])}
        self.assertEqual(result.runner_report["tool_projection"]["canonical_sha256"],
                         result.runner_report["tool_schema_sha256"])
        dropped = set()
        for request in requests:
            wire = {tool["name"]: tool for tool in request["tools"]}
            self.assertEqual(set(wire), set(expected))
            for name, spec in expected.items():
                with self.subTest(tool=name):
                    self.assertEqual(wire[name]["description"], spec.description)
                    schema, canonical = wire[name]["parameters"], dict(spec.input_schema)
                    self.assertEqual(sorted(schema.get("required", [])),
                                     sorted(canonical.get("required", [])))
                    sent = schema.get("properties", {})
                    self.assertEqual(set(sent), set(canonical.get("properties", {})))
                    for key, prop in canonical.get("properties", {}).items():
                        got = sent[key]
                        self.assertEqual(got.get("type"), prop.get("type"), key)
                        self.assertEqual(got.get("enum"), prop.get("enum"), key)
                        # Codex may strip numerical metadata from the schema it
                        # sends; the portable description text must then carry
                        # every such constraint, value for value.
                        for word in ("minimum", "maximum", "exclusiveMinimum",
                                     "exclusiveMaximum", "multipleOf", "default"):
                            if word not in prop:
                                continue
                            if got.get(word) == prop[word]:
                                continue
                            dropped.add(word)
                            self.assertIn("Gateway-validated parameter metadata",
                                          got.get("description", ""), key)
                            self.assertIn(f'"{word}": {json.dumps(prop[word])}',
                                          got.get("description", ""), key)
        line = next(t for t in requests[0]["tools"] if t["name"] == "run_line_search")
        text = line["parameters"]["properties"]["max_evaluations"]["description"]
        self.assertIn('"maximum": 50', text)
        self.assertIn('"minimum": 1', text)
        # Recorded, not assumed: which keywords this CLI removed from the wire.
        print(f"\ncodex {result.runner_report.get('cli_version')}: wire schemas dropped "
              f"{sorted(dropped)}; the constraints travelled in descriptions")

    def test_batched_actions_and_next_response_boundary(self):
        action = ("run_line_search", {"direction": "coordinate", "max_evaluations": 2})
        result, requests = self.run_wire([
            [action, action], [action], [("finalize", {"reason": "finished"})],
        ])
        self.assertIsNone(result.runner_error, result)
        self.assertEqual(result.nfev, 5)
        self.assertEqual(result.deferred_action_count, 1)
        self.assertEqual(result.runner_report["turns_declared"], 3)
        self.assertEqual(len(requests), 3)

    def test_idle_correction_preserves_thread(self):
        result, requests = self.run_wire([[], [("finalize", {"reason": "finished"})]])
        self.assertIsNone(result.runner_error, result)
        self.assertEqual(result.runner_report["queries"], 2)
        self.assertEqual(result.runner_report["corrections_sent"], 1)
        self.assertEqual(len(requests), 2)
        history = json.dumps(requests[-1]["input"])
        self.assertIn("I will continue.", history)
        self.assertIn("Continue by calling a tool", history)


if __name__ == "__main__":
    unittest.main()
