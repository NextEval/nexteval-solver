"""Same-config task inputs are identical before vendor-specific transport."""
import json
import unittest
from unittest.mock import patch

from nexteval import (
    ClaudeCodeTaskRunner,
    CodexTaskRunner,
    ModelToolCall,
    ToolCallingTaskRunner,
    minimize,
)
from nexteval.models.fake import FakeTextModel, tool_call_reply
from tests.test_claude_task_runner import fake_runtime, fake_sdk
from tests.test_codex_task_runner import fake_connection, response


class ThreeRunnerInputTests(unittest.TestCase):
    def test_prompt_catalog_and_task_are_identical(self):
        action = ("run_line_search", {"direction": "coordinate", "max_evaluations": 2})
        finish = ("finalize", {"reason": "done"})
        options = {"maxfev": 10, "seed": 17, "user_instructions": "Prefer continued campaigns."}

        def objective(x):
            return float(x @ x)

        model = FakeTextModel([
            tool_call_reply(ModelToolCall(id=str(i), name=name, arguments=args))
            for i, (name, args) in enumerate((action, finish))])
        builtin = minimize(objective, [1., 2.], runner=ToolCallingTaskRunner(),
                           model=model, options=options)
        sdk, claude_state = fake_sdk(script=[[[action], [finish]]])
        with patch.dict("sys.modules", {"claude_agent_sdk": sdk}), fake_runtime():
            claude = minimize(objective, [1., 2.], runner=ClaudeCodeTaskRunner(), options=options)
        connection, codex_state = fake_connection([
            response("r1", [action]) + response("r2", [finish])])
        runner = CodexTaskRunner(model="test-model", effort="medium")
        with patch("nexteval.interop.codex_task._Connection", connection), \
                patch.object(runner, "preflight"), patch.object(runner, "_binary", return_value="codex"), \
                patch.object(runner, "_configuration", return_value={}):
            codex = minimize(objective, [1., 2.], runner=runner, options=options)

        start = next(p for m, p in codex_state.requests if m == "thread/start")
        turn = next(p for m, p in codex_state.requests if m == "turn/start")
        self.assertEqual(model.requests[0].messages[0]["content"], claude_state.options.system_prompt)
        self.assertEqual(claude_state.options.system_prompt, start["baseInstructions"])
        self.assertEqual(model.requests[0].messages[1]["content"], claude_state.prompts[0])
        self.assertEqual(claude_state.prompts[0], turn["input"][0]["text"])

        def key(name, description, schema):
            return json.dumps([name, description, schema], sort_keys=True)

        expected = [key(t.name, t.description, dict(t.input_schema)) for t in model.requests[0].tools]
        self.assertEqual(expected, [key(t.name, t.description, t.input_schema)
                                    for t in claude_state.options.mcp_servers["nexteval"]["tools"]])
        self.assertEqual(expected, [key(t["name"], t["description"], t["inputSchema"])
                                    for t in start["dynamicTools"]])
        for result in (builtin, claude, codex):
            self.assertIsNone(result.runner_error, result)
            self.assertEqual((result.nfev, result.status), (3, 7))
            self.assertEqual(result.runner_report["tool_schema_sha256"],
                             builtin.runner_report["tool_schema_sha256"])
