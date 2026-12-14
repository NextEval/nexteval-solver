"""SDK boundary tests without provider access or an installed CLI.

The fake SDK below reproduces the parts of the Claude Agent SDK contract the
runner relies on: one init receipt per session, assistant messages carrying
tool_use blocks with ids, PreToolUse/PostToolUse hook callbacks that receive
the tool_use_id, in-process MCP tool handlers, one ResultMessage per query,
and multi-query sessions (a later ``query`` continues the same conversation).
"""
import asyncio
import json
import os
import typing
import unittest
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

from nexteval import ClaudeCodeTaskRunner, minimize
from nexteval.interop import claude_task


@dataclass
class SystemMessage:
    subtype: str
    data: dict


@dataclass
class AssistantMessage:
    content: list
    model: str = "test-model"
    message_id: str = "message-1"


@dataclass
class ResultMessage:
    is_error: bool = False
    subtype: str = "success"
    usage: dict = None
    num_turns: int = 0
    result: str = None
    terminal_reason: str = None


FINALIZE = ("finalize", {"reason": "done"})
LINE = ("run_line_search", {"direction": "coordinate", "max_evaluations": 1})
IDLE = None  # a text-only assistant turn


def fake_sdk(*, script=None, drop=None, extra=None, no_init=False, hang=False,
             error_queries=(), hooks=True, reorder=False, mismatch_ids=False, replay=False,
             concurrent=False, thinking=False):
    """``script`` lists queries; a query lists turns; a turn is a list of
    ``(tool, arguments)`` calls or ``IDLE`` for a text-only reply."""
    state = SimpleNamespace(closed=False, calls=[], prompts=[], options=None,
                            hook_stops=0, interrupted=False)
    script = [[[FINALIZE]]] if script is None else script

    class Client:
        def __init__(self, options):
            state.options = options

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            state.closed = True

        async def query(self, prompt):
            state.prompts.append(prompt)

        async def interrupt(self):
            state.interrupted = True

        async def receive_response(self):
            options = state.options
            index = len(state.prompts) - 1
            if index == 0 and not no_init:
                names = [n for n in options.allowed_tools if not n.endswith("__" + str(drop))]
                names += list(extra or ())
                yield SystemMessage("init", {"tools": names, "claude_code_version": "0.0-fake",
                                             "session_id": "fake-session"})
            if hang:
                await asyncio.sleep(100)
            specs = {s.name: s for s in options.mcp_servers["nexteval"]["tools"]}
            pre = [h for m in options.hooks.get("PreToolUse", []) for h in m.hooks] if hooks else []
            post = [h for m in options.hooks.get("PostToolUse", []) for h in m.hooks]
            turns = script[index] if index < len(script) else []
            for turn, calls in enumerate(turns):
                message_id = f"message-{index}-{turn}"
                if calls is IDLE:
                    yield AssistantMessage([SimpleNamespace(type="text", text="Working on it.")],
                                           message_id=message_id)
                    continue
                blocks = [SimpleNamespace(name="mcp__nexteval__" + name, input=args,
                                          id=f"toolu-{index}-{turn}-{i}")
                          for i, (name, args) in enumerate(calls)]
                content = blocks
                if thinking and index == 0 and turn == 0:
                    # A reasoning block ahead of the calls, as a route that
                    # ignored a disabled control would return it.
                    content = [SimpleNamespace(type="thinking", thinking="private",
                                               signature="sig"), *blocks]

                async def deliver(block, name, args):
                    """One PreToolUse -> handler -> PostToolUse delivery; True stops."""
                    hook_id = "toolu-unknown" if mismatch_ids else block.id
                    allowed = True
                    for hook in pre:
                        out = await hook({"tool_name": block.name, "tool_input": args,
                                          "tool_use_id": hook_id}, hook_id, {"signal": None})
                        specific = out.get("hookSpecificOutput") or {}
                        allowed = allowed and specific.get("permissionDecision") != "deny"
                    if not allowed:
                        state.calls.append({"denied": True})
                        return False
                    if concurrent and block is blocks[0]:
                        await asyncio.sleep(0.01)
                    try:
                        reply = await specs[name].handler(args)
                    except Exception as exc:
                        state.calls.append({"handler_error": str(exc)})
                        return False
                    state.calls.append(json.loads(reply["content"][0]["text"]))
                    for hook in post:
                        out = await hook({"tool_name": block.name, "tool_use_id": hook_id},
                                         hook_id, {"signal": None})
                        if out.get("continue_") is False:
                            state.hook_stops += 1
                            return True
                    return False

                async def run_calls(blocks=blocks, calls=calls):
                    if concurrent:
                        stopped = await asyncio.gather(*(
                            deliver(block, name, args)
                            for block, (name, args) in zip(blocks, calls)))
                        if replay:
                            for block, (name, args) in zip(blocks, calls):
                                if name != "finalize":
                                    await deliver(block, name, args)
                        return any(stopped)
                    for block, (name, args) in zip(blocks, calls):
                        # ``replay`` redelivers the same tool_use id once more,
                        # as a lost response or a resumed session would.
                        deliveries = 2 if replay and name != "finalize" else 1
                        for _ in range(deliveries):
                            if await deliver(block, name, args):
                                return True
                    return False

                if reorder:
                    # Adversarial scheduling: the CLI's control requests for
                    # this message are handled BEFORE the consumer sees it.
                    pending = asyncio.create_task(run_calls())
                    await asyncio.sleep(0)
                    yield AssistantMessage(content, message_id=message_id)
                    stopped = await pending
                else:
                    yield AssistantMessage(content, message_id=message_id)
                    stopped = await run_calls()
                if stopped:
                    break
            failed = index in error_queries
            yield ResultMessage(is_error=failed,
                                subtype="error_during_execution" if failed else "success",
                                usage={"input_tokens": 7}, num_turns=len(turns),
                                result="provider failed" if failed else None)

    module = SimpleNamespace(
        __name__="claude_agent_sdk",
        ClaudeAgentOptions=lambda **kw: SimpleNamespace(**kw), ClaudeSDKClient=Client,
        SdkMcpTool=lambda **kw: SimpleNamespace(**kw),
        HookMatcher=lambda **kw: SimpleNamespace(**kw),
        create_sdk_mcp_server=lambda name, tools: {"tools": tools},
        SystemMessage=SystemMessage, AssistantMessage=AssistantMessage, ResultMessage=ResultMessage,
    )
    return module, state


def fake_runtime():
    return patch("nexteval.interop.claude_task.claude_runtime", return_value=(
        "/fake/claude", {"observed": {"sdk": "test", "cli": "0.0-fake"}}))


class ClaudeTaskRunnerTests(unittest.TestCase):
    def setUp(self):
        probe = fake_runtime()
        probe.start()
        self.addCleanup(probe.stop)

    def solve(self, sdk, runner=None, fun=None, **options):
        with patch.dict("sys.modules", {"claude_agent_sdk": sdk}):
            return minimize(fun or (lambda x: float(x @ x)), [1., 2.],
                            runner=runner or ClaudeCodeTaskRunner(model="test-model"),
                            options={"maxfev": 4, **options})

    # ------------------------------------------------------- registration
    def test_concurrent_handlers_cannot_swap_replay_results(self):
        sdk, state = fake_sdk(script=[[[LINE, ("get_state", {})], [FINALIZE]]],
                              concurrent=True, replay=True)
        result = self.solve(sdk, maxfev=10)
        self.assertIsNone(result.runner_error, result)
        self.assertEqual(result.nfev, 2)
        self.assertEqual(state.calls[1], state.calls[2], "line-search replay got another call's result")
        self.assertEqual(state.calls[0], state.calls[3], "get_state replay got another call's result")
        self.assertEqual(result.runner_report["replays_served"], 2)

    def test_indistinguishable_concurrent_admissions_fail_closed(self):
        sdk, _ = fake_sdk(script=[[[LINE, LINE]]], concurrent=True)
        result = self.solve(sdk, maxfev=10)
        self.assertEqual(result.status, 9)
        self.assertEqual(result.nfev, 1)
        self.assertIn("unambiguous", result.runner_report["sdk_error"])

    def test_assistant_reuses_id_with_different_arguments_is_rejected(self):
        sdk, state = fake_sdk(script=[[[LINE], [FINALIZE]]])
        original = sdk.ClaudeSDKClient

        class ReusedIdClient(original):
            async def receive_response(self):
                async for message in super().receive_response():
                    if isinstance(message, AssistantMessage) and message.content:
                        message.content[0].id = "same-call"
                    yield message

        sdk.ClaudeSDKClient = ReusedIdClient
        result = self.solve(sdk)
        self.assertEqual(result.status, 9)
        self.assertEqual(result.nfev, 2)
        self.assertIn("changed its arguments", result.runner_report["sdk_error"])
        self.assertEqual(len(state.calls), 1)

    def test_all_tools_guidance_and_terminal_handshake(self):
        sdk, state = fake_sdk()
        result = self.solve(sdk, user_instructions="Prefer continued campaigns.")
        self.assertIsNone(result.runner_error)
        report = result.runner_report
        self.assertEqual(report["stop"], "completed")
        self.assertEqual(report["harness_version"], "nexteval/4")
        self.assertEqual(report["contract"], "nexteval.task-agent/2")
        self.assertEqual(report["task_contract"], "nexteval.task-agent/2")
        self.assertTrue(report["tool_registration"]["matched"])
        self.assertEqual(report["tool_registration"]["runtime"]["cli_version"], "0.0-fake")
        self.assertEqual((report["queries"], report["corrections_sent"], report["turns_declared"]),
                         (1, 0, 1))
        self.assertIn("Prefer continued campaigns.", state.prompts[0])
        self.assertNotIn("Prefer continued campaigns.", state.options.system_prompt)
        self.assertEqual(state.options.tools, [])
        self.assertEqual(state.options.setting_sources, [])
        self.assertIsNone(state.options.fallback_model)
        self.assertEqual(set(state.options.hooks), {"PreToolUse", "PostToolUse"})
        self.assertEqual(state.hook_stops, 1)
        self.assertTrue(state.closed)
        self.assertEqual(result.nfev, 1)
        json.dumps(report)  # serializable, as the summary requires

    def test_missing_tool_fails_before_dispatch_and_names_versions(self):
        sdk, state = fake_sdk(drop="run_line_search")
        result = self.solve(sdk)
        self.assertEqual(result.status, 9)
        self.assertIn("run_line_search", result.runner_report["sdk_error"])
        self.assertIn("cli_version=0.0-fake", result.runner_report["sdk_error"])
        self.assertEqual(state.calls, [])
        self.assertEqual(result.nfev, 1)
        self.assertTrue(state.closed)

    def test_unexpected_extra_tool_is_rejected(self):
        sdk, state = fake_sdk(extra=["mcp__nexteval__shell"])
        result = self.solve(sdk)
        self.assertEqual(result.status, 9)
        self.assertIn("unexpected=['mcp__nexteval__shell']", result.runner_report["sdk_error"])
        self.assertEqual(state.calls, [])

    def test_empty_receipt_is_not_assumed_valid(self):
        sdk, _ = fake_sdk(no_init=True, script=[[]])
        result = self.solve(sdk)
        self.assertEqual(result.status, 9)
        self.assertIn("registration receipt", result.runner_report["sdk_error"])

    # ------------------------------------------------------- turn boundaries
    def test_turn_boundary_and_conditional_validation(self):
        sdk, state = fake_sdk(script=[[
            [("run_line_search", {"direction": "custom", "max_evaluations": 2})],
            [("run_line_search", {"direction": "coordinate", "max_evaluations": "2"})],
            [FINALIZE],
        ]])
        result = self.solve(sdk)
        self.assertIsNone(result.runner_error)
        self.assertFalse(state.calls[0]["ok"])
        self.assertTrue(state.calls[1]["ok"])
        self.assertEqual(result.nfev, 3)
        self.assertEqual(result.runner_report["turns_declared"], 3)

    def test_reordered_tool_request_waits_for_its_assistant_message(self):
        # Turn 2 carries two sampling actions and its control requests are
        # handled before the consumer sees the assistant message. The second
        # action of that turn, not the first, must be the deferred one.
        sdk, state = fake_sdk(reorder=True, script=[[[LINE], [LINE, LINE], [FINALIZE]]])
        result = self.solve(sdk, maxfev=10)
        self.assertIsNone(result.runner_error)
        self.assertEqual([c.get("ok") for c in state.calls[:3]], [True, True, False])
        self.assertTrue(state.calls[2]["deferred"])
        self.assertEqual(result.deferred_action_count, 1)
        self.assertEqual(result.runner_report["turns_declared"], 3)
        self.assertEqual(result.runner_report["gate_errors"], 0)
        self.assertEqual(result.nfev, 3)

    def test_call_without_pre_tool_use_admission_fails_closed(self):
        sdk, state = fake_sdk(hooks=False, script=[[[LINE]]])
        result = self.solve(sdk)
        self.assertEqual(result.status, 9)
        self.assertIn("admission", state.calls[0]["handler_error"])
        self.assertIn("admission", result.runner_report["sdk_error"])
        self.assertEqual(result.runner_report["stop"], "harness-error")
        self.assertTrue(state.interrupted)
        self.assertEqual(result.nfev, 1)  # nothing was dispatched

    def test_redelivered_tool_use_id_is_served_from_the_record(self):
        sdk, state = fake_sdk(replay=True, script=[[[LINE], [FINALIZE]]])
        result = self.solve(sdk)
        self.assertIsNone(result.runner_error)
        self.assertEqual(state.calls[0], state.calls[1])  # same recorded reply
        self.assertEqual(result.runner_report["replays_served"], 1)
        self.assertEqual(result.runner_report["gateway_calls"], 2)
        self.assertEqual(result.nfev, 2)  # the line search was executed once
        self.assertEqual(result.status, 7)

    def test_unmatched_tool_use_id_is_denied(self):
        sdk, state = fake_sdk(mismatch_ids=True, script=[[[LINE]]])
        with patch.object(claude_task, "EVENT_WAIT_S", 0.05):
            result = self.solve(sdk)
        self.assertEqual(state.calls, [{"denied": True}])
        self.assertEqual(result.runner_report["gate_errors"], 1)
        self.assertEqual(result.nfev, 1)
        self.assertNotEqual(result.status, 7)

    # ------------------------------------------------------- idle replies
    def test_idle_before_tools_is_corrected_in_the_same_session(self):
        sdk, state = fake_sdk(script=[[IDLE], [[LINE], [FINALIZE]]])
        result = self.solve(sdk)
        self.assertIsNone(result.runner_error)
        self.assertEqual(result.status, 7)
        self.assertEqual(result.nfev, 2)
        self.assertEqual(state.prompts[1], claude_task.IDLE_CORRECTION_TEXT)
        self.assertEqual(len(state.prompts), 2)
        report = result.runner_report
        self.assertEqual((report["queries"], report["idle_replies"], report["corrections_sent"]),
                         (2, 1, 1))
        self.assertEqual(report["stop"], "completed")

    def test_idle_after_tools_is_corrected_in_the_same_session(self):
        sdk, state = fake_sdk(script=[[[LINE], IDLE], [[FINALIZE]]])
        result = self.solve(sdk)
        self.assertIsNone(result.runner_error)
        self.assertEqual(result.nfev, 2)
        self.assertEqual(len(state.prompts), 2)
        self.assertEqual(result.runner_report["corrections_sent"], 1)
        self.assertEqual(result.runner_report["stop"], "completed")

    def test_repeated_idle_stops_as_no_tool_progress(self):
        sdk, state = fake_sdk(script=[[IDLE], [IDLE], [[FINALIZE]]])
        result = self.solve(sdk)
        self.assertEqual(result.status, 9)
        self.assertFalse(result.success)
        self.assertEqual(result.runner_report["stop"], "model-no-tool-progress")
        self.assertEqual(len(state.prompts), 2)  # one correction, then stop
        self.assertEqual(result.runner_report["corrections_sent"], 1)
        self.assertEqual(result.runner_report["idle_replies"], 2)
        self.assertTrue(state.closed)

    def test_idle_corrections_zero_is_the_strict_policy(self):
        sdk, state = fake_sdk(script=[[IDLE], [[FINALIZE]]])
        result = self.solve(sdk, runner=ClaudeCodeTaskRunner(model="m", idle_corrections=0))
        self.assertEqual(result.status, 9)
        self.assertEqual(result.runner_report["stop"], "model-no-tool-progress")
        self.assertEqual(len(state.prompts), 1)

    def test_progress_between_idle_replies_resets_the_streak(self):
        sdk, state = fake_sdk(script=[[IDLE], [[LINE], IDLE], [[FINALIZE]]])
        result = self.solve(sdk)
        self.assertIsNone(result.runner_error)
        self.assertEqual(len(state.prompts), 3)
        self.assertEqual(result.runner_report["corrections_sent"], 2)
        self.assertEqual(result.runner_report["stop"], "completed")

    def test_genuine_finalize_sends_no_correction(self):
        sdk, state = fake_sdk(script=[[[LINE], [FINALIZE]]])
        result = self.solve(sdk)
        self.assertEqual(result.status, 7)
        self.assertTrue(result.success)
        self.assertEqual(len(state.prompts), 1)
        self.assertEqual(result.runner_report["corrections_sent"], 0)
        # A finalize with no sampling decision is the kernel's empty episode.
        sdk, state = fake_sdk()
        self.assertEqual(self.solve(sdk).status, 12)

    def test_budget_exhaustion_ends_the_session_without_correction(self):
        sdk, state = fake_sdk(script=[[
            [("run_line_search", {"direction": "coordinate", "max_evaluations": 5})], IDLE,
        ]])
        result = self.solve(sdk, maxfev=3)
        self.assertEqual(result.status, 1)
        self.assertEqual(result.nfev, 3)
        self.assertEqual(len(state.prompts), 1)
        self.assertEqual(state.hook_stops, 1)
        self.assertEqual(result.runner_report["stop"], "completed")
        self.assertEqual(result.runner_report["corrections_sent"], 0)

    def test_sdk_error_result_is_never_corrected(self):
        sdk, state = fake_sdk(script=[[IDLE], [[FINALIZE]]], error_queries={0})
        result = self.solve(sdk)
        self.assertEqual(result.status, 9)
        self.assertEqual(result.runner_report["stop"], "harness-error")
        self.assertEqual(result.runner_report["sdk_error"], "provider failed")
        self.assertEqual(len(state.prompts), 1)

    def test_provider_error_after_finalize_is_not_hidden(self):
        sdk, _ = fake_sdk(error_queries={0})
        result = self.solve(sdk)
        self.assertEqual(result.runner_report["stop"], "harness-error")
        self.assertIsNotNone(result.runner_error)

    def test_turn_limit_stops_corrections(self):
        sdk, state = fake_sdk(script=[[IDLE], [[FINALIZE]]])
        result = self.solve(sdk, runner=ClaudeCodeTaskRunner(model="m", max_turns=1))
        self.assertEqual(result.status, 9)
        self.assertEqual(result.runner_report["stop"], "turn-limit")
        self.assertEqual(len(state.prompts), 1)

    def test_turn_limit_applies_inside_a_continuation_query(self):
        sdk, state = fake_sdk(script=[[IDLE], [[LINE], [LINE], [FINALIZE]]])
        result = self.solve(sdk, maxfev=20,
                            runner=ClaudeCodeTaskRunner(model="test-model", max_turns=2))
        self.assertEqual(result.nfev, 2)
        self.assertEqual(result.runner_report["stop"], "turn-limit")
        self.assertEqual(len(state.calls), 1)

    # ------------------------------------------------------- deadlines
    def test_expired_direct_run_does_not_probe_cli(self):
        sdk, state = fake_sdk()
        runner = ClaudeCodeTaskRunner()
        with patch.dict("sys.modules", {"claude_agent_sdk": sdk}), patch.object(
                runner, "preflight", side_effect=AssertionError("expired task must not probe CLI")):
            report = runner.run({"tools": [], "budgets": {"wall_time_remaining_s": 0}}, None)
        self.assertEqual(report["stop"], "wall-timeout")
        self.assertFalse(state.prompts)

    def test_timeout_closes_sdk_and_retains_incumbent(self):
        sdk, state = fake_sdk(hang=True)
        result = self.solve(sdk, wall_time_limit_s=0.05)
        self.assertEqual(result.status, 8)
        self.assertEqual(result.fun, 5.)
        self.assertEqual(result.nfev, 1)
        self.assertTrue(state.closed)

    def test_sdk_timeout_is_not_the_solver_wall_deadline(self):
        sdk, state = fake_sdk()
        original = sdk.ClaudeSDKClient

        class TimeoutClient(original):
            async def query(self, prompt):
                raise asyncio.TimeoutError("SDK connection handshake timed out")

        sdk.ClaudeSDKClient = TimeoutClient
        result = self.solve(sdk, wall_time_limit_s=60)
        self.assertEqual(result.status, 9)
        self.assertEqual(result.runner_report["stop"], "harness-error")
        self.assertIn("handshake", result.runner_report["sdk_error"])
        self.assertTrue(state.closed)

    def test_session_deadline_is_the_remaining_global_budget(self):
        for timeout_s, expected in ((None, 3.0), (2.0, 2.0), (30.0, 3.0)):
            with self.subTest(timeout_s=timeout_s):
                now = [100.0]

                def slow(x, now=now):
                    now[0] += 7.0  # the initial evaluation takes 7 s
                    return float(x @ x)

                sdk, _ = fake_sdk()
                with patch("nexteval.engine.episode.time.monotonic",
                           side_effect=lambda now=now: now[0]):
                    result = self.solve(sdk, fun=slow, wall_time_limit_s=10.0,
                                        runner=ClaudeCodeTaskRunner(model="m", timeout_s=timeout_s))
                self.assertEqual(result.runner_report["session_timeout_s"], expected)
                self.assertEqual(result.runner_report["stop"], "completed")

    def test_slow_initial_evaluation_never_starts_a_session(self):
        now = [100.0]

        def slow(x):
            now[0] += 12.0
            return float(x @ x)

        sdk, state = fake_sdk()
        with patch("nexteval.engine.episode.time.monotonic", side_effect=lambda: now[0]):
            result = self.solve(sdk, fun=slow, wall_time_limit_s=10.0)
        self.assertEqual(result.status, 8)
        self.assertFalse(result.success)
        self.assertEqual((result.nfev, result.fun), (1, 5.))
        self.assertIsNone(state.options)  # no SDK client was ever created
        self.assertEqual(state.prompts, [])
        self.assertIsNone(result.runner_report)

    def test_exhausted_task_budget_returns_wall_timeout_without_a_session(self):
        sdk, state = fake_sdk()
        runner = ClaudeCodeTaskRunner(model="m")
        with patch.dict("sys.modules", {"claude_agent_sdk": sdk}):
            report = runner.run({"tools": [], "budgets": {"wall_time_remaining_s": 0.0}},
                                gateway=None)
        self.assertEqual(report["stop"], "wall-timeout")
        self.assertEqual(state.prompts, [])

    # ------------------------------------------------------- preflight
    def test_preflight_refuses_invalid_configuration_before_objective(self):
        calls = []

        def fun(x):
            calls.append(x)
            return 1.0

        env = {k: v for k, v in os.environ.items() if k != "NX_MISSING_SOURCE_VAR"}
        sdk, _ = fake_sdk()
        unmapped = ClaudeCodeTaskRunner(env_from={"ANTHROPIC_API_KEY": "NX_MISSING_SOURCE_VAR"})
        cases = [
            ("missing sdk", None, ClaudeCodeTaskRunner(), ImportError),
            ("missing env source", sdk, unmapped, ValueError),
            ("unusable cli_path", sdk, ClaudeCodeTaskRunner(cli_path="/nonexistent/claude-nx"),
             ValueError),
        ]
        for label, module, runner, error in cases:
            with self.subTest(label=label), \
                    patch.dict("sys.modules", {"claude_agent_sdk": module}), \
                    patch.dict(os.environ, env, clear=True):
                with self.assertRaises(error) as caught:
                    minimize(fun, [1.], runner=runner, options={"maxfev": 3})
                self.assertNotIn("secret", str(caught.exception))
            self.assertEqual(calls, [])

    def test_preflight_names_the_missing_source_variable_not_a_value(self):
        sdk, _ = fake_sdk()
        runner = ClaudeCodeTaskRunner(env_from={"ANTHROPIC_API_KEY": "NX_MISSING_SOURCE_VAR"})
        env = {k: v for k, v in os.environ.items() if k != "NX_MISSING_SOURCE_VAR"}
        with patch.dict("sys.modules", {"claude_agent_sdk": sdk}), \
                patch.dict(os.environ, env, clear=True), self.assertRaises(ValueError) as caught:
            runner.preflight({})
        self.assertIn("NX_MISSING_SOURCE_VAR", str(caught.exception))

    def test_preflight_refuses_a_running_event_loop_before_objective(self):
        calls = []
        sdk, _ = fake_sdk()

        async def inside_loop():
            with patch.dict("sys.modules", {"claude_agent_sdk": sdk}):
                minimize(lambda x: calls.append(x) or 1.0, [1.],
                         runner=ClaudeCodeTaskRunner(), options={"maxfev": 3})

        with self.assertRaises(RuntimeError) as caught:
            asyncio.run(inside_loop())
        self.assertIn("asyncio.to_thread", str(caught.exception))
        self.assertEqual(calls, [])

    def test_preflight_checks_effort_against_the_installed_sdk_source(self):
        sdk, _ = fake_sdk()
        types_module = SimpleNamespace(EffortLevel=typing.Literal["low", "medium", "high"])
        calls = []
        modules = {"claude_agent_sdk": sdk, "claude_agent_sdk.types": types_module}
        with patch.dict("sys.modules", modules):
            with self.assertRaises(ValueError) as caught:
                minimize(lambda x: calls.append(x) or 1.0, [1.],
                         runner=ClaudeCodeTaskRunner(effort="xhigh"), options={"maxfev": 3})
            self.assertIn("xhigh", str(caught.exception))
            self.assertEqual(ClaudeCodeTaskRunner(effort="high").describe()["sdk_effort_levels"],
                             ["low", "medium", "high"])
            result = minimize(lambda x: float(x @ x), [1., 2.],
                              runner=ClaudeCodeTaskRunner(effort="high"), options={"maxfev": 3})
        self.assertEqual(calls, [])
        self.assertIsNone(result.runner_error)
        self.assertEqual(result.runner_report["stop"], "completed")

    def test_effort_levels_agree_with_the_installed_sdk(self):
        try:
            import claude_agent_sdk
        except ImportError:
            self.skipTest("optional claude-agent-sdk not installed")
        levels = claude_task._sdk_effort_levels(claude_agent_sdk)
        self.assertIsNotNone(levels)
        self.assertEqual(set(levels), set(claude_task.EFFORT_LEVELS))

    def test_conflicting_model_and_limits_rejected_before_eval(self):
        calls = []
        for kw in ({"model": "env"}, {"options": {"model_call_limit": 3}}):
            with self.assertRaises(ValueError):
                minimize(lambda x: calls.append(x), [1.], runner=ClaudeCodeTaskRunner(), **kw)
        self.assertEqual(calls, [])

    def test_constructor_validation(self):
        for kwargs in ({"effort": "extreme"}, {"idle_corrections": -1}, {"idle_corrections": True},
                       {"max_turns": 0}, {"timeout_s": 0}, {"cli_path": ""},
                       {"thinking": {"type": "enabled"}},
                       {"base_url": "https://user:pw@host/x"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ClaudeCodeTaskRunner(**kwargs)

    # ------------------------------------------------------- metadata
    def test_describe_is_the_truthful_public_contract(self):
        runner = ClaudeCodeTaskRunner(env_from={"ANTHROPIC_API_KEY": "MY_TEST_KEY"},
                                      effort="xhigh", idle_corrections=2)
        with patch.dict(os.environ, {"MY_TEST_KEY": "private-credential-value"}):
            described = runner.describe()
        rendered = json.dumps(described)
        self.assertNotIn("private-credential-value", rendered)
        self.assertEqual(described["isolation_class"], "trusted-external-harness")
        self.assertIs(described["os_sandbox"], False)
        self.assertEqual(described["child_environment"],
                         "inherits-parent-environment-plus-env_from")
        self.assertEqual(described["home"], "inherited")
        self.assertEqual(described["contract"], "nexteval.task-agent/2")
        self.assertEqual(described["harness_version"], "nexteval/4")
        self.assertEqual(described["idle_reply_policy"], "same-session-correction/1")
        self.assertEqual(described["idle_corrections"], 2)
        self.assertEqual(described["effort_requested"], "xhigh")
        self.assertEqual(described["turn_boundary_gate"], "pre-tool-use-hook/tool_use_id")
        self.assertIn("env_from-sources", described["preflight"])
        mapped_home = ClaudeCodeTaskRunner(env_from={"HOME": "NX_HOME"}).describe()
        self.assertEqual(mapped_home["home"], "mapped")
        self.assertTrue(ClaudeCodeTaskRunner.uses_external_model)

    def test_session_persistence_is_an_explicit_opt_in(self):
        sdk, state = fake_sdk(script=[[[FINALIZE]]])
        result = self.solve(sdk)
        self.assertIsNone(result.runner_error, result)
        self.assertEqual(state.options.extra_args, {"no-session-persistence": None})
        self.assertIs(ClaudeCodeTaskRunner().describe()["session_persistence"], False)
        sdk, state = fake_sdk(script=[[[FINALIZE]]])
        result = self.solve(sdk, runner=ClaudeCodeTaskRunner(model="test-model", session_persistence=True))
        self.assertIsNone(result.runner_error, result)
        self.assertEqual(state.options.extra_args, {})
        self.assertIs(ClaudeCodeTaskRunner(session_persistence=True).describe()["session_persistence"], True)
        with self.assertRaises(ValueError):
            ClaudeCodeTaskRunner(session_persistence="yes")

    def test_auth_indirection_not_persisted(self):
        with self.assertRaises(ValueError):
            ClaudeCodeTaskRunner(env_from={"ANTHROPIC_API_KEY": "secret-value-not-name"})

    def test_import_and_construction_work_without_the_optional_sdk(self):
        with patch.dict("sys.modules", {"claude_agent_sdk": None}):
            runner = ClaudeCodeTaskRunner(model="m")
            self.assertIsNone(runner.describe()["sdk_effort_levels"])
            with self.assertRaises(ImportError):
                runner.run({"tools": [], "budgets": {}}, gateway=None)
            with self.assertRaises(ImportError):
                runner.preflight({})

    # ------------------------------------------------------- redaction
    def test_transport_exception_redacts_credentials_and_preserves_receipt(self):
        sdk, state = fake_sdk()
        original = sdk.ClaudeSDKClient

        class BrokenClient(original):
            async def receive_response(self):
                yield SystemMessage("init", {"tools": state.options.allowed_tools,
                                             "claude_code_version": "0.0-fake"})
                raise RuntimeError("transport rejected " + os.environ["NX_TEST_CREDENTIAL"])

        sdk.ClaudeSDKClient = BrokenClient
        secret = "synthetic-review-secret-not-real"
        with patch.dict("sys.modules", {"claude_agent_sdk": sdk}), patch.dict(
            os.environ, {"NX_TEST_CREDENTIAL": secret}
        ):
            result = minimize(
                lambda x: float(x @ x), [1.],
                runner=ClaudeCodeTaskRunner(env_from={"ANTHROPIC_API_KEY": "NX_TEST_CREDENTIAL"}),
                options={"maxfev": 3},
            )
        self.assertNotIn(secret, str(result))
        self.assertEqual(result.status, 9)
        self.assertEqual(result.nfev, 1)
        self.assertEqual(result.fun, 1.)
        self.assertTrue(result.runner_report["tool_registration"]["matched"])
        self.assertIn("RuntimeError", result.runner_report["sdk_error"])
        self.assertTrue(state.closed)

    def test_redaction_targets_credential_names_not_unrelated_values(self):
        sdk, state = fake_sdk()
        original = sdk.ClaudeSDKClient
        text = ("flag false stayed false; short hf abc kept; mapped s3cr3t gone; "
                "ambient ambient-secret-value-1234 gone")

        class BrokenClient(original):
            async def receive_response(self):
                yield SystemMessage("init", {"tools": state.options.allowed_tools,
                                             "claude_code_version": "0.0-fake"})
                raise RuntimeError(text)

        sdk.ClaudeSDKClient = BrokenClient
        env = {"TOKENIZERS_PARALLELISM": "false", "HF_TOKEN": "abc",
               "NX_SHORT_SECRET_SOURCE": "s3cr3t", "MY_GATEWAY_TOKEN": "ambient-secret-value-1234"}
        runner = ClaudeCodeTaskRunner(env_from={"ANTHROPIC_API_KEY": "NX_SHORT_SECRET_SOURCE"})
        with patch.dict("sys.modules", {"claude_agent_sdk": sdk}), patch.dict(os.environ, env):
            result = minimize(lambda x: float(x @ x), [1.], runner=runner, options={"maxfev": 3})
        error = result.runner_report["sdk_error"]
        self.assertIn("flag false stayed false", error)
        self.assertIn("short hf abc kept", error)
        self.assertNotIn("s3cr3t", error)
        self.assertNotIn("ambient-secret-value-1234", error)
        self.assertIn("mapped [REDACTED] gone", error)
        self.assertIn("ambient [REDACTED] gone", error)


if __name__ == "__main__":
    unittest.main()
