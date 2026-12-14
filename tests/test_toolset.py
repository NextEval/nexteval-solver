"""nexteval.toolset/1, the shared decision space: the autopilot is the textbook policy
(reported as textbook) and the agent's fallback; every action of that policy is
an agent tool with the same arguments. Offline and deterministic."""
from __future__ import annotations

import pathlib
import unittest

import numpy as np

from nexteval import AutopilotRunner, FallbackRunner, minimize
from nexteval.agent.task_runner import _SYSTEM_PROMPTS, build_task_messages
from nexteval.agent.task_tools import AUTOPILOT_REFERENCE_INSTRUCTIONS
from nexteval.engine.autopilot import FALLBACK_RESERVE_S, TEXTBOOK_ACTIONS

ROOT = pathlib.Path(__file__).resolve().parents[1]
OPTIONS = {"maxfev": 80, "invalid_eval_limit": 80, "task_max_tool_calls": 2000,
           "objective_noise": "unknown", "trace": "off", "return_evaluation_history": True,
           "analysis_helpers": True}


def _valley(x):
    x = np.asarray(x, dtype=float)
    return float(sum(10.0 * (x[i + 1] - x[i] ** 2) ** 2 + (1.0 - x[i]) ** 2
                     for i in range(len(x) - 1)))


def _bowl(x):
    x = np.asarray(x, dtype=float)
    return float((x[0] - 1.0) ** 2 + 3.0 * (x[1] + 0.5) ** 2 + (x[2] - 2.0) ** 2)


def _wall(x):
    x = np.asarray(x, dtype=float)
    value = float(np.sum((x - 0.3) ** 2))
    return float("nan") if x[0] > 1.5 else value


CASES = ((_valley, [-1.2, 1.0, 0.5, -0.3]), (_bowl, [3.0, 2.0, -1.0]), (_wall, [0.0, 0.0]),
         (_valley, [2.0, 2.0]))


def _solve(fun, x0, runner, toolset="nexteval.toolset/1", **extra):
    return minimize(fun, np.asarray(x0, dtype=float), runner=runner, toolset=toolset,
                    options={**OPTIONS, **extra})


def _history(result):
    return [(tuple(float(v) for v in rec["x"]), repr(float(rec["f"])) if rec.get("f") is not None else None)
            for rec in result.get("history") or []]


class _Capture:
    """Record the task description, then finalize."""

    def __init__(self):
        self.task = None

    def describe(self):
        return {"class": "Capture"}

    def run(self, task, gateway):
        self.task = task
        gateway.call("finalize", {"reason": "capture"})
        return {"stop": "completed"}


class _Idle:
    """An agent that returns at once without a tool call (a session that ended)."""

    def describe(self):
        return {"class": "Idle"}

    def run(self, task, gateway):
        return {"stop": "completed"}


class _Crash:
    def describe(self):
        return {"class": "Crash"}

    def run(self, task, gateway):
        raise RuntimeError("session broke")


class _OneSlice:
    """One trust-region slice of its own, then a reply without a tool call."""

    timeout_s = None

    def describe(self):
        return {"class": "OneSlice"}

    def run(self, task, gateway):
        self.task = task
        gateway.begin_turn()
        self.reply = gateway.call("run_trust_region", {"max_evaluations": 7, "continuation": "auto",
                                                       "rationale": "test"})
        return {"stop": "completed"}


class _Finalizer:
    def describe(self):
        return {"class": "Finalizer"}

    def run(self, task, gateway):
        gateway.begin_turn()
        gateway.call("run_trust_region", {"max_evaluations": 5, "rationale": "test"})
        gateway.call("finalize", {"reason": "done"})
        return {"stop": "completed"}


class _Recorder:
    """Wraps a gateway and records every call an autopilot makes."""

    def __init__(self, gateway):
        self._gateway = gateway
        self.calls = []

    def __getattr__(self, name):
        return getattr(self._gateway, name)

    def call(self, name, arguments=None):
        self.calls.append((name, dict(arguments or {})))
        return self._gateway.call(name, arguments)


class _RecordingAutopilot(AutopilotRunner):
    def run(self, task, gateway):
        self.task = task
        self.recorder = _Recorder(gateway)
        return super().run(task, self.recorder)


def _schemas(task):
    out = {}
    for tool in task["tools"]:
        schema = tool.get("input_schema") or tool.get("parameters") or tool.get("inputSchema") or {}
        out[tool["name"]] = schema
    return out


def _valid(schema, arguments):
    props = schema.get("properties", {})
    for key, value in arguments.items():
        if key not in props:
            return f"{key} not declared"
        spec = props[key]
        if "enum" in spec and value not in spec["enum"]:
            return f"{key}={value!r} not in {spec['enum']}"
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if "minimum" in spec and value < spec["minimum"]:
                return f"{key}={value} below {spec['minimum']}"
            if "maximum" in spec and value > spec["maximum"]:
                return f"{key}={value} above {spec['maximum']}"
    missing = [k for k in schema.get("required") or [] if k not in arguments]
    return f"missing {missing}" if missing else None


class ToolsetShape(unittest.TestCase):

    def test_committed_catalog_matches_the_source(self):
        from nexteval.catalog.render import render_catalog

        committed = (ROOT / "docs" / "tool-catalog.md").read_text(encoding="utf-8")
        self.assertEqual(committed, render_catalog(),
                         "docs/tool-catalog.md is stale; regenerate with\n"
                         "  python -m nexteval.catalog.render > docs/tool-catalog.md")

    def test_the_trust_region_manual_states_the_textbook_defaults(self):
        from nexteval.catalog.manuals import RUN_TRUST_REGION_TEXTBOOK

        text = repr(RUN_TRUST_REGION_TEXTBOOK)
        self.assertIn("default 2n+1", text)
        self.assertIn("'auto' is standard (2n+1) in every dimension", text)
        self.assertNotIn("quadratic_consistent", text)
        self.assertNotIn("noise_floor", text)


class DecisionSpaceParity(unittest.TestCase):
    def test_every_declared_autopilot_action_is_an_agent_tool(self):
        capture = _Capture()
        _solve(_bowl, [3.0, 2.0, -1.0], capture)
        schemas = _schemas(capture.task)
        for name, arguments in TEXTBOOK_ACTIONS:
            self.assertIn(name, schemas, name)
            props = schemas[name].get("properties", {})
            for argument in arguments:
                self.assertIn(argument, props, f"{name}.{argument}")

    def test_every_call_the_autopilot_makes_validates_against_the_agent_schema(self):
        actions = set()
        for fun, x0 in CASES:
            runner = _RecordingAutopilot()
            _solve(fun, x0, runner)
            schemas = _schemas(runner.task)
            self.assertTrue(runner.recorder.calls)
            for name, arguments in runner.recorder.calls:
                self.assertIn(name, schemas, name)
                self.assertIsNone(_valid(schemas[name], arguments), (name, arguments))
                actions.add((name, tuple(sorted(arguments))))
        declared = {(name, tuple(sorted(args))) for name, args in TEXTBOOK_ACTIONS}
        self.assertLessEqual(actions, declared)

    def test_the_textbook_policy_uses_no_other_campaign(self):
        for fun, x0 in CASES:
            result = _solve(fun, x0, AutopilotRunner())
            tools = {str(rec.get("source_tool")) for rec in result.get("history") or []}
            self.assertLessEqual(tools - {"initial_point"}, {"run_trust_region"}, tools)

class TextbookDefaults(unittest.TestCase):
    """The kernel defaults the AUTOPILOT paragraph of the instructions documents."""

    def test_initial_radius_and_trust_region_defaults(self):
        runner = _OneSlice()
        result = _solve(_valley, [-1.2, 1.0, 0.5, -0.3], runner)
        self.assertEqual(result.get("history")[0]["x"], [-1.2, 1.0, 0.5, -0.3])
        summary = runner.reply.get("summary") or {}
        if "npt" in summary:
            self.assertEqual(summary["npt"], 2 * 4 + 1)
        from nexteval.options import SolverOptions
        self.assertEqual(SolverOptions().initial_radius(np.array([5.0, 0.0])), 1.0)


class Fallback(unittest.TestCase):
    def test_immediate_fallback_is_the_autopilot_bit_for_bit(self):
        for fun, x0 in CASES:
            plain = _solve(fun, x0, AutopilotRunner())
            for agent in (_Idle(), _Crash()):
                fell = _solve(fun, x0, FallbackRunner(agent))
                self.assertEqual(_history(fell), _history(plain), (fun.__name__, x0, type(agent)))
                self.assertEqual(fell.status, plain.status)
                fb = fell["runner_report"]["fallback"]
                self.assertTrue(fb["used"])
                self.assertEqual(fb["evaluations_before"], 1)
                self.assertEqual(fb["policy"], "textbook")

    def test_reasons(self):
        fell = _solve(_bowl, [3.0, 2.0, -1.0], FallbackRunner(_Crash()))
        report = fell["runner_report"]
        self.assertEqual(report["fallback"]["reason"], "agent-exception")
        self.assertIn("session broke", report["runtime_error"])
        self.assertEqual(report["stop"], "harness-error")
        idle = _solve(_bowl, [3.0, 2.0, -1.0], FallbackRunner(_Idle()))
        self.assertEqual(idle["runner_report"]["fallback"]["reason"], "agent-stop:completed")

    def test_fallback_continues_from_the_agent_state(self):
        agent = _OneSlice()
        result = _solve(_valley, [-1.2, 1.0, 0.5, -0.3], FallbackRunner(agent))
        fb = result["runner_report"]["fallback"]
        spent = int(agent.reply.get("evaluations") or 0)
        self.assertTrue(fb["used"])
        self.assertEqual(fb["evaluations_before"], 1 + spent)
        self.assertEqual(fb["evaluations_before"] + fb["evaluations"], len(result.get("history")))
        sources = [rec.get("source_tool") for rec in result.get("history")]
        self.assertEqual(sources.count("run_trust_region"), len(sources) - 1)

    def test_a_finalize_ends_the_run_without_fallback(self):
        result = _solve(_bowl, [3.0, 2.0, -1.0], FallbackRunner(_Finalizer()))
        self.assertEqual(result["runner_report"]["fallback"], {"used": False})
        self.assertLess(len(result.get("history")), OPTIONS["maxfev"])

    def test_the_session_deadline_keeps_the_reserve(self):
        agent = _OneSlice()
        runner = FallbackRunner(agent)
        runner._shorten_session({"budgets": {"wall_time_remaining_s": 970.0}})
        self.assertEqual(agent.timeout_s, 970.0 - FALLBACK_RESERVE_S)
        agent.timeout_s = 600.0
        runner._shorten_session({"budgets": {"wall_time_remaining_s": 970.0}})
        self.assertEqual(agent.timeout_s, 600.0)


class Guidance(unittest.TestCase):
    def test_the_reference_strategy_and_prompt_match_the_code(self):
        self.assertIn("max_evaluations 2n+1", AUTOPILOT_REFERENCE_INSTRUCTIONS)
        self.assertIn("radius_factor 1.0", AUTOPILOT_REFERENCE_INSTRUCTIONS)
        self.assertIn("six", AUTOPILOT_REFERENCE_INSTRUCTIONS)
        prompt = _SYSTEM_PROMPTS["task-shared/1"]
        self.assertIn(f"{int(FALLBACK_RESERVE_S)} seconds", prompt)

    def test_toolset_task_carries_the_reference_strategy(self):
        capture = _Capture()
        _solve(_bowl, [3.0, 2.0, -1.0], capture)
        self.assertIn(AUTOPILOT_REFERENCE_INSTRUCTIONS, capture.task["instructions"])
        self.assertEqual(capture.task["instructions_version"], "nexteval.task-instructions/1+helpers")
        build_task_messages(capture.task, prompt_version="task-shared/1")


if __name__ == "__main__":
    unittest.main()
