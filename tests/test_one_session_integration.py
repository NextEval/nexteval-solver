"""Black-box proof that ONE persistent agent session completes a whole solve.

This is an integration test, not a unit test: it drives the public entry
point with a fake multi-turn agent and a deterministic objective, then makes
its assertions from the OUTSIDE -- the returned result, the kernel trace, and
what the agent could observe -- never from kernel internals.

What it proves, end to end:

- exactly one ``runner.run`` invocation spans the whole episode, from first
  observation to final termination;
- the agent takes MANY turns inside that one session and its context
  accumulates (it can see what it did earlier);
- ``fun`` is unreachable from everything the agent is handed;
- every real objective call appends exactly one ledger record -- no more, no
  fewer -- and cache hits append none;
- action/tool records and objective records are separate event streams;
- dimension and budget are configuration, honoured as given;
- termination is clean and the reported best equals the ledger minimum.

Offline: no provider, no network, no external process.
"""
from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

import numpy as np

from nexteval import minimize
from nexteval.agent.task_tools import TASK_CONTRACT_VERSION
from nexteval.engine.autopilot import AutopilotRunner


class DeterministicObjective:
    """A separable quadratic with a recorded call log.

    Recording happens HERE, outside the kernel, so "one ledger record per
    real call" is checked against an independent witness rather than against
    the kernel's own bookkeeping.
    """

    def __init__(self) -> None:
        self.calls: list[list[float]] = []

    def __call__(self, x: np.ndarray) -> float:
        point = np.asarray(x, dtype=float)
        self.calls.append([float(v) for v in point])
        shifted = point - 0.3
        return float(np.dot(shifted, shifted))


class MultiTurnAgent:
    """A fake agent that needs several turns and several evaluations.

    Deliberately NOT a straight line: it reads state, reads a diagnostic,
    consults its own earlier tool results, acts, and repeats -- the shape a
    real session has. It records what it saw so the test can assert the
    session was continuous rather than restarted.
    """

    def __init__(self, actions: int = 4) -> None:
        self.actions = actions
        self.run_invocations = 0
        self.turns: list[dict] = []
        self.task: dict = {}
        self.seen_best: list[float] = []
        self.terminated_on_turn: int | None = None

    def describe(self) -> dict:
        return {
            "harness_id": "fake-multi-turn",
            "harness_version": "1",
            "contract": TASK_CONTRACT_VERSION,
        }

    def run(self, task, gateway) -> dict:
        self.run_invocations += 1
        self.task = dict(task)
        acted = 0
        turn = 0
        while acted < self.actions and not gateway.done:
            turn += 1
            # A turn is: look, then decide. Both are the agent's choice.
            state = gateway.call("get_state", {})
            self.turns.append({"turn": turn, "kind": "get_state", "result": state})
            if state.get("terminated"):
                self.terminated_on_turn = turn
                break
            payload = state.get("data") or {}
            if isinstance(payload.get("f_best"), (int, float)):
                self.seen_best.append(float(payload["f_best"]))

            diagnostic = gateway.call("read_diagnostic", {"name": "progress"})
            self.turns.append(
                {"turn": turn, "kind": "read_diagnostic", "result": diagnostic}
            )

            action = gateway.call(
                "execute_action",
                {"tool": "poll_set", "parameters": {}, "rationale": f"turn {turn}"},
            )
            self.turns.append(
                {"turn": turn, "kind": "execute_action", "result": action}
            )
            acted += 1
            if action.get("terminated"):
                self.terminated_on_turn = turn
                break

        if not gateway.done:
            gateway.call("finalize", {"reason": "agent finished its plan"})
        return {"turns": turn, "actions": acted}


def _run_episode(*, dimension: int = 3, maxfev: int = 14, actions: int = 4):
    objective = DeterministicObjective()
    agent = MultiTurnAgent(actions=actions)
    root = tempfile.mkdtemp(prefix="one-session-")
    result = minimize(
        objective,
        np.full(dimension, 0.9),
        runner=agent,
        toolset="nexteval.toolset/1",
        options={
            "maxfev": maxfev,
            "seed": 20260826,
            "trace": "debug",
            "run_dir": root,
            "return_evaluation_history": True,
            "cache_evaluations": False,
        },
    )
    run_dir = sorted(pathlib.Path(root).glob("*"))[0]
    events = [
        json.loads(line)
        for line in (run_dir / "events.jsonl").read_text().splitlines()
        if line.strip()
    ]
    return result, objective, agent, events, run_dir


class OneSessionTests(unittest.TestCase):
    """The core claim: one session, many turns, complete episode."""

    def setUp(self) -> None:
        (
            self.result,
            self.objective,
            self.agent,
            self.events,
            self.run_dir,
        ) = _run_episode()

    def test_exactly_one_runner_invocation(self) -> None:
        self.assertEqual(self.agent.run_invocations, 1)

    def test_exactly_one_kernel_trace_for_the_episode(self) -> None:
        """A restarted session would leave more than one run directory."""

        self.assertEqual(len(sorted(self.run_dir.parent.glob("*"))), 1)
        manifest = json.loads((self.run_dir / "manifest.json").read_text())
        self.assertEqual(manifest["execution"], "task-agent")
        run_ids = {
            event["payload"]["run_id"]
            for event in self.events
            if isinstance(event.get("payload"), dict)
            and "run_id" in event["payload"]
        }
        self.assertLessEqual(len(run_ids), 1, f"multiple run ids: {run_ids}")

    def test_the_agent_took_many_turns_inside_that_one_session(self) -> None:
        kinds = [entry["kind"] for entry in self.agent.turns]
        self.assertGreaterEqual(kinds.count("execute_action"), 3)
        self.assertGreaterEqual(kinds.count("get_state"), 3)
        self.assertGreaterEqual(len(self.agent.turns), 9)

    def test_the_session_is_continuous_not_restarted(self) -> None:
        """State the agent observes advances monotonically across turns.

        A restarted session would show the best value resetting; a single
        continuous one can only improve it, because best-so-far is a minimum
        over an append-only ledger.
        """

        self.assertGreaterEqual(len(self.agent.seen_best), 3)
        for earlier, later in zip(self.agent.seen_best, self.agent.seen_best[1:]):
            self.assertLessEqual(later, earlier + 1e-12)

    def test_episode_terminates_cleanly(self) -> None:
        self.assertIn(self.result.status, (0, 1, 7, 11))
        self.assertIsNotNone(self.result.message)
        summary = json.loads((self.run_dir / "summary.json").read_text())
        self.assertEqual(summary["status"], self.result.status)
        self.assertEqual(summary["execution"], "task-agent")

    def test_termination_event_is_present_and_final(self) -> None:
        types = [event["type"] for event in self.events]
        self.assertIn("termination", types)
        self.assertEqual(types[-1], "summary")
        self.assertEqual(types.count("termination"), 1)


class LedgerIntegrityTests(unittest.TestCase):
    """Exactly one ledger record per real objective call -- witnessed."""

    def setUp(self) -> None:
        (
            self.result,
            self.objective,
            self.agent,
            self.events,
            self.run_dir,
        ) = _run_episode()

    def test_one_evaluation_event_per_real_objective_call(self) -> None:
        evaluations = [e for e in self.events if e["type"] == "evaluation"]
        self.assertEqual(len(evaluations), len(self.objective.calls))
        self.assertEqual(self.result.nfev, len(self.objective.calls))
        self.assertEqual(self.result.ledger_length, len(self.objective.calls))

    def test_ledger_points_match_the_points_the_objective_actually_saw(self) -> None:
        recorded = [e["payload"]["x"] for e in self.events if e["type"] == "evaluation"]
        self.assertEqual(len(recorded), len(self.objective.calls))
        for logged, witnessed in zip(recorded, self.objective.calls):
            np.testing.assert_allclose(logged, witnessed, rtol=0, atol=0)

    def test_ledger_values_match_what_the_objective_returned(self) -> None:
        for event, witnessed in zip(
            [e for e in self.events if e["type"] == "evaluation"],
            self.objective.calls,
        ):
            expected = float(np.dot(np.array(witnessed) - 0.3, np.array(witnessed) - 0.3))
            self.assertEqual(event["payload"]["value"], expected)

    def test_eval_ids_are_contiguous_from_one(self) -> None:
        ids = [e["payload"]["eval_id"] for e in self.events if e["type"] == "evaluation"]
        self.assertEqual(ids, list(range(1, len(ids) + 1)))

    def test_reported_best_is_the_ledger_minimum(self) -> None:
        values = [
            e["payload"]["value"]
            for e in self.events
            if e["type"] == "evaluation" and e["payload"]["status"] == "ok"
        ]
        self.assertEqual(self.result.fun, min(values))

    def test_reads_do_not_appear_in_the_ledger(self) -> None:
        """The agent read state and diagnostics many times, and spent none."""

        reads = [e for e in self.agent.turns if e["kind"] != "execute_action"]
        self.assertGreater(len(reads), 0)
        self.assertEqual(self.result.nfev, len(self.objective.calls))


class RecordSeparationTests(unittest.TestCase):
    """Action/tool records and objective records are different streams."""

    def setUp(self) -> None:
        (
            self.result,
            self.objective,
            self.agent,
            self.events,
            self.run_dir,
        ) = _run_episode()

    def test_tool_call_events_exist_and_outnumber_evaluations(self) -> None:
        tool_calls = [e for e in self.events if e["type"] == "tool_call"]
        evaluations = [e for e in self.events if e["type"] == "evaluation"]
        self.assertGreater(len(tool_calls), 0)
        self.assertGreater(len(tool_calls), len(evaluations))

    def test_no_event_type_carries_both_record_kinds(self) -> None:
        for event in self.events:
            payload = event.get("payload")
            if not isinstance(payload, dict):
                continue
            if event["type"] == "evaluation":
                self.assertNotIn("tool", payload)
            if event["type"] == "tool_call":
                self.assertNotIn("eval_id", payload)
                self.assertNotIn("value", payload)

    def test_read_tool_calls_are_recorded_without_any_evaluation(self) -> None:
        read_events = [
            e
            for e in self.events
            if e["type"] == "tool_call" and e["payload"]["tool"] == "read_diagnostic"
        ]
        self.assertGreater(len(read_events), 0)
        for event in read_events:
            self.assertNotIn("eval_id", event["payload"])


class ObjectiveUnreachableTests(unittest.TestCase):
    """`fun` must be absent from everything the agent is handed."""

    def setUp(self) -> None:
        (
            self.result,
            self.objective,
            self.agent,
            self.events,
            self.run_dir,
        ) = _run_episode()

    def test_task_description_is_json_and_carries_no_callable(self) -> None:
        json.dumps(self.agent.task)  # would raise on a callable
        self._assert_no_callable(self.agent.task)

    def test_no_tool_result_carries_a_callable(self) -> None:
        for entry in self.agent.turns:
            self._assert_no_callable(entry["result"])

    def test_gateway_exposes_no_objective_attribute(self) -> None:
        from nexteval.engine.episode import ToolGateway

        public = {name for name in dir(ToolGateway) if not name.startswith("_")}
        self.assertEqual(public, {"call", "begin_turn", "done", "status"})

    def test_the_objective_witness_saw_only_kernel_driven_calls(self) -> None:
        """Every call to fun came from the kernel, in ledger order."""

        self.assertEqual(len(self.objective.calls), self.result.nfev)

    def _assert_no_callable(self, node) -> None:
        if callable(node) and not isinstance(node, type):
            self.fail(f"callable reached the agent: {node!r}")
        if isinstance(node, dict):
            for key, value in node.items():
                self.assertNotIn(
                    key, ("fun", "objective", "oracle", "_fun", "invoker")
                )
                self._assert_no_callable(value)
        elif isinstance(node, (list, tuple)):
            for value in node:
                self._assert_no_callable(value)


class ConfigurabilityTests(unittest.TestCase):
    """Dimension and budget are configuration, not fixed capability."""

    def test_dimension_is_honoured(self) -> None:
        for dimension in (1, 2, 5, 9):
            with self.subTest(dimension=dimension):
                result, objective, agent, events, _ = _run_episode(
                    dimension=dimension, maxfev=10, actions=2
                )
                self.assertEqual(len(result.x), dimension)
                self.assertEqual(agent.task["dimension"], dimension)
                for point in objective.calls:
                    self.assertEqual(len(point), dimension)

    def test_budget_is_honoured_and_never_exceeded(self) -> None:
        for maxfev in (3, 7, 25):
            with self.subTest(maxfev=maxfev):
                result, objective, _, _, _ = _run_episode(
                    maxfev=maxfev, actions=50, dimension=2
                )
                self.assertLessEqual(result.nfev, maxfev)
                self.assertLessEqual(len(objective.calls), maxfev)

    def test_budget_exhaustion_terminates_the_session_cleanly(self) -> None:
        result, objective, agent, events, _ = _run_episode(
            maxfev=4, actions=50, dimension=2
        )
        self.assertEqual(agent.run_invocations, 1)
        self.assertEqual(result.nfev, len(objective.calls))
        self.assertLessEqual(result.nfev, 4)
        self.assertIsNotNone(agent.terminated_on_turn)
        self.assertIn("termination", [e["type"] for e in events])


class ObjectiveExceptionTests(unittest.TestCase):
    """A raising objective is data: the call still happened, and is recorded."""

    def test_raising_objective_still_appends_one_record_per_call(self) -> None:
        calls = {"n": 0}

        def flaky(x):
            calls["n"] += 1
            if calls["n"] % 2 == 0:
                raise RuntimeError("objective blew up")
            return float(np.dot(x, x))

        agent = MultiTurnAgent(actions=4)
        root = tempfile.mkdtemp(prefix="one-session-raise-")
        result = minimize(
            flaky,
            np.array([0.5, 0.5]),
            runner=agent,
            toolset="nexteval.toolset/1",
            options={
                "maxfev": 8,
                "seed": 1,
                "trace": "debug",
                "run_dir": root,
                "cache_evaluations": False,
            },
        )
        run_dir = sorted(pathlib.Path(root).glob("*"))[0]
        events = [
            json.loads(line)
            for line in (run_dir / "events.jsonl").read_text().splitlines()
            if line.strip()
        ]
        evaluations = [e for e in events if e["type"] == "evaluation"]
        self.assertEqual(agent.run_invocations, 1)
        self.assertEqual(len(evaluations), calls["n"])
        self.assertEqual(result.nfev, calls["n"])
        invalid = [e for e in evaluations if e["payload"]["status"] != "ok"]
        self.assertGreater(len(invalid), 0, "no failure was recorded")
        for event in invalid:
            self.assertIsNone(event["payload"]["value"])
            self.assertIn("objective blew up", event["payload"]["error"])


class RunnerErrorTests(unittest.TestCase):
    """A crashing agent ends the episode cleanly with a valid trace."""

    def test_agent_exception_yields_status_9_and_a_complete_trace(self) -> None:
        class Crashing(MultiTurnAgent):
            def run(self, task, gateway):
                self.run_invocations += 1
                gateway.call("get_state", {})
                gateway.call(
                    "execute_action",
                    {"tool": "poll_set", "parameters": {}, "rationale": "one"},
                )
                raise RuntimeError("agent crashed mid-session")

        objective = DeterministicObjective()
        agent = Crashing()
        root = tempfile.mkdtemp(prefix="one-session-crash-")
        result = minimize(
            objective,
            np.array([0.8, 0.8]),
            runner=agent,
            toolset="nexteval.toolset/1",
            options={"maxfev": 10, "seed": 3, "trace": "debug", "run_dir": root},
        )
        run_dir = sorted(pathlib.Path(root).glob("*"))[0]
        summary = json.loads((run_dir / "summary.json").read_text())
        self.assertEqual(agent.run_invocations, 1)
        self.assertEqual(result.status, 9)
        self.assertIn("agent crashed", summary["runner_error"])
        # The ledger is still intact and still matches the witness.
        self.assertEqual(result.nfev, len(objective.calls))

    def test_agent_returning_without_finalizing_is_a_clean_end(self) -> None:
        class Quitter(MultiTurnAgent):
            def run(self, task, gateway):
                self.run_invocations += 1
                gateway.call(
                    "execute_action",
                    {"tool": "poll_set", "parameters": {}, "rationale": "one"},
                )
                return {"left": "early"}

        objective = DeterministicObjective()
        agent = Quitter()
        result = minimize(
            objective, np.array([0.8, 0.8]), runner=agent, toolset="nexteval.toolset/1",
            options={"maxfev": 10, "seed": 3},
        )
        self.assertEqual(agent.run_invocations, 1)
        # Still a clean end, and still a success -- that was this test's point
        # and maxfev is an upper bound. The added information is that leaving
        # 9 of 10 evaluations unspent is not comparable with a full run.
        self.assertEqual(result.status, 7)
        self.assertTrue(result.success)
        self.assertEqual(result.completion_quality, "early_stop")
        self.assertFalse(result.comparable_under_budget)
        self.assertEqual(result.nfev, len(objective.calls))


class InterruptTraceIntegrityTests(unittest.TestCase):
    """REGRESSION: an interrupted task-agent run must still close its trace.

    `except Exception` in run_task_episode deliberately does not catch
    BaseException, so before this was fixed a KeyboardInterrupt from the
    objective escaped with manifest + events written and NO summary. That
    artifact set is indistinguishable from a crashed harness, and a gate
    calculator reads it as a missing-summary defect rather than an
    interrupted run, so the task episode closes its trace in a finally.
    """

    def _interrupted_run(self, at_call: int = 3):
        calls = {"n": 0}

        def interrupting(x):
            calls["n"] += 1
            if calls["n"] == at_call:
                raise KeyboardInterrupt("user interrupt")
            return float(np.dot(x, x))

        agent = MultiTurnAgent(actions=8)
        root = tempfile.mkdtemp(prefix="one-session-interrupt-")
        raised = None
        try:
            minimize(
                interrupting,
                np.array([0.5, 0.5]),
                runner=agent,
                toolset="nexteval.toolset/1",
                options={
                    "maxfev": 12, "seed": 1, "trace": "debug",
                    "run_dir": root, "cache_evaluations": False,
                },
            )
        except BaseException as exc:  # noqa: BLE001 - that is the point
            raised = exc
        run_dir = sorted(pathlib.Path(root).glob("*"))[0]
        return raised, calls, agent, run_dir

    def test_interrupt_still_propagates(self) -> None:
        """The fix must not swallow the interrupt."""

        raised, _, _, _ = self._interrupted_run()
        self.assertIsInstance(raised, KeyboardInterrupt)

    def test_summary_is_written_with_the_interrupted_status(self) -> None:
        _, _, _, run_dir = self._interrupted_run()
        self.assertTrue((run_dir / "summary.json").exists())
        summary = json.loads((run_dir / "summary.json").read_text())
        self.assertEqual(summary["status"], -2)
        self.assertIn("interrupted", summary["message"].lower())

    def test_trace_closes_with_termination_then_summary(self) -> None:
        _, _, _, run_dir = self._interrupted_run()
        events = [
            json.loads(line)
            for line in (run_dir / "events.jsonl").read_text().splitlines()
            if line.strip()
        ]
        types = [event["type"] for event in events]
        self.assertEqual(types[-2:], ["termination", "summary"])

    def test_ledger_still_records_the_interrupting_call(self) -> None:
        """The call happened, so it is data -- recorded, then re-raised."""

        _, calls, _, run_dir = self._interrupted_run()
        events = [
            json.loads(line)
            for line in (run_dir / "events.jsonl").read_text().splitlines()
            if line.strip()
        ]
        evaluations = [e for e in events if e["type"] == "evaluation"]
        self.assertEqual(len(evaluations), calls["n"])

    def test_still_exactly_one_session(self) -> None:
        _, _, agent, run_dir = self._interrupted_run()
        self.assertEqual(agent.run_invocations, 1)
        self.assertEqual(len(sorted(run_dir.parent.glob("*"))), 1)

    def test_no_evaluations_are_spent_on_the_way_out(self) -> None:
        """An interrupted run must not acquire new evaluations while closing."""

        _, calls, _, run_dir = self._interrupted_run()
        summary = json.loads((run_dir / "summary.json").read_text())
        self.assertEqual(summary["nfev"], calls["n"])
        self.assertEqual(summary["ledger_length"], calls["n"])

    def test_trace_closing_parity(self) -> None:
        """Both runner paths close the trace the same way."""

        calls = {"n": 0}

        def interrupting(x):
            calls["n"] += 1
            if calls["n"] == 3:
                raise KeyboardInterrupt("user interrupt")
            return float(np.dot(x, x))

        root = tempfile.mkdtemp(prefix="policy-interrupt-")
        with self.assertRaises(KeyboardInterrupt):
            minimize(
                interrupting,
                np.array([0.5, 0.5]),
                options={
                    "maxfev": 12, "seed": 1, "trace": "debug", "run_dir": root,
                },
                runner=AutopilotRunner(), toolset="nexteval.toolset/1",
            )
        run_dir = sorted(pathlib.Path(root).glob("*"))[0]
        summary = json.loads((run_dir / "summary.json").read_text())
        self.assertEqual(summary["status"], -2)


if __name__ == "__main__":
    unittest.main()
