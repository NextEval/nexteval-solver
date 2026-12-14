"""A premature or degraded finalize must never report success.

Built from an observed live episode, not an imagined one (a transformed test
function, native task-agent mode):

    status                 7
    success                True
    message                Agent finalized the episode.
    nfev                   13          (of a 25 evaluation ceiling)
    invalid_action_count   50
    raw_schema_issue_count 47
    runner_error           None
    finalize_reason        "... all my sampling actions are being rejected
                            with parameter type errors ... I cannot continue
                            productively."

Every field said the run was fine except the ones nobody was checking. The
experiment row recorded error=None and the cell was nearly accepted as an
equal-budget measurement of a variant.
"""
from __future__ import annotations

import json
import unittest

import numpy as np

from nexteval import NativeToolRunner, minimize
from nexteval.engine.solver import STATUS_MESSAGES


class Objective:
    def __init__(self):
        self.calls = []

    def __call__(self, x):
        x = list(x)
        self.calls.append(tuple(x))
        return float((1.5 - x[0] + x[0] * x[1]) ** 2)


class Runner:
    """Minimal agent surface: a scripted sequence of gateway calls."""

    def __init__(self, script):
        self.script = script

    def bind_model(self, model):
        self.model = model

    def describe(self):
        return {"class": "ScriptedRunner", "harness_id": "test", "contract": "test/1"}

    def run(self, task, gateway):
        for name, arguments in self.script:
            gateway.call(name, arguments)
            if gateway.done:
                break
        return {"scripted": True}


def _run(script, *, maxfev=25, seed=3, coercion="strict"):
    """Pinned to STRICT on purpose.

    BAD_ACT below is a numeric string, which the default (lossless) now repairs.
    These tests are about the REJECTION machinery -- categories, degraded
    classification, comparability -- so they ask for the mode in which that
    shape is a rejection, rather than silently becoming tests of the repair.
    """

    objective = Objective()
    result = minimize(objective, np.array([0.8, 0.8]), runner=Runner(script),
                      toolset="nexteval.toolset/1",
                      options={"maxfev": maxfev, "seed": seed,
                               "param_coercion": coercion})
    return result, objective


ACT = ("execute_action", {"tool": "poll_set", "parameters": {"count": 1},
                          "rationale": "sample"})
#: The exact failure shape: a numeric argument arriving as a string. The
#: provider emits it, the schema is closed, strict validation refuses.
BAD_ACT = ("execute_action", {"tool": "poll_set", "parameters": {"count": "1"},
                              "rationale": "sample"})
FINALIZE = ("finalize", {"reason": "stopping"})


class EarlyFinalizeTests(unittest.TestCase):
    """An early stop stays legitimate; it is simply not comparable."""

    def test_finalizing_with_budget_left_is_still_a_success(self):
        """maxfev is an UPPER BOUND. Stopping early is allowed."""

        result, _ = _run([ACT, FINALIZE], maxfev=25)
        self.assertEqual(result.status, 7)
        self.assertTrue(result.success)

    def test_but_it_is_marked_not_comparable(self):
        result, _ = _run([ACT, FINALIZE], maxfev=25)
        self.assertEqual(result.completion_quality, "early_stop")
        self.assertFalse(result.comparable_under_budget)

    def test_a_full_budget_run_is_comparable(self):
        result, _ = _run([ACT] * 40, maxfev=3)
        self.assertEqual(result.completion_quality, "complete")
        self.assertTrue(result.comparable_under_budget)

    def test_the_status_says_what_happened(self):
        self.assertEqual(STATUS_MESSAGES[11],
                         "Agent finalized after a degraded tool protocol.")

    def test_no_status_code_is_missing_a_message(self):
        """A status without a message is a KeyError in conclude() and trace."""

        for status in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, -1, -2):
            with self.subTest(status=status):
                self.assertIsInstance(STATUS_MESSAGES[status], str)

    def test_the_withdrawn_status_is_gone(self):
        self.assertNotIn(10, STATUS_MESSAGES)

    def test_exhausting_the_budget_is_status_1_and_untouched(self):
        """The classification must not disturb the normal end of a run.

        Spending the whole budget terminates at status 1 before `finalize` is
        ever reachable, so a finalize necessarily leaves evaluations unspent.
        Note that status 1 was ALREADY not a success: `success` here means
        "reached a satisfying stopping condition", not "ran correctly", so
        putting a premature finalize alongside it is consistent with the
        existing convention rather than a new one.
        """

        result, _ = _run([ACT] * 40 + [FINALIZE], maxfev=3)
        self.assertEqual(result.status, 1)
        self.assertEqual(result.nfev, 3)

    def test_evaluations_remaining_is_reported(self):
        result, _ = _run([ACT, FINALIZE], maxfev=25)
        self.assertGreater(result.nfev, 0)
        self.assertLess(result.nfev, 25)


class DegradedProtocolTests(unittest.TestCase):
    """The observed cell: most action attempts rejected, then finalize."""

    def test_mostly_rejected_actions_classify_as_degraded(self):
        """The one case that is NOT a legitimate stop: it could not continue."""

        result, _ = _run([BAD_ACT] * 12 + [ACT] + [FINALIZE], maxfev=25)
        self.assertEqual(result.status, 11)
        self.assertFalse(result.success)
        self.assertEqual(result.completion_quality, "degraded_protocol")
        self.assertFalse(result.comparable_under_budget)

    def test_degraded_outranks_an_early_stop(self):
        """Both conditions hold in the observed cell; the cause is the story."""

        result, _ = _run([BAD_ACT] * 12 + [ACT] + [FINALIZE], maxfev=25)
        self.assertEqual(result.status, 11)

    def test_a_degraded_run_that_spent_the_budget_is_still_degraded(self):
        result, _ = _run([BAD_ACT] * 20 + [ACT] * 10, maxfev=3)
        self.assertEqual(result.completion_quality, "degraded_protocol")
        self.assertFalse(result.comparable_under_budget)

    def test_the_invalid_actions_are_counted(self):
        result, _ = _run([BAD_ACT] * 12 + [ACT] + [FINALIZE], maxfev=25)
        self.assertGreaterEqual(result.invalid_action_count, 12)
        self.assertGreaterEqual(result.raw_schema_issue_count, 12)

    def test_a_few_rejections_do_not_change_a_run_that_finishes(self):
        """One bad call among many good ones is not a degraded protocol."""

        result, _ = _run([BAD_ACT] + [ACT] * 40 + [FINALIZE], maxfev=3)
        self.assertEqual(result.status, 1)
        self.assertEqual(result.invalid_action_count, 1)


class LosslessCoercionTests(unittest.TestCase):
    """The repair path exists; these pin that it repairs the observed shape."""

    def test_strict_rejects_a_numeric_string(self):
        result, _ = _run([BAD_ACT, FINALIZE], maxfev=25)
        self.assertGreaterEqual(result.invalid_action_count, 1)

    def test_lossless_executes_it_and_still_counts_the_violation(self):
        objective = Objective()
        result = minimize(
            objective, np.array([0.8, 0.8]), runner=Runner([BAD_ACT, FINALIZE]),
            toolset="nexteval.toolset/1",
            options={"maxfev": 25, "seed": 3, "param_coercion": "lossless"},
        )
        self.assertEqual(result.invalid_action_count, 0,
                         "lossless should have repaired the numeric string")
        self.assertGreaterEqual(result.raw_schema_issue_count, 1,
                                "a repaired call is still a contract violation")

    def test_lossless_is_now_the_default(self):
        """The default repairs this shape; strict still rejects it."""

        from nexteval.options import SolverOptions

        self.assertEqual(SolverOptions().param_coercion, "lossless")
        strict, _ = _run([BAD_ACT, FINALIZE], maxfev=25, coercion="strict")
        self.assertGreaterEqual(strict.invalid_action_count, 1)
        lossless, _ = _run([BAD_ACT, FINALIZE], maxfev=25, coercion="lossless")
        self.assertEqual(lossless.invalid_action_count, 0)




class UnknownToolFeedbackTests(unittest.TestCase):
    """An unrecognised tool name must say so, and say what is valid.

    `submit_action` belongs to the ToolAgentPolicy native session. Called on
    the task-agent surface it fell through to the read handler and returned
    "unknown read kind ''" -- charged against the budget, but saying nothing
    about the actual mistake. A scripted agent got that answer 201 times in a
    row, consumed the whole decision ceiling, and finished with one
    evaluation.
    """

    def _call(self, name, arguments=None):
        captured = {}

        class Probe:
            def bind_model(self, model): pass

            def describe(self):
                return {"class": "Probe", "harness_id": "t", "contract": "t/1"}

            def run(self, task, gateway):
                captured["result"] = gateway.call(name, arguments or {})
                gateway.call("finalize", {"reason": "done"})
                return {}

        objective = Objective()
        minimize(objective, np.array([0.8, 0.8]), runner=Probe(),
                 toolset="nexteval.toolset/1", options={"maxfev": 10, "seed": 3})
        return captured.get("result") or {}

    def test_a_tool_from_the_other_surface_is_named(self):
        result = self._call("submit_action", {"tool": "poll_set"})
        self.assertFalse(result["ok"])
        self.assertIn("submit_action", result["error"])
        self.assertIn("Unknown tool", result["error"])

    def test_the_valid_tools_are_listed(self):
        result = self._call("submit_action")
        self.assertIn("execute_action", result["error"])
        self.assertIn("execute_action", result["known_tools"])

    def test_a_plainly_unknown_name_gets_the_same_answer(self):
        """Two routes reach this; to the agent they are one mistake."""

        result = self._call("bogus_tool")
        self.assertFalse(result["ok"])
        self.assertIn("bogus_tool", result["error"])
        self.assertIn("Unknown tool", result["error"])

    def test_the_old_confusing_message_is_gone(self):
        for name in ("submit_action", "bogus_tool"):
            with self.subTest(tool=name):
                self.assertNotIn("unknown read kind", self._call(name)["error"])

    def test_a_real_tool_still_works(self):
        result = self._call("get_state")
        self.assertTrue(result.get("ok", True))
        self.assertNotIn("Unknown tool", json.dumps(result))


class EmptyEpisodeTests(unittest.TestCase):
    """A finalize that no decision preceded is not "the agent finalized".

    ``run_task_episode`` fails closed at status 12 when a runner RETURNS
    without finalizing. A runner that CALLS finalize on the model's behalf
    would reach conclude() with status 7 and therefore success=True. Without the
    fix, a client that emits no native tool calls gives:

        status 7, success True, nfev 1, tool_calls 0, runner_error None

    Every runner-issued finalize is a protocol failure rather than a choice
    -- the model never issued a tool call, truncation recovery gave up, or
    the runner hit its own model-call ceiling -- so the discriminator the
    status-12 guard already uses now applies wherever the finalize came from.
    """

    def test_finalizing_without_ever_acting_is_not_a_success(self):
        result, objective = _run([FINALIZE], maxfev=25)
        self.assertEqual(result.status, 12)
        self.assertFalse(result.success)
        self.assertFalse(result.comparable_under_budget)
        self.assertEqual(result.tool_calls, 0, "no decision was settled")
        self.assertEqual(len(objective.calls), result.nfev)

    def test_reading_without_acting_is_still_an_empty_episode(self):
        """Reads cost no evaluation and settle no decision."""

        result, _ = _run([("get_state", {}), ("get_situation", {}), FINALIZE],
                         maxfev=25)
        self.assertEqual(result.status, 12)
        self.assertFalse(result.success)

    def test_one_settled_decision_is_enough_to_stay_a_legitimate_stop(self):
        """The boundary: acting once and stopping is still status 7."""

        result, _ = _run([ACT, FINALIZE], maxfev=25)
        self.assertEqual(result.status, 7)
        self.assertTrue(result.success)

    def test_the_message_names_what_happened(self):
        result, _ = _run([FINALIZE], maxfev=25)
        self.assertEqual(result.message, STATUS_MESSAGES[12])
        self.assertIn("without making a decision", result.message)

    def test_status_12_is_not_comparable(self):
        from nexteval.engine.episode import DFOTaskEnvironment

        self.assertNotIn(12, DFOTaskEnvironment.COMPARABLE_STATUSES)

    def test_an_empty_episode_is_not_a_finalize_success(self):
        """The counting rule itself, isolated from how the run ends.

        An agent that acted not once reaches conclude() with a zero count and
        is not classified as status 7 / success -- the misreport this class
        exists to stop.
        """

        from nexteval.engine.episode import DFOTaskEnvironment
        from nexteval.options import SolverOptions

        environment = DFOTaskEnvironment(
            Objective(), np.array([0.8, 0.8]), (),
            options=SolverOptions.from_mapping({"maxfev": 12, "seed": 3}),
            registry=None, text_model=None, toolset_source="nexteval.toolset/1",
        )
        environment.initialize()
        self.assertEqual(environment.decisions_settled(), 0)
        self.assertEqual(environment._classify_finalize(7)[0], 12)
        environment._counters.record_source("task-agent")
        self.assertEqual(environment.decisions_settled(), 1)
        self.assertEqual(environment._classify_finalize(7)[0], 7)

    def test_a_model_that_never_calls_a_tool_fails_closed(self):
        """End to end through NativeToolRunner, the real route to this bug.

        A client that cannot emit native tool calls (wrong protocol, no
        tool-calling support, a misconfigured deployment) makes the runner
        stop with "model-no-tool-progress". That is a runner protocol
        failure, not an agent-authored finalize or a successful measurement.
        """

        objective = Objective()
        # The runner alone, as supplied: no fallback completes the run.
        result = minimize(
            objective, np.array([0.8, 0.8]), runner=NativeToolRunner(),
            options={"maxfev": 30, "seed": 1, "toolset": "nexteval.toolset/1",
                     "model": {"provider": "fake", "replies": ["no tools here"] * 8}},
        )
        self.assertEqual(result.status, 9)
        self.assertFalse(result.success)
        self.assertEqual(result.tool_calls, 0)
        self.assertEqual(result.runner_report["stop"], "model-no-tool-progress")
        self.assertEqual(result.runner_report["tool_calls_made"], 0)
        self.assertEqual(result.runner_report["stopped"],
                         "model stopped calling tools")


class ComparabilityGateTests(unittest.TestCase):
    """`comparable_under_budget` must mean budget-complete AND cleanly ended.

    The first version tested `completion_quality == "complete" and status
    != 11`. Spending the budget says nothing about how the episode ENDED, so
    a wall-time kill or a runner/provider error that landed after the last
    evaluation would have been reported as comparable.
    """

    def test_the_allowed_terminations_are_an_explicit_set(self):
        from nexteval.engine.episode import DFOTaskEnvironment

        allowed = DFOTaskEnvironment.COMPARABLE_STATUSES
        for status in (0, 1, 2, 3, 5, 7):
            with self.subTest(status=status):
                self.assertIn(status, allowed)

    def test_wall_time_runner_error_and_degraded_are_excluded(self):
        from nexteval.engine.episode import DFOTaskEnvironment

        allowed = DFOTaskEnvironment.COMPARABLE_STATUSES
        for status, why in ((8, "wall-time"), (9, "runner error"),
                            (11, "degraded protocol")):
            with self.subTest(status=status, why=why):
                self.assertNotIn(status, allowed)

    def test_a_clean_full_budget_run_is_comparable(self):
        result, _ = _run([ACT] * 40, maxfev=3)
        self.assertEqual(result.status, 1)
        self.assertEqual(result.completion_quality, "complete")
        self.assertTrue(result.comparable_under_budget)

    def test_a_legitimate_early_stop_is_not_comparable_but_is_a_success(self):
        result, _ = _run([ACT, FINALIZE], maxfev=25)
        self.assertEqual(result.status, 7)
        self.assertTrue(result.success)
        self.assertFalse(result.comparable_under_budget)

    def test_a_degraded_run_at_full_budget_is_not_comparable(self):
        """Status 1, budget spent, but the protocol broke down."""

        result, _ = _run([BAD_ACT] * 20 + [ACT] * 10, maxfev=3)
        self.assertEqual(result.status, 1)
        self.assertEqual(result.completion_quality, "degraded_protocol")
        self.assertFalse(result.comparable_under_budget)

    def test_a_runner_error_after_the_full_budget_is_not_comparable(self):
        class Exploding:
            def bind_model(self, model): pass

            def describe(self):
                return {"class": "X", "harness_id": "t", "contract": "t/1"}

            def run(self, task, gateway):
                for _ in range(40):
                    gateway.call(*ACT)
                    if gateway.done:
                        break
                raise RuntimeError("provider transport died after the budget")

        objective = Objective()
        result = minimize(objective, np.array([0.8, 0.8]), runner=Exploding(),
                          toolset="nexteval.toolset/1", options={"maxfev": 3, "seed": 3})
        self.assertEqual(result.nfev, 3)
        self.assertEqual(result.completion_quality, "complete")
        self.assertFalse(result.comparable_under_budget,
                         "a run whose runner died is not a clean termination")

    def test_a_wall_time_termination_is_not_comparable(self):
        """Status 8 must be excluded even if it lands after the last eval."""

        import time

        class Slow:
            def bind_model(self, model): pass

            def describe(self):
                return {"class": "S", "harness_id": "t", "contract": "t/1"}

            def run(self, task, gateway):
                for _ in range(40):
                    gateway.call(*ACT)
                    time.sleep(0.02)
                    if gateway.done:
                        break
                return {}

        objective = Objective()
        result = minimize(objective, np.array([0.8, 0.8]), runner=Slow(),
                          toolset="nexteval.toolset/1",
                          options={"maxfev": 25, "seed": 3,
                                   "wall_time_limit_s": 0.05})
        self.assertEqual(result.status, 8)
        self.assertFalse(result.comparable_under_budget)


if __name__ == "__main__":
    unittest.main()
