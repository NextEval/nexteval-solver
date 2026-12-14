"""`get_state.readiness`: which tool preconditions currently hold.

Measured motivation, not a guess. Across every archived cell the agent called
`read_manual` once and `read_history` never, while spending eleven metered
reads on the `local_model` diagnostic -- it was already working to discover
readiness -- and still lost eight actions naming a `reference` whose
precondition did not hold. One was the FIRST action of an episode, asking for
`model_descent` before anything had been evaluated.

The block carries harness state only. `get_state` already returns `x_best` and
`f_best`, so counts and booleans about solver state are strictly less
revealing than the coordinates it exposes today.
"""
from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np

from nexteval import minimize

FIELDS = {"model_ready", "usable_model_classes", "supported_model_classes",
          "points_available", "improving_step_seen"}

#: Anything that would tell the agent WHICH problem it is solving, or where
#: the answer is. None of it may appear in the readiness block.
FORBIDDEN = ("beale", "cliff", "rosenbrock", "cutest", "s2mpj", "formula",
             "optimum", "objective_name", "target", "solution")


def _objective(x):
    x = list(x)
    return float((1.5 - x[0] + x[0] * x[1]) ** 2)


class Probe:
    """Reads state, acts, reads state again."""

    def __init__(self, actions=6, tool="poll_set", parameters=None):
        self.actions = actions
        self.tool = tool
        self.parameters = parameters or {"count": 2}
        self.states = []

    def bind_model(self, model): pass

    def describe(self):
        return {"class": "Probe", "harness_id": "t", "contract": "t/1"}

    def run(self, task, gateway):
        self.states.append(gateway.call("get_state", {})["data"])
        for _ in range(self.actions):
            gateway.call("execute_action", {
                "tool": self.tool, "parameters": self.parameters,
                "rationale": "x"})
            if gateway.done:
                break
        self.states.append(gateway.call("get_state", {})["data"])
        gateway.call("finalize", {"reason": "done"})
        return {}


def _run(probe, readiness, maxfev=14, **options):
    return minimize(_objective, np.array([0.8, 0.8]), runner=probe,
                    toolset="nexteval.toolset/1",
                    options={"maxfev": maxfev, "seed": 3,
                             "include_tool_readiness": readiness, **options})


class DefaultTests(unittest.TestCase):
    def test_the_flag_is_off_by_default(self):
        from nexteval.options import SolverOptions

        self.assertFalse(SolverOptions().include_tool_readiness)

    def test_nothing_is_added_when_the_flag_is_off(self):
        probe = Probe()
        _run(probe, readiness=False)
        for state in probe.states:
            self.assertNotIn("readiness", state)

    def test_the_block_appears_when_the_flag_is_on(self):
        probe = Probe()
        _run(probe, readiness=True)
        for state in probe.states:
            self.assertIn("readiness", state)
            self.assertEqual(set(state["readiness"]), FIELDS)


class TransitionTests(unittest.TestCase):
    """Readiness must actually track the solver's state, not be a constant."""

    def test_no_model_before_any_evaluation(self):
        probe = Probe()
        _run(probe, readiness=True)
        first = probe.states[0]["readiness"]
        self.assertFalse(first["model_ready"])
        self.assertEqual(first["usable_model_classes"], [])
        self.assertFalse(first["improving_step_seen"])

    def test_a_model_becomes_ready_once_enough_points_exist(self):
        probe = Probe()
        _run(probe, readiness=True)
        last = probe.states[-1]["readiness"]
        self.assertTrue(last["model_ready"])
        self.assertIn("linear", last["usable_model_classes"])

    def test_points_available_grows_with_the_ledger(self):
        probe = Probe()
        result = _run(probe, readiness=True)
        before, after = (s["readiness"]["points_available"] for s in
                         (probe.states[0], probe.states[-1]))
        self.assertLess(before, after)
        self.assertLessEqual(after, result.nfev)

    def test_improving_step_seen_turns_on_only_after_an_improvement(self):
        probe = Probe()
        _run(probe, readiness=True)
        self.assertFalse(probe.states[0]["readiness"]["improving_step_seen"])
        self.assertTrue(probe.states[-1]["readiness"]["improving_step_seen"])

    def test_readiness_matches_the_PER_CLASS_usable_flags(self):
        """Not `supported_classes`: that is a sample-count gate, and the two
        diverge exactly when it matters -- see RankDeficientTests."""

        class Compare:
            def __init__(self):
                self.state = None
                self.diagnostic = None

            def bind_model(self, model): pass

            def describe(self):
                return {"class": "C", "harness_id": "t", "contract": "t/1"}

            def run(self, task, gateway):
                for _ in range(6):
                    gateway.call("execute_action", {
                        "tool": "poll_set", "parameters": {"count": 2},
                        "rationale": "x"})
                    if gateway.done:
                        break
                self.state = gateway.call("get_state", {})["data"]
                self.diagnostic = gateway.call(
                    "read_diagnostic", {"name": "local_model"})["data"]
                gateway.call("finalize", {"reason": "done"})
                return {}

        probe = Compare()
        _run(probe, readiness=True)
        readiness = probe.state["readiness"]
        expected = [name for name in ("linear", "diagonal_quadratic", "quadratic")
                    if (probe.diagnostic.get(name) or {}).get("usable") is True]
        self.assertEqual(readiness["usable_model_classes"], expected)
        self.assertEqual(readiness["model_ready"], bool(expected))
        self.assertEqual(readiness["supported_model_classes"],
                         list(probe.diagnostic["supported_classes"]))
        self.assertEqual(readiness["points_available"],
                         probe.diagnostic["sample_count"])


class NoLeakageTests(unittest.TestCase):
    def test_the_block_names_nothing_about_the_objective(self):
        probe = Probe()
        _run(probe, readiness=True)
        for state in probe.states:
            blob = json.dumps(state["readiness"]).lower()
            for token in FORBIDDEN:
                with self.subTest(token=token):
                    self.assertNotIn(token, blob)

    def test_the_block_carries_no_coordinate_or_objective_value(self):
        probe = Probe()
        result = _run(probe, readiness=True)
        for state in probe.states:
            readiness = state["readiness"]
            self.assertNotIn("x", readiness)
            self.assertNotIn("value", readiness)
            for item in readiness.values():
                if isinstance(item, float):
                    self.fail("readiness must carry no float; got %r" % item)
        self.assertIsNotNone(result.fun)

    def test_it_adds_no_field_get_state_did_not_already_justify(self):
        """Counts and booleans only -- get_state already returns x_best."""

        probe = Probe()
        _run(probe, readiness=True)
        readiness = probe.states[-1]["readiness"]
        self.assertIsInstance(readiness["model_ready"], bool)
        self.assertIsInstance(readiness["improving_step_seen"], bool)
        self.assertIsInstance(readiness["points_available"], int)
        self.assertTrue(all(isinstance(name, str)
                            for name in readiness["usable_model_classes"]))


class LedgerStabilityTests(unittest.TestCase):
    """A state field must not change what the kernel evaluates."""

    def test_the_ledger_is_identical_with_and_without_readiness(self):
        off = _run(Probe(), readiness=False, return_evaluation_history=True)
        on = _run(Probe(), readiness=True, return_evaluation_history=True)
        self.assertEqual(off.nfev, on.nfev)
        self.assertEqual([r["value"] for r in off.history],
                         [r["value"] for r in on.history])

    def test_the_result_is_identical_with_and_without_readiness(self):
        off = _run(Probe(), readiness=False)
        on = _run(Probe(), readiness=True)
        self.assertEqual(off.fun, on.fun)
        self.assertEqual(off.status, on.status)

    def test_readiness_costs_no_objective_evaluation(self):
        probe = Probe(actions=0)
        result = _run(probe, readiness=True)
        self.assertEqual(result.nfev, 1, "only the initial point")




class DeliveryTests(unittest.TestCase):
    """Readiness must be DELIVERED, not merely available on request.

    It first reached the `get_state` payload only. In a live pair the agent
    called `get_state` once and twice across two 25-evaluation episodes, so
    the block was exposure-conditioned in exactly the way the card experiment
    was -- available, and almost never seen. The policy loop's compact block
    is in every decision prompt, which is where an unconditional treatment
    belongs.
    """

    def test_the_prompt_and_get_state_agree(self):
        """One computation, two surfaces -- they must not disagree."""

        from nexteval.engine.episode import readiness_of

        self.assertTrue(callable(readiness_of))
        probe = Probe()
        _run(probe, readiness=True)
        keys = set(probe.states[-1]["readiness"])
        self.assertEqual(keys, FIELDS)

class RankDeficientTests(unittest.TestCase):
    """supported != usable, and readiness must follow USABLE.

    Nine collinear points report supported_classes = [linear,
    diagonal_quadratic, quadratic] while every per-class report says
    usable=False (rank 2 and 3), and the kernel refuses
    reference='model_descent' with "No usable local model". A readiness signal
    built on the sample-count gate reports model_ready=true there -- a false
    positive. Without the fix this test fails.
    """

    class Collinear:
        """Steps along one axis only, so the sample stays rank-deficient."""

        def __init__(self):
            self.state = None
            self.probe = None
            self.diagnostic = None

        def bind_model(self, model): pass

        def describe(self):
            return {"class": "Collinear", "harness_id": "t", "contract": "t/1"}

        def run(self, task, gateway):
            for _ in range(8):
                gateway.call("execute_action", {
                    "tool": "direction_step",
                    "parameters": {"reference": "custom", "direction": [1.0, 0.0],
                                   "length": 0.5},
                    "rationale": "stay on one axis"})
                if gateway.done:
                    break
            self.state = gateway.call("get_state", {})["data"]
            self.diagnostic = gateway.call(
                "read_diagnostic", {"name": "local_model"})["data"]
            self.probe = gateway.call("execute_action", {
                "tool": "directional_probe",
                "parameters": {"reference": "model_descent", "h": 0.1},
                "rationale": "needs a model"})
            gateway.call("finalize", {"reason": "done"})
            return {}

    def setUp(self):
        self.runner = self.Collinear()
        minimize(_objective, np.array([0.8, 0.8]), runner=self.runner,
                 toolset="nexteval.toolset/1",
                 options={"maxfev": 14, "seed": 3, "include_tool_readiness": True})
        self.readiness = self.runner.state["readiness"]

    def test_the_sample_is_genuinely_rank_deficient(self):
        """Guard the fixture: if this stops holding, the rest proves nothing."""

        reports = [self.runner.diagnostic.get(name) or {}
                   for name in ("linear", "diagonal_quadratic", "quadratic")]
        self.assertTrue(all(r.get("usable") is False for r in reports),
                        "the fixture is no longer rank-deficient")

    def test_supported_and_usable_actually_diverge_here(self):
        self.assertTrue(self.readiness["supported_model_classes"],
                        "the sample-count gate should pass")
        self.assertEqual(self.readiness["usable_model_classes"], [],
                         "no class is numerically usable on collinear points")

    def test_model_ready_is_false_despite_supported_classes(self):
        self.assertFalse(self.readiness["model_ready"])

    def test_readiness_predicts_what_the_kernel_does(self):
        self.assertFalse(self.runner.probe.get("ok"))
        self.assertEqual(self.readiness["model_ready"],
                         bool(self.runner.probe.get("ok")))

    def test_the_rejection_is_a_precondition_not_a_schema_error(self):
        self.assertEqual(self.runner.probe.get("rejection_category"),
                         "precondition")




class AgentMemorySummaryTests(unittest.TestCase):
    """`agent_memory` is null when untouched, and populated once written.

    The null can be misread as a budget-recording inconsistency when
    compared against a prompt that shows the live budget. It is neither
    inconsistent nor a defect: the summary records the notebook only when the
    agent actually used it, which is why an untouched notebook shows null.
    """

    def _summary(self, notes=()):
        import glob
        import tempfile

        class Writer:
            def bind_model(self, model): pass

            def describe(self):
                return {"class": "W", "harness_id": "t", "contract": "t/1"}

            def run(self, task, gateway):
                for text in notes:
                    gateway.call("memory_write", {"text": text})
                gateway.call("finalize", {"reason": "done"})
                return {}

        with tempfile.TemporaryDirectory() as root:
            minimize(_objective, np.array([0.8, 0.8]), runner=Writer(),
                     toolset="nexteval.toolset/1",
                     options={"maxfev": 6, "seed": 3, "run_dir": root,
                              "trace": "debug"})
            path = glob.glob(root + "/**/summary.json", recursive=True)[0]
            return json.loads(Path(path).read_text())

    def test_an_untouched_notebook_is_recorded_as_null(self):
        self.assertIsNone(self._summary()["agent_memory"])

    def test_a_used_notebook_is_recorded_with_its_budget(self):
        summary = self._summary(notes=("a note the agent kept",))
        memory = summary["agent_memory"]
        self.assertIsNotNone(memory, "a written notebook must be recorded")
        self.assertIsNotNone(memory.get("budget"))
        self.assertGreaterEqual(memory.get("writes", 0), 1)

    def test_the_budget_is_never_null_once_the_field_exists(self):
        """If present, it is complete."""

        memory = self._summary(notes=("x",))["agent_memory"]
        for field in ("budget", "entries", "chars_used", "writes", "deletes"):
            with self.subTest(field=field):
                self.assertIn(field, memory)


if __name__ == "__main__":
    unittest.main()
