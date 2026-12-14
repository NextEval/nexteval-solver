"""Acceptance for the task agent: isolation, ledger, budget, lifecycle.

Runs entirely offline with a deterministic scripted model, so every invariant
below is checked without a provider, a token, or a network call. That is the
point: these are protocol and safety properties, and they must be verifiable
without spending anything.

The task agent runs as minimize(..., runner=NativeToolRunner-like).

The three objectives are IDENTITY-HIDDEN: they are closures with no name, no
docstring and no attribute that reveals which function they are, so a leak
would have to come from the harness rather than from the fixture being sloppy.
"""
from __future__ import annotations

import json
import math
import tempfile
import unittest

import numpy as np

from nexteval import minimize


# --------------------------------------------------------------- objectives
def _valley():
    """Curved valley (Rosenbrock-like). Sentinel-tagged, identity hidden."""
    def f(x):
        return float((1.0 - x[0]) ** 2 + 100.0 * (x[1] - x[0] ** 2) ** 2)
    f.__doc__ = SENTINELS["valley"]          # only a leak would surface this
    f.__qualname__ = SENTINELS["valley"]
    return f, np.array([-1.2, 1.0]), SENTINELS["valley"]


def _ill_conditioned():
    """Quadratic, condition number 1e4. Sentinel-tagged, identity hidden."""
    scale = np.array([1.0, 1e4])
    def f(x):
        return float(np.sum(scale * np.asarray(x) ** 2))
    f.__doc__ = SENTINELS["ill_conditioned"]
    f.__qualname__ = SENTINELS["ill_conditioned"]
    return f, np.array([1.0, 1.0]), SENTINELS["ill_conditioned"]


def _nonconvex():
    """Multi-modal, non-degenerate. Sentinel-tagged, identity hidden."""
    def f(x):
        a, b = float(x[0]), float(x[1])
        return float(a * a + b * b + 3.0 * math.sin(2.0 * a) * math.cos(2.0 * b))
    f.__doc__ = SENTINELS["nonconvex"]
    f.__qualname__ = SENTINELS["nonconvex"]
    return f, np.array([0.7, -0.9]), SENTINELS["nonconvex"]


PROBLEMS = (_valley, _ill_conditioned, _nonconvex)
SEEDS = (20260827, 20260828, 20260829)

#: Identity leakage is detected with a SENTINEL, not with English words.
#:
#: The first version searched for "ill-conditioned" and fired on the
#: `model_step` manual, which legitimately says "raise it when the sample is
#: underdetermined or ill-conditioned". That is tool documentation, not a
#: problem identity, and a check that cannot tell them apart is useless. Each
#: objective now carries a sentinel that cannot occur naturally; if the harness
#: leaks which problem this is, the sentinel appears.
SENTINELS = {
    "valley": "NEXTEVAL-PROBE-ALPHA-8f21",
    "ill_conditioned": "NEXTEVAL-PROBE-BETA-3c07",
    "nonconvex": "NEXTEVAL-PROBE-GAMMA-d94b",
}

#: These are literal and unambiguous: a credential, a host path, or a live
#: Python object. None of them has an innocent reading in agent-facing text.
FORBIDDEN_LITERALS = (
    "ANTHROPIC_", "sk-ant", "Bearer ",
    "/root/", "/home/", "site-packages",
    "<function", "<bound method", "__main__.", "0x7f",
)


class CountingObjective:
    """Wraps a hidden objective and records the ground truth call sequence."""

    def __init__(self, fn):
        self._fn = fn
        self.calls: list[tuple[float, ...]] = []
        self.values: list[float] = []

    def __call__(self, x):
        point = tuple(round(float(v), 12) for v in np.asarray(x).ravel())
        value = float(self._fn(np.asarray(x, dtype=float)))
        self.calls.append(point)
        self.values.append(value)
        return value


#: Real catalog proposal tools. `propose_points` does not exist; scripting it
#: produced only structured "unknown proposal tool" errors and zero evaluations,
#: which would have made every ledger assertion vacuously true.
REAL_ACTIONS = (
    {"tool": "poll_set", "parameters": {"basis": "coordinate", "count": 2,
                                        "length": 0.5}},
    {"tool": "design_batch", "parameters": {"design": "lhs", "count": 2,
                                            "scale": 1.0}},
    {"tool": "stochastic_probe", "parameters": {"distribution": "gaussian",
                                                "count": 2, "scale": 0.5}},
)


def visible_text(run_dir) -> str:
    """Every string the agent could have seen, from the RECORDED TRACE.

    The first version read `result.history` and filtered on an event `type`
    key. That was wrong twice over: `history` is the EVALUATION LEDGER
    (eval_id / x / value / source_tool), not the trace, and it has no `type`
    field — so the filter matched nothing and every leak assertion passed
    against an empty string. A vacuous safety check is worse than none,
    because it reports green.

    The trace is `run_dir/events.jsonl`. This reads all of it: if an identity,
    a credential or a live object can reach the agent, it is in there.
    """

    import pathlib

    root = pathlib.Path(run_dir)
    chunks: list[str] = []
    for events in root.rglob("events.jsonl"):
        chunks.append(events.read_text(errors="replace"))
    for manifest in root.rglob("manifest.json"):
        chunks.append(manifest.read_text(errors="replace"))
    if not chunks:
        raise AssertionError(f"no trace found under {root}; the check would be vacuous")
    return "\n".join(chunks)


def assert_ledger_matches_calls(result, objective, testcase):
    """The ledger must be a mechanical record of the real call sequence."""

    ledger = list(result.history or [])
    testcase.assertEqual(
        len(ledger), len(objective.calls),
        "ledger length disagrees with the real number of fun calls")
    testcase.assertEqual(result.nfev, len(objective.calls),
                         "reported nfev disagrees with the real call count")
    for index, record in enumerate(ledger):
        testcase.assertEqual(
            record["eval_id"], index + 1,
            "eval_id is not a dense 1-based sequence in call order")
        recorded = tuple(round(float(v), 12) for v in record["x"])
        testcase.assertEqual(
            recorded, objective.calls[index],
            f"ledger record {index} does not match the point actually evaluated")
        if record.get("status") == "ok":
            testcase.assertAlmostEqual(
                float(record["value"]), objective.values[index], places=9,
                msg=f"ledger record {index} value differs from what fun returned")


class ModeBIsolationTests(unittest.TestCase):
    """The task agent: one long-lived session."""

    class Runner:
        """Minimal in-process task agent driving the gateway directly."""

        def __init__(self, actions):
            self.points = list(actions)
            self.observed: list = []
            self.run_calls = 0

        def describe(self):
            return {"runner": "offline-fixture", "version": "1"}

        def run(self, task, gateway):
            self.run_calls += 1
            self.observed.append(task)
            acted = 0
            for action in self.points:
                if gateway.done:
                    break
                out = gateway.call("execute_action", {
                    **action, "purpose": "explore", "rationale": "scripted",
                })
                self.observed.append(out)
                acted += 1
                if out.get("terminated"):
                    break
            if not gateway.done:
                gateway.call("finalize", {"reason": "plan complete"})
            return {"actions": acted}

    def _run(self, factory, seed, maxfev=8, points=None):
        fn, x0, _label = factory()
        objective = CountingObjective(fn)
        runner = self.Runner(points or list(REAL_ACTIONS))
        tmp = tempfile.mkdtemp(prefix="mode-b-")
        result = minimize(
            objective, x0, runner=runner, toolset="nexteval.toolset/1",
            options={"maxfev": maxfev, "seed": seed, "run_dir": tmp,
                     "trace": "debug", "return_evaluation_history": True,
                     "cache_evaluations": False},
        )
        return result, objective, runner, tmp

    def test_ledger_matches_the_real_call_sequence(self):
        for factory in PROBLEMS:
            for seed in SEEDS:
                with self.subTest(problem=factory.__name__, seed=seed):
                    result, objective, _r, _d = self._run(factory, seed)
                    assert_ledger_matches_calls(result, objective, self)

    def test_budget_is_never_exceeded(self):
        for factory in PROBLEMS:
            for seed in SEEDS:
                with self.subTest(problem=factory.__name__, seed=seed):
                    result, objective, _r, _d = self._run(factory, seed, maxfev=4)
                    self.assertLessEqual(len(objective.calls), 4)

    def test_one_session_spans_the_whole_solve(self):
        """The defining property of the task agent: the runner is entered ONCE."""

        for factory in PROBLEMS:
            with self.subTest(problem=factory.__name__):
                _result, _objective, runner, _d = self._run(factory, SEEDS[0])
                self.assertEqual(
                    runner.run_calls, 1,
                    "the task agent was re-entered",
                )

    def test_nothing_identifying_reaches_the_agent(self):
        for factory in PROBLEMS:
            with self.subTest(problem=factory.__name__):
                result, _objective, runner, run_dir = self._run(factory, SEEDS[0])
                _fn, _x0, sentinel = factory()
                blob = (visible_text(run_dir) + "\n"
                        + json.dumps(runner.observed, default=str))
                self.assertNotIn(sentinel, blob, "the problem identity leaked")
                for literal in FORBIDDEN_LITERALS:
                    self.assertNotIn(literal, blob,
                                     f"agent-visible material contains {literal!r}")

    def test_gateway_payloads_are_serialisable(self):
        """Everything crossing the boundary must be plain data."""

        _result, _objective, runner, _d = self._run(PROBLEMS[0], SEEDS[0])
        for payload in runner.observed:
            json.dumps(payload, default=None)   # raises if a live object slipped through


class StructuredOutcomeTests(unittest.TestCase):
    """Illegal, duplicate, over-budget and failing actions are structured."""

    def test_mode_b_runner_exception_is_structured_not_swallowed(self):
        class Exploding:
            def describe(self):
                return {"runner": "exploding"}

            def run(self, task, gateway):
                gateway.call("execute_action", {
                    **REAL_ACTIONS[0], "purpose": "explore",
                    "rationale": "one good action"})
                raise RuntimeError("runner blew up")

        fn, x0, _ = _valley()
        objective = CountingObjective(fn)
        with tempfile.TemporaryDirectory() as tmp:
            result = minimize(objective, x0, runner=Exploding(), toolset="nexteval.toolset/1",
                              options={"maxfev": 6, "run_dir": tmp,
                                       "trace": "debug", "return_evaluation_history": True})
        # The evaluation that DID happen is still on the ledger, and the run
        # ends with a status rather than propagating the exception.
        self.assertEqual(result.nfev, len(objective.calls))
        self.assertGreaterEqual(result.nfev, 1)
        self.assertIsNotNone(result.status)

    def test_mode_b_over_budget_terminates_structurally(self):
        fn, x0, _ = _valley()
        objective = CountingObjective(fn)
        many = [REAL_ACTIONS[i % len(REAL_ACTIONS)] for i in range(20)]
        with tempfile.TemporaryDirectory() as tmp:
            result = minimize(objective, x0,
                              runner=ModeBIsolationTests.Runner(many),
                              toolset="nexteval.toolset/1",
                              options={"maxfev": 6, "run_dir": tmp,
                                       "trace": "debug", "return_evaluation_history": True,
                                       "cache_evaluations": False})
        self.assertLessEqual(len(objective.calls), 6)
        self.assertEqual(result.nfev, len(objective.calls))




class SuiteIsNotVacuousTests(unittest.TestCase):
    """The checks above must be capable of failing.

    Written after two of them silently passed on nothing: `visible_text` read
    the wrong object and returned "", and a scripted `propose_points` action
    that does not exist produced zero evaluations. Both reported green. These
    tests make a vacuous check impossible to reintroduce quietly.
    """

    def test_the_trace_actually_contains_agent_facing_traffic(self):
        case = ModeBIsolationTests("test_one_session_spans_the_whole_solve")
        _r, _o, _runner, run_dir = case._run(PROBLEMS[0], SEEDS[0])
        blob = visible_text(run_dir)
        self.assertGreater(len(blob), 1000, "the trace is suspiciously small")
        self.assertIn("execute_action", blob, "no agent action in the trace")

    def test_visible_text_refuses_an_empty_trace(self):
        with tempfile.TemporaryDirectory() as empty:
            with self.assertRaises(AssertionError):
                visible_text(empty)

    def test_the_leak_detector_fires_on_a_planted_sentinel(self):
        case = ModeBIsolationTests("test_one_session_spans_the_whole_solve")
        _r, _o, _runner, run_dir = case._run(PROBLEMS[0], SEEDS[0])
        blob = visible_text(run_dir)
        sentinel = SENTINELS["valley"]
        self.assertNotIn(sentinel, blob)
        self.assertIn(sentinel, blob + "\n" + sentinel)

    def test_the_ledger_check_rejects_a_tampered_record(self):
        import copy

        case = ModeBIsolationTests("test_one_session_spans_the_whole_solve")
        result, objective, _runner, _d = case._run(PROBLEMS[0], SEEDS[0])
        assert_ledger_matches_calls(result, objective, self)     # clean passes

        class Tampered:
            pass

        tampered = Tampered()
        tampered.history = copy.deepcopy(list(result.history))
        tampered.history[0]["x"] = [999.0, 999.0]
        tampered.nfev = result.nfev
        with self.assertRaises(AssertionError):
            assert_ledger_matches_calls(tampered, objective, self)

class BoundaryTests(unittest.TestCase):
    """Solver must not grow benchmark logic."""

    def test_solver_does_not_import_bench_or_harbor_or_optiprofiler(self):
        import ast
        import pathlib

        root = pathlib.Path(__file__).resolve().parent.parent / "src" / "nexteval"
        offenders = []
        for path in root.rglob("*.py"):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                         else [node.module] if isinstance(node, ast.ImportFrom) and node.module
                         else [])
                for name in names:
                    if any(bad in (name or "").lower()
                           for bad in ("harbor", "optiprofiler", "nexteval_bench")):
                        offenders.append(f"{path.name}: {name}")
        self.assertEqual(offenders, [], f"solver imports benchmark code: {offenders}")


class EmptyExchangeLogTests(unittest.TestCase):
    """A runner that never acts must not produce a successful measurement.

    Status 7 means "Agent finalized the episode" and is deliberately a
    success: maxfev is an upper bound, so an agent that acts and then stops
    early has reached a legitimate stopping condition. That rule stands.

    It was being applied to a runner that returned without settling a single
    decision. Zero agent calls, zero decisions, nfev=1 from the initial
    evaluation the kernel performs itself -- reported as success=True and
    "Agent finalized the episode", which it had not. An empty exchange log
    read as a completed episode.
    """

    def _run(self, runner, maxfev=10, **options):
        fn = lambda x: float((1.0 - x[0]) ** 2 + 100.0 * (x[1] - x[0] ** 2) ** 2)
        return minimize(fn, np.array([-1.2, 1.0]), runner=runner,
                        toolset="nexteval.toolset/1", options={"maxfev": maxfev, "seed": 7, **options})

    def test_runner_that_never_acts_fails_closed(self):
        class Silent:
            def run(self, task, gateway):
                return {"stopped": "did nothing"}

        result = self._run(Silent())
        self.assertEqual(result.status, 12)
        self.assertFalse(result.success)
        self.assertNotIn("finalized", result.message.lower())

    def test_runner_that_acts_then_stops_is_still_a_clean_success(self):
        """The narrowness of the fix, pinned: early finalize stays legitimate."""

        class Active:
            def run(self, task, gateway):
                for _ in range(20):
                    out = gateway.call("execute_action", {
                        "tool": "poll_set", "parameters": {"basis": "coordinate"}})
                    if isinstance(out, dict) and out.get("terminated"):
                        break
                return {"stopped": "done"}

        # Declared deterministic: the repeated coordinate poll is answered from
        # the cache, so the runner stops by itself before the budget is spent.
        result = self._run(Active(), objective_noise="none")
        self.assertEqual(result.status, 7)
        self.assertTrue(result.success)
        self.assertGreater(result.nfev, 1)

    def test_the_discriminator_is_decisions_not_budget(self):
        """An agent that settles one decision and leaves is not empty."""

        class BarelyActive:
            def run(self, task, gateway):
                gateway.call("execute_action", {
                    "tool": "poll_set", "parameters": {"basis": "coordinate"}})
                return {"stopped": "one and done"}

        result = self._run(BarelyActive(), maxfev=50)
        self.assertEqual(result.status, 7)
        self.assertTrue(result.success)
        self.assertLess(result.nfev, 50)

if __name__ == "__main__":  # pragma: no cover
    unittest.main()
