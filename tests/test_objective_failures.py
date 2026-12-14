"""Objective-evaluation robustness: the contract for a hostile black box.

An arbitrary ``fun`` may return NaN, +Inf, -Inf, a non-numeric object, raise
an ordinary exception, or raise a process-level interrupt — at the initial
point or anywhere later. The kernel's contract, pinned here:

- every REAL call is committed to the ledger in order (``nfev == len(ledger)``)
  with the attempted ``x``, the raw value when one exists, a status and an
  error string; interrupts commit their record first and then propagate;
- valid views, the incumbent and every model see finite values only; an
  invalid value is never ``f_best`` and never a model sample;
- ordinary objective failures never crash a run: it continues, and if the
  run-level invalid limit is reached it ends with the structured status 4;
- a point that already failed is never re-evaluated while caching is on
  (the duplicate cache holds invalid records too), on EVERY method path;
- both runner paths (kernel autopilot; task-agent runner) share all of
  the above, and the trace serialization of a failed evaluation is legal
  JSON distinguishable from an invalid ACTION.

No real provider is used anywhere.
"""
from __future__ import annotations

import json
import pathlib
import unittest

import numpy as np

from nexteval import minimize
from tests.reference_controllers import reference_solve


def _events(result) -> list[dict]:
    path = pathlib.Path(result.trace_path) / "events.jsonl"
    lines = [line for line in path.read_text().splitlines() if line.strip()]

    def no_constants(name: str):
        raise AssertionError(f"illegal JSON constant {name!r} in trace")

    return [json.loads(line, parse_constant=no_constants) for line in lines]


def _edge_objective(bad_value):
    """Finite bowl for max(x) <= 0.65; ``bad_value`` (or a raise) beyond."""

    def f(x):
        x = np.asarray(x, dtype=float)
        if float(np.max(x)) > 0.65:
            if isinstance(bad_value, BaseException):
                raise bad_value
            return bad_value
        z = x + 0.5
        return float(z @ z + 3.0)

    return f, np.full(3, 0.6)


class ScriptedRunner:
    """Task-agent mode without a provider: replays a fixed call list."""

    def __init__(self, calls):
        self.calls = list(calls)
        self.results = []

    def describe(self):
        return {"harness_id": "scripted", "harness_version": "1"}

    def run(self, task, gateway):
        for name, arguments in self.calls:
            gateway.begin_turn()
            self.results.append(gateway.call(name, arguments))
            if gateway.done:
                break
        return {"calls": len(self.results)}


class LedgerContract(unittest.TestCase):
    def _run_and_check(self, bad_value, expect_error_fragment):
        fun, x0 = _edge_objective(bad_value)
        calls = {"n": 0}

        def counted(x):
            calls["n"] += 1
            return fun(x)

        result = reference_solve(counted, x0, {"maxfev": 40, "seed": 0,
                                     "trace": "trajectory"})
        self.assertEqual(calls["n"], int(result.nfev),
                         "every real call must appear in nfev")
        events = _events(result)
        evaluations = [e["payload"] for e in events if e["type"] == "evaluation"]
        self.assertEqual(len(evaluations), int(result.nfev),
                         "every real call must appear in the trace ledger")
        invalid = [p for p in evaluations if p["status"] == "invalid"]
        self.assertTrue(invalid, "the edge objective must have produced failures")
        for payload in invalid:
            self.assertIn(expect_error_fragment, str(payload["error"]))
            self.assertEqual(len(payload["x"]), 3)
        # The incumbent never takes an invalid value.
        self.assertTrue(np.isfinite(float(result.fun)))
        self.assertLessEqual(float(result.fun), fun(x0) + 1e-12)
        return result, invalid

    def test_nan_return(self):
        result, invalid = self._run_and_check(float("nan"), "non-finite")
        self.assertTrue(all(p["value"] == "NaN" for p in invalid),
                        "trace convention for NaN is the explicit string form")
        self.assertNotEqual(int(result.status), 9)

    def test_positive_infinity_return(self):
        _, invalid = self._run_and_check(float("inf"), "non-finite")
        self.assertTrue(all(p["value"] == "Infinity" for p in invalid))

    def test_negative_infinity_is_invalid_not_a_best_value(self):
        result, invalid = self._run_and_check(float("-inf"), "non-finite")
        self.assertTrue(all(p["value"] == "-Infinity" for p in invalid))
        self.assertTrue(np.isfinite(float(result.fun)),
                        "-Inf must never become f_best")

    def test_ordinary_exception_is_recorded_and_survived(self):
        result, invalid = self._run_and_check(RuntimeError("simulator diverged"),
                                              "RuntimeError")
        for payload in invalid:
            self.assertIsNone(payload["value"])
        self.assertNotEqual(int(result.status), 9,
                            "an objective exception must not crash the runner")

    def test_non_numeric_return_is_an_invalid_evaluation(self):
        result, invalid = self._run_and_check("not-a-number", "ValueError")
        self.assertTrue(invalid)


class InterruptContract(unittest.TestCase):
    def _interrupting(self, exc_type):
        state = {"armed": 0}

        def f(x):
            state["armed"] += 1
            if state["armed"] == 5:
                raise exc_type()
            z = np.asarray(x, dtype=float) + 0.5
            return float(z @ z + 3.0)

        return f, np.full(2, 0.6), state

    def test_keyboard_interrupt_propagates_in_kernel_mode(self):
        fun, x0, state = self._interrupting(KeyboardInterrupt)
        with self.assertRaises(KeyboardInterrupt):
            reference_solve(fun, x0, {"maxfev": 30, "seed": 0})
        self.assertEqual(state["armed"], 5, "the interrupt must not be retried")

    def test_system_exit_propagates_in_kernel_mode(self):
        fun, x0, _ = self._interrupting(SystemExit)
        with self.assertRaises(SystemExit):
            reference_solve(fun, x0, {"maxfev": 30, "seed": 0})

    def test_keyboard_interrupt_propagates_in_task_agent_mode(self):
        fun, x0, _ = self._interrupting(KeyboardInterrupt)
        runner = ScriptedRunner([("run_trust_region", {"max_evaluations": 20})])
        with self.assertRaises(KeyboardInterrupt):
            minimize(fun, x0, runner=runner, toolset="nexteval.toolset/1",
                     options={"maxfev": 30, "seed": 0})


class InitialPointContract(unittest.TestCase):
    # Explicit opt-out preserves the pre-recovery immediate-stop contract.
    def test_nan_at_x0_terminates_structurally_kernel(self):
        result = reference_solve(lambda x: float("nan"), np.zeros(2),
                       {"maxfev": 20, "seed": 0,
                        "initial_recovery_evals": 0})
        self.assertEqual(int(result.status), -1)
        self.assertEqual(int(result.nfev), 1)
        self.assertIn("initial", str(result.message).lower())

    def test_exception_at_x0_terminates_structurally_kernel(self):
        def f(x):
            raise ValueError("no data at this design")

        result = reference_solve(f, np.zeros(2), {"maxfev": 20, "seed": 0,
                                      "initial_recovery_evals": 0})
        self.assertEqual(int(result.status), -1)
        self.assertEqual(int(result.nfev), 1)

    def test_nan_at_x0_terminates_structurally_task_agent(self):
        runner = ScriptedRunner([("get_situation", {})])
        result = minimize(lambda x: float("nan"), np.zeros(2), runner=runner,
                          toolset="nexteval.toolset/1", options={"maxfev": 20, "seed": 0,
                                                     "initial_recovery_evals": 0})
        self.assertEqual(int(result.status), -1)
        self.assertEqual(int(result.nfev), 1)


class DuplicateBadPointContract(unittest.TestCase):
    def test_opted_in_kernel_never_reevaluates_any_point(self):
        seen: dict[bytes, int] = {}

        def f(x):
            key = np.ascontiguousarray(np.asarray(x, dtype=np.float64)).tobytes()
            seen[key] = seen.get(key, 0) + 1
            x = np.asarray(x, dtype=float)
            if float(np.max(x)) > 0.65:
                return float("nan")
            z = x + 0.5
            return float(z @ z + 3.0)

        # Failure caching acts only through the evaluation cache, so the
        # deterministic declaration that turns the cache on is part of the opt-in.
        reference_solve(f, np.full(3, 0.6), {"maxfev": 60, "seed": 0,
                                   "cache_invalid_evaluations": True,
                                   "objective_noise": "none"})
        repeats = {k: c for k, c in seen.items() if c > 1}
        self.assertEqual(repeats, {}, "no point, valid or invalid, is called twice "
                                      "with failure caching opted in")

    def test_default_mode_is_bounded_without_failure_caching(self):
        # Without the opt-in the same run must still terminate structurally:
        # method-level dedup avoids literal re-proposals, and whatever
        # failures remain are bounded by the invalid-evaluation limit.
        calls = {"n": 0}

        def f(x):
            calls["n"] += 1
            x = np.asarray(x, dtype=float)
            if float(np.max(x)) > 0.65:
                return float("nan")
            z = x + 0.5
            return float(z @ z + 3.0)

        result = reference_solve(f, np.full(3, 0.6), {"maxfev": 60,
                                            "seed": 0})
        self.assertIn(int(result.status), (1, 2, 4, 7))
        self.assertEqual(calls["n"], int(result.nfev))
        self.assertLessEqual(int(result.nfev), 60)

    def test_opted_in_transaction_serves_a_repeated_bad_point_from_the_cache(self):
        # Kernel-level contract with cache_invalid_evaluations=True: the
        # SECOND commit of a point that already failed is a cache hit — no
        # objective call, no budget, no new ledger record.
        from nexteval.engine.budget import BudgetLedger
        from nexteval.engine.history import OptimizationHistory
        from nexteval.engine.objective import ObjectiveInvoker
        from nexteval.engine.transaction import EvaluationTransaction

        calls = {"n": 0}

        def f(x):
            calls["n"] += 1
            return float("nan")

        ledger = OptimizationHistory()
        transaction = EvaluationTransaction(
            ObjectiveInvoker(f, (), 2), BudgetLedger(maxfev=10), ledger,
            lambda kind, payload: None, cache_evaluations=True,
            cache_invalid_evaluations=True)
        first = transaction.commit(np.array([0.9, 0.9]), decision_id=1,
                                   source_tool="test")
        second = transaction.commit(np.array([0.9, 0.9]), decision_id=2,
                                    source_tool="test")
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)
        self.assertFalse(second.record.valid)
        self.assertEqual(calls["n"], 1)
        self.assertEqual(len(ledger), 1,
                         "a cache hit must not append to the raw ledger")

    def test_default_transaction_reevaluates_a_repeated_bad_point(self):
        # Failure caching is OPT-IN: by default a re-submitted bad point is
        # re-evaluated (the objective may fail non-deterministically), the
        # raw ledger records both calls, and boundedness comes from the
        # invalid-evaluation limit, not from the cache.
        from nexteval.engine.budget import BudgetLedger
        from nexteval.engine.history import OptimizationHistory
        from nexteval.engine.objective import ObjectiveInvoker
        from nexteval.engine.transaction import EvaluationTransaction

        calls = {"n": 0}

        def f(x):
            calls["n"] += 1
            return float("nan")

        ledger = OptimizationHistory()
        transaction = EvaluationTransaction(
            ObjectiveInvoker(f, (), 2), BudgetLedger(maxfev=10), ledger,
            lambda kind, payload: None, cache_evaluations=True)
        transaction.commit(np.array([0.9, 0.9]), decision_id=1, source_tool="test")
        outcome = transaction.commit(np.array([0.9, 0.9]), decision_id=2,
                                     source_tool="test")
        self.assertFalse(outcome.cache_hit)
        self.assertEqual(calls["n"], 2)
        self.assertEqual(len(ledger), 2)

    def test_transaction_reevaluates_when_caching_is_disabled(self):
        # Noisy-objective setups turn the cache off; the opt-in flag must
        # not resurrect it.
        from nexteval.engine.budget import BudgetLedger
        from nexteval.engine.history import OptimizationHistory
        from nexteval.engine.objective import ObjectiveInvoker
        from nexteval.engine.transaction import EvaluationTransaction

        calls = {"n": 0}

        def f(x):
            calls["n"] += 1
            return float("nan")

        transaction = EvaluationTransaction(
            ObjectiveInvoker(f, (), 2), BudgetLedger(maxfev=10),
            OptimizationHistory(), lambda kind, payload: None,
            cache_evaluations=False, cache_invalid_evaluations=True)
        transaction.commit(np.array([0.9, 0.9]), decision_id=1, source_tool="test")
        outcome = transaction.commit(np.array([0.9, 0.9]), decision_id=2,
                                     source_tool="test")
        self.assertFalse(outcome.cache_hit)
        self.assertEqual(calls["n"], 2)

    def test_agent_sees_null_value_and_the_kernel_adapts_the_scale(self):
        # Through the agent surface a relative action cannot re-submit the
        # same coordinates: after an invalid evaluation the kernel shrinks
        # the sampling radius, so the identical action lands on a NEW point.
        # The agent-facing record of the failure is value null, valid false.
        probe = {"tool": "direction_step",
                 "parameters": {"reference": "custom", "direction": [1.0, 1.0],
                                "length": 4.0, "sign": "positive"}}
        runner = ScriptedRunner([
            ("execute_action", dict(probe, rationale="first attempt")),
            ("execute_action", dict(probe, rationale="identical retry")),
            ("get_situation", {}),
        ])
        calls = {"n": 0}

        def f(x):
            calls["n"] += 1
            x = np.asarray(x, dtype=float)
            if float(np.max(x)) > 0.65:
                return float("nan")
            return float(x @ x + 1.0)

        # A radius of 0.1: the probe of length 4 crosses the edge once.
        result = minimize(f, np.array([0.5, 0.5]), runner=runner, toolset="nexteval.toolset/1",
                          options={"maxfev": 20, "seed": 0, "rhobeg": 0.1})
        first_eval, remeasured = runner.results[0]["evaluations"]
        second_eval = runner.results[1]["evaluations"][0]
        self.assertFalse(first_eval["valid"])
        self.assertIsNone(first_eval["value"],
                          "the agent-facing value of a failed evaluation is null")
        # The run's first failure is re-measured once at the same point; on a
        # deterministic edge it fails again, which stops later re-measurements.
        self.assertEqual(remeasured["x"], first_eval["x"])
        self.assertTrue(remeasured["nonfinite_retry"])
        self.assertEqual(remeasured["retry_of_eval_id"], first_eval["eval_id"])
        self.assertFalse(remeasured["valid"])
        self.assertNotEqual(first_eval["x"], second_eval["x"],
                            "the kernel must adapt the scale after a failure")
        self.assertEqual(calls["n"], int(result.nfev))
        situation = runner.results[2]["data"]
        self.assertEqual(situation["budget"]["invalid_objective_evaluations"], 2)

    def test_bennett_shape_run_survives_under_the_invalid_limit(self):
        # x0 valid, every step beyond a nearby edge invalid: the run must end
        # structurally (full budget or status 4), never with a runner error,
        # and spend two calls on one point at most once: the re-measurement
        # that shows the failures are the points', not the calls'.
        def f(x):
            x = np.asarray(x, dtype=float)
            if float(np.max(x)) > 0.6001:
                return float("inf")
            z = x + 0.5
            return float(z @ z + 3.0)

        seen: dict[bytes, int] = {}

        def counted(x):
            key = np.ascontiguousarray(np.asarray(x, dtype=np.float64)).tobytes()
            seen[key] = seen.get(key, 0) + 1
            return f(x)

        result = reference_solve(counted, np.full(4, 0.6), {"maxfev": 120,
                                                  "seed": 0})
        self.assertIn(int(result.status), (1, 2, 4))
        repeated = {k: c for k, c in seen.items() if c > 1}
        failed = {k: c for k, c in repeated.items()
                  if not np.isfinite(f(np.frombuffer(k, dtype=np.float64)))}
        self.assertLessEqual(len(failed), 1, failed)
        # The other repeat is the one replicate that shows the objective is
        # deterministic (tests/test_observation_noise_floor.py).
        self.assertLessEqual(len(repeated) - len(failed), 1, repeated)
        self.assertTrue(all(c == 2 for c in repeated.values()), repeated)


class AllCampaignsSmoke(unittest.TestCase):
    CALLS = [
        ("run_trust_region", {"max_evaluations": 8}),
        ("run_line_search", {"direction": "coordinate", "index": 0,
                             "max_evaluations": 4}),
        ("run_poll_sweep", {"basis": "maximal_positive", "max_evaluations": 4}),
        ("run_coordinate_search", {"max_evaluations": 4}),
        ("newton_jump", {"max_evaluations": 1}),
        ("run_geometry_rebuild", {"max_evaluations": 3}),
        ("get_situation", {}),
    ]

    def test_every_campaign_survives_the_edge(self):
        fun, x0 = _edge_objective(float("nan"))
        runner = ScriptedRunner([(n, dict(a)) for n, a in self.CALLS])
        result = minimize(fun, x0, runner=runner, toolset="nexteval.toolset/1",
                          options={"maxfev": 60, "seed": 0, "trace": "trajectory"})
        self.assertNotEqual(int(result.status), 9,
                            "no campaign may crash on non-finite values")
        for reply in runner.results:
            if reply.get("ok"):
                continue
            self.assertIn(reply.get("rejection_category"),
                          ("precondition", "budget"),
                          f"unexpected structured refusal: {reply.get('error')}")

    def test_autopilot_full_episode_survives_the_edge(self):
        fun, x0 = _edge_objective(float("nan"))
        result = reference_solve(fun, x0, {"maxfev": 60, "seed": 0})
        self.assertNotEqual(int(result.status), 9)


class AutopilotProgressAccounting(unittest.TestCase):
    """The spend contract: only fresh non-cache calls count."""

    def test_campaign_count_passes_through(self):
        from nexteval.engine.autopilot import fresh_evaluations
        self.assertEqual(fresh_evaluations({"ok": True, "evaluations": 7}), 7)
        self.assertEqual(fresh_evaluations({"ok": True, "evaluations": 0}), 0)
        self.assertEqual(fresh_evaluations({"ok": False, "evaluations": 9}), 0)

    def test_all_cache_hit_action_counts_as_zero_progress(self):
        from nexteval.engine.autopilot import fresh_evaluations
        result = {"ok": True, "evaluations": [
            {"eval_id": 3, "valid": True, "cache_hit": True},
            {"eval_id": 4, "valid": False, "cache_hit": True},
        ]}
        self.assertEqual(fresh_evaluations(result), 0)

    def test_mixed_batch_counts_only_fresh_points(self):
        from nexteval.engine.autopilot import fresh_evaluations
        result = {"ok": True, "evaluations": [
            {"eval_id": 3, "valid": True, "cache_hit": True},
            {"eval_id": 5, "valid": False, "cache_hit": False},
            {"eval_id": 6, "valid": True, "cache_hit": False},
        ]}
        self.assertEqual(fresh_evaluations(result), 2)

    def test_failing_steps_survive_list_shaped_results(self):
        # End-to-end regression for the int(list) crash: a run whose steps
        # beyond a nearby edge all fail must end structurally, never with
        # status 9.
        def f(x):
            x = np.asarray(x, dtype=float)
            if float(np.max(x)) > 0.6001:
                return float("inf")
            z = x + 0.5
            return float(z @ z + 3.0)

        for opted_in in (False, True):
            result = reference_solve(f, np.full(2, 0.6),
                           {"maxfev": 80, "seed": 0, "objective_noise": "none",
                            "cache_invalid_evaluations": opted_in})
            self.assertNotEqual(int(result.status), 9,
                                f"runner crashed (opt-in={opted_in})")
            self.assertIn(int(result.status), (1, 2, 4, 7))


class BoundedTerminationWithFailureCache(unittest.TestCase):
    def test_opted_in_run_terminates_and_never_spins_on_cache_hits(self):
        # With failure caching on, repeated bad submissions cost nothing —
        # so nothing feeds the invalid limit, and termination must come
        # from the budget/decision bounds instead. The run must end with a
        # structured status and cannot exceed its budgets.
        fun, x0 = _edge_objective(float("nan"))
        result = reference_solve(fun, x0, {"maxfev": 50, "seed": 0,
                                 "cache_invalid_evaluations": True,
                                 "objective_noise": "none"})
        self.assertIn(int(result.status), (1, 2, 4, 7))
        self.assertLessEqual(int(result.nfev), 50)

    def test_opted_in_task_agent_replaying_actions_terminates(self):
        # A runner that replays the same campaign request many times over a
        # cached-failure landscape must run out of its own script or the
        # episode's bounds — never hang on free cache hits.
        fun, x0 = _edge_objective(float("nan"))
        runner = ScriptedRunner([("run_trust_region", {"max_evaluations": 6})] * 30
                                + [("get_situation", {})])
        result = minimize(fun, x0, runner=runner, toolset="nexteval.toolset/1",
                          options={"maxfev": 40, "seed": 0,
                                   "cache_invalid_evaluations": True,
                                   "objective_noise": "none"})
        self.assertIn(int(result.status), (1, 2, 3, 4, 7, 12))
        self.assertLessEqual(int(result.nfev), 40)


class InitialPointExceptionTaskAgent(unittest.TestCase):
    def test_exception_at_x0_terminates_structurally_task_agent(self):
        def f(x):
            raise OSError("simulator not reachable")

        runner = ScriptedRunner([("get_situation", {})])
        result = minimize(f, np.zeros(2), runner=runner, toolset="nexteval.toolset/1",
                          options={"maxfev": 20, "seed": 0, "initial_recovery_evals": 0})
        self.assertEqual(int(result.status), -1)
        self.assertEqual(int(result.nfev), 1)


class TraceDistinguishesFailureKinds(unittest.TestCase):
    def test_invalid_objective_vs_invalid_action(self):
        fun, x0 = _edge_objective(float("nan"))
        runner = ScriptedRunner([
            ("run_trust_region", {"max_evaluations": 6}),
            ("execute_action", {"tool": "no_such_tool", "parameters": {}}),
        ])
        result = minimize(fun, x0, runner=runner, toolset="nexteval.toolset/1",
                          options={"maxfev": 30, "seed": 0, "trace": "debug"})
        events = _events(result)
        invalid_evaluations = [e for e in events if e["type"] == "evaluation"
                               and e["payload"]["status"] == "invalid"]
        self.assertTrue(invalid_evaluations)
        rejected_action = runner.results[1]
        self.assertFalse(rejected_action.get("ok"))
        self.assertTrue(rejected_action.get("rejection_category"))
        # The two failure kinds never share a representation: an invalid
        # evaluation is a ledger record with status "invalid"; an invalid
        # action is a refusal with a rejection_category and no ledger record.
        for event in invalid_evaluations:
            self.assertNotIn("rejection_category", event["payload"])


if __name__ == "__main__":
    unittest.main()
