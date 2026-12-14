"""Non-finite objective values must not defeat the trust-region campaign.

Observed in benchmark runs: runs were terminated by the invalid-evaluation limit inside their FIRST campaign
because a build step re-proposed the same NaN point up to ten times —
invalid evaluations enter neither the valid views nor the evaluation cache,
so nothing changed between retries, and every retry burned a real objective
call. These tests pin the containment: invalid points are "already
evaluated" for placement purposes, placements back off geometrically while
the ledger holds non-finite values, each such value costs at most one
evaluation, and finite-valued runs are untouched.

Offline and deterministic; no provider, no network.
"""
from __future__ import annotations

import json
import pathlib
import types
import unittest

import numpy as np

from nexteval import minimize
from nexteval.engine.methods import MethodContext, TrustRegionMethod, _nonfinite_evidence
from tests.reference_controllers import reference_solve


def _campaign_events(result) -> list[dict]:
    path = pathlib.Path(result.trace_path) / "events.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [e["payload"] for e in events if e.get("type") == "campaign"]


def _overflow_objective(n: int = 3, edge: float = 0.65):
    """Finite convex bowl that overflows to NaN beyond a domain edge.

    The shape that killed the measured runs: the start evaluates finite, the
    initial radius reaches past the edge, and a naive build walks straight
    into the NaN region.
    """

    center = np.full(n, -0.5)

    def f(x):
        x = np.asarray(x, dtype=float)
        if float(np.max(x)) > edge:
            return float("nan")
        z = x - center
        return float(z @ z + 3.0)

    x0 = np.full(n, 0.6)  # 0.05 below the edge; the 0.1 initial radius crosses it
    return f, x0, 3.0


class OverflowEndToEnd(unittest.TestCase):
    def test_autopilot_survives_and_converges(self):
        fun, x0, f_star = _overflow_objective(3)
        result = reference_solve(fun, x0, {"maxfev": 80, "rhoend": 1e-10,
                                 "rhoend_restarts": 2, "seed": 0, "trace": "trajectory"})
        self.assertNotEqual(int(result.status), 4,
                            "the invalid-evaluation limit terminated the run")
        self.assertLess(float(result.fun) - f_star, 1e-6)

    def test_a_persistent_failure_is_remeasured_once_per_run(self):
        # The first failure is re-measured (it could have been the call's);
        # once that re-measurement fails too, the evidence says failures are
        # the points', and every later invalid point costs one evaluation.
        fun, x0, _ = _overflow_objective(3)
        seen: dict[bytes, int] = {}

        def counted(x):
            key = np.ascontiguousarray(np.asarray(x, dtype=np.float64)).tobytes()
            seen[key] = seen.get(key, 0) + 1
            return fun(x)

        reference_solve(counted, x0, {"maxfev": 80, "rhoend": 1e-10,
                            "rhoend_restarts": 2, "seed": 0})
        repeated = {k: c for k, c in seen.items() if c > 1
                    and not np.isfinite(fun(np.frombuffer(k, dtype=np.float64)))}
        self.assertLessEqual(len(repeated), 1, "more than one invalid point was re-measured")
        self.assertTrue(all(c == 2 for c in repeated.values()), repeated)

    def test_summary_counts_invalid_evaluations(self):
        fun, x0, _ = _overflow_objective(3)
        result = reference_solve(fun, x0, {"maxfev": 60, "rhoend": 1e-10,
                                 "seed": 0, "trace": "trajectory"})
        campaigns = [c for c in _campaign_events(result) if c["kind"] == "run_trust_region"]
        self.assertTrue(campaigns)
        for c in campaigns:
            self.assertIn("invalid_evaluations", c.get("summary") or {})
        self.assertGreaterEqual(
            sum((c.get("summary") or {}).get("invalid_evaluations", 0) for c in campaigns), 1,
            "the overflow objective produced no counted invalid evaluation")


class BackoffUnit(unittest.TestCase):
    def _method(self, rho: float = 1e-3, rho_floor: float = 1e-12) -> TrustRegionMethod:
        method = TrustRegionMethod.__new__(TrustRegionMethod)
        method.params = {}
        method.context = MethodContext(dimension=2, rhoend=1e-12, initial_radius=1.0,
                                       max_step_multiplier=100.0,
                                       rng=np.random.default_rng(0))
        method.rho = rho
        method.rho_floor = rho_floor
        method.guarded_placements = 0
        method._last_model = None
        method.h_prev = None
        return method

    def _snapshot(self, records):
        rows = [types.SimpleNamespace(eval_id=i, x=np.asarray(x, dtype=float),
                                      value=v, valid=bool(np.isfinite(v)))
                for i, (x, v) in enumerate(records)]
        history = types.SimpleNamespace(
            records=lambda: tuple(rows),
            valid=lambda unique=True: [r for r in rows if r.valid],
        )
        return types.SimpleNamespace(history=history)

    def test_no_invalid_records_means_no_cap(self):
        method = self._method()
        snapshot = self._snapshot([([0.0, 0.0], 1.0)])
        self.assertIsNone(method._invalid_backoff_radius(snapshot, np.zeros(2)))

    def test_cap_is_a_quarter_of_the_nearest_invalid_distance(self):
        method = self._method()
        snapshot = self._snapshot([([0.0, 0.0], 1.0),
                                   ([1.0, 0.0], float("nan")),
                                   ([0.0, 2.0], float("inf"))])
        cap = method._invalid_backoff_radius(snapshot, np.zeros(2))
        self.assertAlmostEqual(cap, 0.25)

    def test_cap_is_floored_at_the_resolution_floor_not_at_rho(self):
        # During the build phase rho still equals the initial radius; a cap
        # floored THERE cannot back out of an overflow pocket smaller than
        # the initial radius (measured: ten distinct invalid points, then
        # termination). The floor is the campaign's resolution floor.
        method = self._method(rho=0.4, rho_floor=0.05)
        snapshot = self._snapshot([([0.0, 0.0], 1.0), ([0.1, 0.0], float("nan"))])
        self.assertAlmostEqual(method._invalid_backoff_radius(snapshot, np.zeros(2)), 0.05)

    def test_placement_shrinks_toward_the_cap_and_dedups_invalid(self):
        method = self._method()
        nan_point = np.array([1.0, 0.0])
        snapshot = self._snapshot([([0.0, 0.0], 1.0), (nan_point, float("nan"))])
        placed = method._fresh_placement(
            snapshot, np.zeros(2), nan_point, np.array([1.0, 1.1]))
        self.assertIsNotNone(placed)
        point, note = placed
        self.assertTrue(note.get("invalid_backoff"))
        self.assertLessEqual(float(np.linalg.norm(point)), 0.25 + 1e-12)
        # And the NaN point itself is never re-proposed even at equal radius.
        self.assertFalse(np.array_equal(point, nan_point))


def _flaky_objective(n: int = 3, every: int = 7):
    """A smooth bowl whose CALLS fail: every ``every``-th call returns NaN.

    The shape of a per-call failure (OptiProfiler's random NaN draws its
    generator from the evaluation index): the point is fine, the call is not.
    """

    weights = np.logspace(0.0, 1.0, n)
    shift = np.linspace(-0.4, 0.7, n)
    calls = {"n": 0}

    def f(x):
        calls["n"] += 1
        if calls["n"] % every == 0:
            return float("nan")
        z = np.asarray(x, dtype=float) - shift
        return float(np.dot(weights * z, z)) + 1.0

    return f, shift + 0.6, 1.0


class TransientFailures(unittest.TestCase):
    def test_a_failed_call_is_remeasured_and_leaves_no_backoff(self):
        fun, x0, f_star = _flaky_objective(3)
        measured: dict[bytes, list[float]] = {}

        def counted(x):
            value = fun(x)
            key = np.ascontiguousarray(np.asarray(x, dtype=np.float64)).tobytes()
            measured.setdefault(key, []).append(value)
            return value

        result = reference_solve(counted, x0, {"maxfev": 90, "rhoend": 1e-10, "seed": 0,
                                               "invalid_eval_limit": 90, "trace": "trajectory"})
        failed = [values for values in measured.values() if not np.isfinite(values[0])]
        self.assertGreaterEqual(len(failed), 5)
        retried = [values for values in failed if len(values) >= 2 and np.isfinite(values[1])]
        self.assertGreaterEqual(len(retried), len(failed) - 1,
                                "a transient failure was not re-measured")
        # Beyond the re-measurement, only the one incumbent replicate of
        # tests/test_observation_noise_floor.py measures a point again.
        self.assertLessEqual(sum(len(values) - 2 for values in failed if len(values) > 2), 1)
        self.assertLessEqual(sum(1 for values in measured.values()
                                 if np.isfinite(values[0]) and len(values) > 1), 1)
        steps = [step for c in _campaign_events(result) if c["kind"] == "run_trust_region"
                 for step in c.get("steps", ()) if isinstance(step, dict)]
        self.assertTrue(any(step.get("retry_scheduled") for step in steps))
        self.assertFalse(any("invalid_backoff" in step for step in steps))
        self.assertLess(float(result.fun) - f_star, 1e-8)

    def test_a_transient_failure_costs_one_evaluation_not_the_run(self):
        flaky, x0, f_star = _flaky_objective(3, every=9)
        clean, _, _ = _flaky_objective(3, every=10 ** 9)
        options = {"maxfev": 60, "rhoend": 1e-10, "seed": 0, "invalid_eval_limit": 60}
        with_failures = float(reference_solve(flaky, x0, options).fun) - f_star
        without = float(reference_solve(clean, x0, options).fun) - f_star
        # Seven failures in sixty calls cost about seven evaluations of
        # progress, never the orders of magnitude a backoff cascade costs.
        self.assertLess(with_failures, max(1e3 * without, 1e-9))


class EvidenceUnit(unittest.TestCase):
    _method = BackoffUnit._method
    _snapshot = BackoffUnit._snapshot

    def test_remeasurements_classify_failures(self):
        a, b, c = [1.0, 0.0], [0.0, 1.0], [2.0, 2.0]
        nan = float("nan")
        snapshot = self._snapshot([([0.0, 0.0], 1.0), (a, nan), (a, 2.0),
                                   (b, nan), (b, nan), (c, nan)])
        evidence = _nonfinite_evidence(snapshot)
        self.assertEqual((evidence.transient, evidence.persistent), (1, 1))
        self.assertTrue(evidence.retry_allowed)
        snapshot = self._snapshot([([0.0, 0.0], 1.0), (b, nan), (b, nan)])
        self.assertFalse(_nonfinite_evidence(snapshot).retry_allowed)
        self.assertTrue(_nonfinite_evidence(self._snapshot([([0.0, 0.0], 1.0)])).retry_allowed)

    def test_backoff_ignores_a_point_remeasured_finite(self):
        method = self._method()
        nan = float("nan")
        snapshot = self._snapshot([([0.0, 0.0], 1.0), ([0.1, 0.0], nan), ([0.1, 0.0], 1.5),
                                   ([0.0, 2.0], nan)])
        self.assertAlmostEqual(method._invalid_backoff_radius(snapshot, np.zeros(2)), 0.5)


class _Scripted:
    """Task-agent runner replaying fixed gateway calls, one per model turn."""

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
        return {}


def _failing_calls(fail_on: set[int], bad: float = float("nan")):
    """A bowl whose listed CALLS (1-based) fail whatever the point."""

    calls = {"n": 0}

    def f(x):
        calls["n"] += 1
        if calls["n"] in fail_on:
            return bad
        z = np.asarray(x, dtype=float) - 0.2
        return float(z @ z) + 1.0

    return f, calls


_STEP = {"tool": "direction_step",
         "parameters": {"reference": "custom", "direction": [1.0, -1.0],
                        "length": 1.0, "sign": "negative"},
         "purpose": "exploit", "rationale": "hand-chosen step"}


class SingleStepActionsRemeasure(unittest.TestCase):
    """execute_action and act_<tool> follow the trust region's rule: a fresh
    non-finite value is measured once more at the same point before anything
    is concluded from it; both calls spend budget and are ledger records."""

    def _run(self, fun, calls, **options):
        runner = _Scripted(calls)
        result = minimize(fun, np.array([0.9, 0.4]), runner=runner, toolset="nexteval.toolset/1",
                          options={"maxfev": 12, "seed": 0, "rhobeg": 0.5,
                                   "return_evaluation_history": True, **options})
        return result, runner.results

    def test_a_transient_failure_is_remeasured_and_learns_nothing(self):
        clean, _ = _failing_calls(set())
        flaky, flaky_calls = _failing_calls({2})
        base, (base_step,) = self._run(clean, [("execute_action", _STEP)])
        result, (step,) = self._run(flaky, [("execute_action", _STEP)])
        first, again = step["evaluations"]
        self.assertFalse(first["valid"])
        self.assertTrue(again["valid"])
        self.assertTrue(again["nonfinite_retry"])
        self.assertEqual(again["retry_of_eval_id"], first["eval_id"])
        self.assertEqual(again["x"], first["x"])
        self.assertEqual(again["value"], base_step["evaluations"][0]["value"])
        # The decision is settled on the re-measured value: same radius
        # transition, same incumbent, one more evaluation spent.
        self.assertEqual(step["search_scale"], base_step["search_scale"])
        self.assertEqual(step["improved"], base_step["improved"])
        self.assertEqual(step["f_best"], base_step["f_best"])
        self.assertEqual(result.nfev, base.nfev + 1)
        self.assertEqual(flaky_calls["n"], result.nfev)
        ledger = result.history
        self.assertEqual(len(ledger), result.nfev)
        self.assertEqual([r["status"] for r in ledger[1:]], ["invalid", "ok"])
        self.assertEqual(ledger[1]["x"], ledger[2]["x"])

    def test_the_per_tool_surface_remeasures_the_same_way(self):
        flaky, _ = _failing_calls({2})
        arguments = {**_STEP["parameters"], "purpose": "exploit", "rationale": "same step"}
        _, (step,) = self._run(flaky, [("act_direction_step", arguments)],
                               task_action_surface="per_tool")
        self.assertTrue(step["ok"], step)
        self.assertEqual([e["valid"] for e in step["evaluations"]], [False, True])

    def test_a_persistent_failure_stops_further_remeasurements(self):
        # Every call after the first fails: the first failure is re-measured
        # and fails again, after which the evidence says failures are the
        # points', and each later invalid value costs one evaluation.
        fun, _ = _failing_calls(set(range(2, 100)), bad=float("inf"))
        result, (first, second) = self._run(fun, [("execute_action", _STEP)] * 2)
        self.assertEqual([e["valid"] for e in first["evaluations"]], [False, False])
        self.assertEqual(len(second["evaluations"]), 1)
        self.assertEqual(result.nfev, 4)

    def test_a_remeasurement_counts_toward_the_invalid_limit_honestly(self):
        fun, _ = _failing_calls(set(range(2, 100)))
        result, _ = self._run(fun, [("execute_action", _STEP)] * 6, invalid_eval_limit=2)
        self.assertEqual(result.status, 4)
        self.assertEqual(result.nfev, 3)

    def test_no_remeasurement_without_budget(self):
        # The failure spent the last evaluation: nothing is left to re-measure with.
        fun, _ = _failing_calls({2})
        result, (step,) = self._run(fun, [("execute_action", _STEP)], maxfev=2)
        self.assertEqual(len(step["evaluations"]), 1)
        self.assertEqual(result.nfev, 2)

    def test_a_remeasurement_truncates_the_rest_of_a_batch(self):
        fun, _ = _failing_calls({2})
        poll = {"tool": "poll_set", "parameters": {"basis": "maximal_positive", "count": 2},
                "purpose": "geometry", "rationale": "probe"}
        result, (step,) = self._run(fun, [("execute_action", poll)], maxfev=3)
        self.assertEqual(len(step["evaluations"]), 2)
        self.assertTrue(step["evaluations"][1]["nonfinite_retry"])
        self.assertEqual(step["truncated_from"], 2)
        self.assertEqual(result.nfev, 3)

    def test_failure_caching_answers_instead_of_a_remeasurement(self):
        fun, _ = _failing_calls({2})
        _, (step,) = self._run(fun, [("execute_action", _STEP)],
                               objective_noise="none", cache_invalid_evaluations=True)
        self.assertEqual(len(step["evaluations"]), 1)

    def test_campaign_steps_are_left_to_their_method(self):
        # A poll sweep handles an invalid value by its own rule (an
        # inconclusive sweep); the single-step re-measurement does not apply.
        fun, _ = _failing_calls({3})
        result, (sweep,) = self._run(fun, [("run_poll_sweep", {"max_evaluations": 4})])
        self.assertEqual(sweep["evaluations"], 4)
        failed = [r["x"] for r in result.history if r["status"] == "invalid"]
        self.assertEqual(len(failed), 1)
        self.assertEqual(sum(1 for r in result.history if r["x"] == failed[0]), 1)

    def test_the_trust_region_reads_the_remeasurement_as_evidence(self):
        from nexteval.engine.history import nonfinite_evidence

        fun, _ = _failing_calls({2})
        result, _ = self._run(fun, [("execute_action", _STEP)])
        records = [types.SimpleNamespace(x=np.asarray(r["x"]), valid=r["status"] == "ok")
                   for r in result.history]
        evidence = nonfinite_evidence(records)
        self.assertEqual((evidence.transient, evidence.persistent), (1, 0))


class FiniteRunsUntouched(unittest.TestCase):
    def test_tame_run_reports_zero_invalid_and_no_backoff(self):
        weights = np.logspace(0.0, 3.0, 3)
        shift = np.linspace(-0.4, 0.7, 3)

        def f(x):
            z = np.asarray(x, dtype=float) - shift
            return float(np.dot(weights * z, z)) + 2.5

        result = reference_solve(f, shift + 0.6, {"maxfev": 80,
                                        "rhoend": 1e-12, "rhoend_restarts": 3,
                                        "seed": 0, "trace": "trajectory"})
        for c in _campaign_events(result):
            if c["kind"] != "run_trust_region":
                continue
            self.assertEqual((c.get("summary") or {}).get("invalid_evaluations", 0), 0)
            for step in c.get("steps", ()):
                if isinstance(step, dict):
                    self.assertNotIn("invalid_backoff", step)


if __name__ == "__main__":
    unittest.main()
