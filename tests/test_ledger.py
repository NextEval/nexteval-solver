"""Behavioral tests for the mechanical evaluated ledger (required tests 1-3)."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nexteval.engine.budget import BudgetLedger
from nexteval.engine.history import OptimizationHistory
from nexteval.engine.objective import ObjectiveInvoker
from nexteval.engine.transaction import EvaluationTransaction
from tests.reference_controllers import reference_minimize, reference_solve


class LedgerImmutabilityTests(unittest.TestCase):
    """Committed ledger records are mechanical evidence: frozen, independent."""

    def _make_transaction(self, fun, *, dimension: int = 2, maxfev: int = 10):
        history = OptimizationHistory()
        budget = BudgetLedger(maxfev)
        transaction = EvaluationTransaction(
            ObjectiveInvoker(fun, (), dimension),
            budget,
            history,
            lambda kind, payload: None,
            cache_evaluations=True,
        )
        return transaction, history, budget

    def test_committed_records_are_frozen_independent_copies(self) -> None:
        transaction, history, budget = self._make_transaction(lambda x: float(x @ x))
        proposed = np.array([1.0, 2.0])
        outcome = transaction.commit(proposed, decision_id=1, source_tool="test")

        self.assertFalse(outcome.record.x.flags.writeable)
        with self.assertRaises(ValueError):
            outcome.record.x[0] = 99.0
        with self.assertRaises(ValueError):
            history.records[0].x[:] = 99.0
        # Mutating the proposer's own array after commit cannot rewrite the ledger.
        proposed[:] = 777.0
        np.testing.assert_array_equal(history.records[0].x, [1.0, 2.0])
        self.assertEqual(budget.nfev, len(history))

    def test_objective_mutating_its_input_cannot_change_committed_point(self) -> None:
        def vandal(x: np.ndarray) -> float:
            value = float(x @ x)
            x[:] = -123.0  # The invoker hands fun a private copy.
            return value

        transaction, history, budget = self._make_transaction(vandal)
        outcome = transaction.commit(np.array([1.0, 2.0]), decision_id=1, source_tool="test")
        np.testing.assert_array_equal(outcome.record.x, [1.0, 2.0])
        self.assertEqual(outcome.record.value, 5.0)

        # Duplicate cache and incumbent derivation still work over frozen arrays.
        second = transaction.commit(np.array([1.0, 2.0]), decision_id=2, source_tool="test")
        self.assertTrue(second.cache_hit)
        self.assertEqual(budget.nfev, 1)
        self.assertEqual(len(history), 1)
        best = history.best()
        np.testing.assert_array_equal(best.x, [1.0, 2.0])
        self.assertEqual([record.eval_id for record in history.records], [1])

    def test_solve_with_input_mutating_objective_keeps_ledger_faithful(self) -> None:
        def vandal(x: np.ndarray) -> float:
            value = float(x @ x)
            x[:] = 0.0
            return value

        result = reference_minimize(
            vandal,
            np.array([1.0, 2.0]),
            options={"maxfev": 10, "trace": "off", "return_evaluation_history": True},
        )
        self.assertEqual(result.nfev, result.ledger_length)
        self.assertEqual(
            [record["eval_id"] for record in result.history],
            list(range(1, result.nfev + 1)),
        )
        for record in result.history:
            if record["status"] == "ok":
                point = np.asarray(record["x"])
                self.assertAlmostEqual(record["value"], float(point @ point))


class LedgerInvariantTests(unittest.TestCase):

    def test_objective_exception_creates_one_ordered_attempt_record(self) -> None:
        def objective(x: np.ndarray) -> float:
            if abs(float(x[0]) - 1.0) > 1e-12:
                raise RuntimeError("boom")
            return 4.0

        with tempfile.TemporaryDirectory() as directory:
            result = reference_minimize(
                objective,
                np.array([1.0]),
                options={"maxfev": 8, "invalid_eval_limit": 3, "run_dir": directory, "trace": "trajectory",
                         "return_evaluation_history": True},
            )
            self.assertEqual(result.status, 4)
            self.assertEqual(result.nfev, result.ledger_length)
            invalid = [record for record in result.history if record["status"] == "invalid"]
            self.assertEqual(len(invalid), 3)
            for record in invalid:
                self.assertIn("RuntimeError: boom", record["error"])
                self.assertEqual(len(record["x"]), 1)
            events = [
                json.loads(line)
                for line in (Path(result.trace_path) / "events.jsonl").read_text().splitlines()
            ]
            evaluations = [event for event in events if event["type"] == "evaluation"]
            self.assertEqual(len(evaluations), result.nfev)
            self.assertEqual(
                [event["payload"]["eval_id"] for event in evaluations],
                list(range(1, result.nfev + 1)),
            )

    def test_non_finite_return_is_recorded_and_consumes_budget(self) -> None:
        calls = 0

        def objective(x: np.ndarray) -> float:
            nonlocal calls
            calls += 1
            return float("inf") if calls > 1 else 2.0

        result = reference_minimize(
            objective,
            np.array([0.5]),
            options={"maxfev": 6, "invalid_eval_limit": 2, "trace": "off",
                     "return_evaluation_history": True},
        )
        self.assertEqual(result.status, 4)
        self.assertEqual(result.nfev, calls)
        self.assertEqual(result.nfev, result.ledger_length)
        invalid = [record for record in result.history if record["status"] == "invalid"]
        self.assertEqual(len(invalid), 2)
        self.assertIn("non-finite", invalid[0]["error"])

    def test_interrupt_commits_record_and_trace_before_propagating(self) -> None:
        calls = 0

        def objective(x: np.ndarray) -> float:
            nonlocal calls
            calls += 1
            if calls == 3:
                raise KeyboardInterrupt
            return float(x @ x)

        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(KeyboardInterrupt):
                reference_minimize(
                    objective,
                    np.array([1.0, 2.0]),
                    options={"maxfev": 10, "run_dir": directory, "trace": "trajectory"},
                )
            run_path = next(Path(directory).iterdir())
            events = [
                json.loads(line)
                for line in (run_path / "events.jsonl").read_text().splitlines()
            ]
            evaluations = [event for event in events if event["type"] == "evaluation"]
            self.assertEqual(len(evaluations), 3)
            self.assertEqual(evaluations[-1]["payload"]["status"], "interrupted")
            self.assertIn("KeyboardInterrupt", evaluations[-1]["payload"]["error"])
            summary = json.loads((run_path / "summary.json").read_text())
            self.assertEqual(summary["status"], -2)
            self.assertEqual(summary["nfev"], 3)
            self.assertEqual(summary["ledger_length"], 3)


class ReturnedHistoryIsJsonTests(unittest.TestCase):
    """``result.history`` is an output surface and must be strict JSON.

    ``EvaluationRecord.to_dict`` keeps a non-finite value as the float it
    was. The trace and ``summary.json`` were already converted, but the
    returned list went out raw, so ``json.dumps(result.history)`` emitted
    bare ``NaN`` tokens: readable by Python, rejected by every strict
    RFC-8259 parser a harness might use downstream. The convention is
    ``EvalView``'s -- non-finite becomes ``None`` -- so the ``value is not
    None`` filter callers already write keeps working.
    """

    class NonFinite:
        """Returns NaN, +Inf and -Inf on a fixed schedule."""

        def __init__(self):
            self.calls = 0

        def __call__(self, x):
            self.calls += 1
            if self.calls % 4 == 0:
                return float("nan")
            if self.calls % 7 == 0:
                return float("inf")
            if self.calls % 11 == 0:
                return float("-inf")
            return float(np.dot(x, x))

    def _run(self, directory, **extra):
        return reference_minimize(
            self.NonFinite(), np.array([1.0, 2.0, 0.5]),
            options={"maxfev": 24, "seed": 5, "return_evaluation_history": True,
                     "invalid_eval_limit": 99, "run_dir": directory,
                     "trace": "trajectory", **extra},
        )

    def test_the_returned_history_is_strict_json(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self._run(directory)
        self.assertTrue(
            any(record["status"] == "invalid" for record in result.history),
            "the fixture must actually produce non-finite returns",
        )
        json.dumps(result.history, allow_nan=False)

    def test_a_non_finite_value_reads_as_none_not_a_bare_float(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self._run(directory)
        invalid = [record for record in result.history
                   if record["status"] == "invalid"]
        self.assertTrue(invalid)
        for record in invalid:
            self.assertIsNone(record["value"])

    def test_the_value_that_came_back_is_still_named_in_the_error(self):
        """None is a serialization choice, not a loss of evidence."""

        with tempfile.TemporaryDirectory() as directory:
            result = self._run(directory)
        errors = " ".join(
            record["error"] or "" for record in result.history
            if record["status"] == "invalid"
        )
        self.assertIn("non-finite", errors)
        self.assertIn("nan", errors.lower())

    def test_the_filter_callers_write_keeps_working(self):
        """``value is not None`` must select exactly the usable records."""

        with tempfile.TemporaryDirectory() as directory:
            result = self._run(directory)
        usable = [record for record in result.history
                  if record["value"] is not None]
        self.assertTrue(usable)
        self.assertEqual({record["status"] for record in usable}, {"ok"})
        self.assertEqual(result.fun,
                         min(record["value"] for record in usable))

    def test_the_trace_keeps_the_archival_form(self):
        """The trace is unchanged: it still names WHICH non-finite it was."""

        with tempfile.TemporaryDirectory() as directory:
            result = self._run(directory)
            events = [
                json.loads(line) for line in
                (Path(result.trace_path) / "events.jsonl").read_text().splitlines()
            ]
        values = {event["payload"]["value"] for event in events
                  if event["type"] == "evaluation"
                  and event["payload"]["status"] == "invalid"}
        self.assertIn("NaN", values)

    def test_finite_values_are_still_plain_floats(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self._run(directory)
        ok = [record for record in result.history if record["status"] == "ok"]
        self.assertTrue(ok)
        for record in ok:
            self.assertIsInstance(record["value"], float)

    def test_the_task_agent_mode_agrees(self):
        """Both runner paths assign history through the same helper."""

        with tempfile.TemporaryDirectory() as directory:
            result = reference_solve(
                self.NonFinite(), np.array([1.0, 2.0, 0.5]),
                options={"maxfev": 24, "seed": 5, "return_evaluation_history": True,
                         "invalid_eval_limit": 99, "run_dir": directory,
                         "trace": "trajectory"},
            )
        json.dumps(result.history, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
