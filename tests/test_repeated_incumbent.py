"""A re-measured incumbent stays in the sample that is built around it.

With the evaluation cache off a repeated point is measured again, and the
incumbent is the lowest valid value over ALL measurements, so under noise it
can be a later measurement of a point the ledger already holds. A distinct
sample that kept the first measurement of every point would leave that
incumbent out of the interpolation set centred on it, and every later
``run_trust_region`` would end in ``method_error`` with nothing evaluated.

Offline and deterministic: the "noise" is scripted.
"""
from __future__ import annotations

import dataclasses
import tempfile
import unittest

import numpy as np

from nexteval.engine.history import EvaluationRecord, OptimizationHistory
from nexteval.engine.method_book import MethodBook
from nexteval.engine.methods import (
    MethodContext,
    MethodStep,
    TrustRegionMethod,
    _incumbent_id,
    _valid_views,
    analysis_scale,
)
from nexteval.engine.services import NumericsProvider
from nexteval.engine.snapshot import build_ledger_view
from nexteval.numerics.structure import quadratic_consistency
from tests.test_campaigns import Recorder, _events, _run
from tests.util import make_snapshot


class Remeasured:
    """``x @ x`` on the first visit to a point, a scripted value afterwards.

    ``better`` returns less than everything measured so far, so the new
    measurement becomes the incumbent; ``equal`` repeats the first value;
    ``worse`` exceeds it.
    """

    def __init__(self, repeat: str = "better") -> None:
        self.repeat = repeat
        self.first: dict[bytes, float] = {}
        self.lowest = float("inf")

    def __call__(self, x):
        key = np.ascontiguousarray(x, dtype=np.float64).tobytes()
        if key not in self.first:
            value = self.first[key] = float(x @ x)
        elif self.repeat == "better":
            value = self.lowest - 0.5
        elif self.repeat == "equal":
            value = self.first[key]
        else:
            value = self.first[key] + 1.0
        self.lowest = min(self.lowest, value)
        return value


def _history(rows) -> OptimizationHistory:
    """Ledger from ``(x, value)`` rows; a non-finite value is an invalid record."""

    history = OptimizationHistory()
    for index, (point, value) in enumerate(rows, start=1):
        finite = value is not None and np.isfinite(value)
        history.append(EvaluationRecord(
            eval_id=index, decision_id=index - 1, x=np.asarray(point, dtype=float),
            value=None if value is None else float(value),
            status="ok" if finite else "invalid", source_tool="test", wall_time=0.0,
        ))
    return history


def _snapshot(rows, *, radius: float = 1.0):
    snapshot = make_snapshot(_history(rows), dimension=len(rows[0][0]), radius=radius)
    numerics = NumericsProvider()
    snapshot = dataclasses.replace(snapshot, numerics=numerics)
    numerics.bind(snapshot)
    return snapshot


def _ids(views) -> list[int]:
    return [int(view.eval_id) for view in views]


#: Point 2 is measured again as 4, and the second measurement is the lowest.
REMEASURED_BEST = [([0.0, 0.0], 1.0), ([1.0, 0.0], 2.0), ([0.0, 1.0], 2.5), ([1.0, 0.0], 0.5)]


class DistinctViewTests(unittest.TestCase):
    def distinct(self, rows):
        return build_ledger_view(_history(rows).records).distinct()

    def test_without_repeats_it_is_the_unique_view(self):
        rows = [([0.0, 0.0], 3.0), ([1.0, 0.0], 1.0), ([0.0, 1.0], 2.0)]
        ledger = build_ledger_view(_history(rows).records)
        self.assertEqual(_ids(ledger.distinct()), _ids(ledger.valid(unique=True)))
        self.assertEqual(_ids(ledger.distinct()), [1, 2, 3])

    def test_a_worse_or_equal_repeat_keeps_the_first_measurement(self):
        for repeat in (1.0, 5.0):
            with self.subTest(repeat=repeat):
                views = self.distinct([([0.0, 0.0], 1.0), ([1.0, 0.0], 2.0),
                                       ([0.0, 0.0], repeat)])
                self.assertEqual(_ids(views), [1, 2])
                self.assertEqual(views[0].value, 1.0)

    def test_the_incumbent_represents_its_own_point_in_place(self):
        ledger = build_ledger_view(_history(REMEASURED_BEST).records)
        views = ledger.distinct()
        # Same points in the same order; only the representative changed.
        self.assertEqual(_ids(views), [1, 4, 3])
        self.assertEqual(_ids(ledger.valid(unique=True)), [1, 2, 3])
        self.assertEqual(ledger.best().eval_id, 4)
        self.assertEqual(views[1].value, 0.5)
        np.testing.assert_array_equal(
            [view.x for view in views], [view.x for view in ledger.valid(unique=True)])

    def test_the_lowest_of_several_measurements_represents_the_incumbent(self):
        views = self.distinct([([0.0, 0.0], 1.0), ([0.0, 0.0], 0.9), ([1.0, 0.0], 2.0),
                               ([0.0, 0.0], 0.2), ([0.0, 0.0], 0.6)])
        self.assertEqual(_ids(views), [4, 3])

    def test_a_better_repeat_elsewhere_keeps_the_first_measurement(self):
        # Point 2 improves on its own first value but is not the incumbent.
        views = self.distinct([([0.0, 0.0], 1.0), ([1.0, 0.0], 5.0), ([1.0, 0.0], 3.0)])
        self.assertEqual(_ids(views), [1, 2])
        self.assertEqual(views[1].value, 5.0)

    def test_a_nonfinite_measurement_never_represents_a_point(self):
        views = self.distinct([([0.0, 0.0], float("nan")), ([1.0, 0.0], 2.0),
                               ([0.0, 0.0], 1.0), ([0.0, 0.0], float("inf")),
                               ([1.0, 0.0], None)])
        self.assertEqual(_ids(views), [2, 3])
        self.assertTrue(all(view.valid for view in views))

    def test_no_valid_measurement_gives_an_empty_view(self):
        self.assertEqual(self.distinct([([0.0, 0.0], float("nan"))]), ())

    def test_the_ledger_view_still_holds_every_measurement(self):
        ledger = build_ledger_view(_history(REMEASURED_BEST).records)
        ledger.distinct()
        self.assertEqual(_ids(ledger.records()), [1, 2, 3, 4])
        self.assertEqual(_ids(ledger.valid(unique=False)), [1, 2, 3, 4])
        self.assertEqual([view.value for view in ledger.records()], [1.0, 2.0, 2.5, 0.5])


class InterpolationSetTests(unittest.TestCase):
    def method(self, snapshot, book=None, **params):
        context = MethodContext(dimension=snapshot.dimension, rhoend=1e-10,
                                initial_radius=1.0, max_step_multiplier=100.0,
                                rng=np.random.default_rng(0))
        method = TrustRegionMethod(params, context)
        method.start(snapshot, MethodBook() if book is None else book)
        return method

    def test_the_views_contain_the_incumbent(self):
        snapshot = _snapshot(REMEASURED_BEST)
        views = _valid_views(snapshot)
        self.assertEqual(list(views), [1, 4, 3])
        self.assertIn(_incumbent_id(snapshot), views)

    def test_the_set_is_centred_on_the_incumbent_measurement(self):
        snapshot = _snapshot(REMEASURED_BEST)
        method = self.method(snapshot)
        step = method.next(snapshot)
        self.assertIsInstance(step, MethodStep)
        points, values, ids = method._set(snapshot)
        self.assertEqual(sorted(ids), [1, 3, 4])
        centre = ids.index(_incumbent_id(snapshot))
        np.testing.assert_array_equal(points[centre], snapshot.x_best)
        self.assertEqual(values[centre], snapshot.f_best)
        # One row per point: the first measurement of the centre is not a
        # second, coincident interpolation point.
        self.assertEqual(len({point.tobytes() for point in points}), len(points))

    def test_a_saved_set_follows_the_point_to_its_new_representative(self):
        book = MethodBook()
        book.put("trust_region", {"delta": 1.0, "rho": 1.0, "hessian": None,
                                  "y_ids": [1, 2, 3], "center_eval_id": 1})
        snapshot = _snapshot(REMEASURED_BEST)
        method = self.method(snapshot, book, continuation="resume")
        self.assertTrue(method.resumed)
        self.assertIsInstance(method.next(snapshot), MethodStep)
        _, values, ids = method._set(snapshot)
        self.assertEqual(sorted(ids), [1, 3, 4])
        self.assertEqual(values[ids.index(4)], snapshot.f_best)

    def test_a_saved_centre_that_was_a_later_measurement_still_re_anchors(self):
        # The campaign ended centred on measurement 4; another method then
        # moved the incumbent far away, so point 2/4 is represented by its
        # first measurement again and the saved id is not a view key.
        rows = [*REMEASURED_BEST, ([40.0, 0.0], 0.1)]
        book = MethodBook()
        book.put("trust_region", {"delta": 1.0, "rho": 1.0, "hessian": None,
                                  "y_ids": [4, 1, 3], "center_eval_id": 4})
        snapshot = _snapshot(rows)
        self.assertEqual(list(_valid_views(snapshot)), [1, 2, 3, 5])
        method = self.method(snapshot, book, continuation="resume")
        self.assertTrue(method.reanchored)
        self.assertEqual(method.y_ids, [5])


class SharedSampleTests(unittest.TestCase):
    def test_the_sample_holds_the_incumbent_value_at_the_incumbent(self):
        snapshot = _snapshot(REMEASURED_BEST)
        points, values = snapshot.numerics.sample()
        np.testing.assert_array_equal(points[0], snapshot.x_best)
        self.assertEqual(values[0], snapshot.f_best)
        self.assertEqual(snapshot.numerics.distinct_count(), 3)
        np.testing.assert_array_equal(
            sorted(map(tuple, points)), [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0)])

    def test_the_sample_agrees_with_the_campaign_views(self):
        snapshot = _snapshot(REMEASURED_BEST)
        points, values = snapshot.numerics.sample()
        by_point = {view.x.tobytes(): view.value for view in _valid_views(snapshot).values()}
        self.assertEqual({point.tobytes(): value for point, value in zip(points, values)},
                         by_point)

    def test_the_whole_sample_check_sees_the_incumbent_value(self):
        # Eight points of one exact quadratic; the ninth measurement repeats
        # one of them far below that quadratic and is the incumbent.
        grid = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 0.0],
                [0.0, -1.0], [2.0, 1.0], [1.0, 2.0]]
        rows = [(x, 1.0 + float(np.dot(x, x))) for x in grid] + [([1.0, 1.0], -0.5)]
        snapshot = _snapshot(rows)
        self.assertEqual(snapshot.f_best, -0.5)
        points, values = snapshot.numerics.sample()
        analysis = quadratic_consistency(points, values, snapshot.x_best,
                                         analysis_scale(snapshot), radius=snapshot.radius)
        self.assertTrue(analysis.checked)
        self.assertFalse(analysis.consistent)


COORDINATE = ("run_coordinate_search", {"max_evaluations": 7})


class RepeatedIncumbentCampaignTests(unittest.TestCase):
    """Through the gateway, the campaign path and the evaluation transaction."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="nexteval-repeated-incumbent-")
        self.addCleanup(directory.cleanup)
        self.run_dir = directory.name

    def solve(self, calls, repeat="better", **options):
        runner = Recorder(calls)
        result, counting = _run(runner, Remeasured(repeat), [0.0, 1.0], rhobeg=1.0,
                                cache_evaluations=False, run_dir=self.run_dir, **options)
        self.assertIsNone(result.runner_error)
        self.assertEqual(len(runner.results), len(calls))
        evaluations = [e["payload"] for e in _events(result) if e["type"] == "evaluation"]
        # Every real call is one ledger record, repeats included.
        self.assertEqual(result.nfev, counting.calls)
        self.assertEqual(result.nfev, result.ledger_length)
        self.assertEqual([e["eval_id"] for e in evaluations], list(range(1, result.nfev + 1)))
        return result, runner.results, evaluations

    def assert_remeasured_incumbent(self, evaluations, first, later):
        """``later`` re-measured the point of ``first`` and is the lowest value."""

        by_id = {e["eval_id"]: e for e in evaluations}
        self.assertEqual(by_id[first]["x"], by_id[later]["x"])
        self.assertLess(by_id[later]["value"], by_id[first]["value"])
        self.assertEqual(min(evaluations, key=lambda e: e["value"])["eval_id"], later)

    def test_the_campaign_before_it_re_measures_a_point_as_the_incumbent(self):
        _, reports, evaluations = self.solve([COORDINATE])
        self.assertEqual(reports[0]["evaluations"], 7)
        self.assert_remeasured_incumbent(evaluations[:8], first=4, later=8)
        self.assertEqual(evaluations[3]["value"], 4.0)
        self.assertEqual(evaluations[7]["value"], -0.5)
        self.assertFalse(any(step["cache_hit"] for step in reports[0]["steps"]))

    def test_trust_region_runs_from_a_remeasured_incumbent(self):
        for continuation in ("reset", "auto", "resume"):
            with self.subTest(continuation=continuation):
                result, reports, evaluations = self.solve([
                    COORDINATE,
                    ("run_trust_region", {"max_evaluations": 4,
                                          "continuation": continuation}),
                ])
                self.assert_remeasured_incumbent(evaluations[:8], first=4, later=8)
                report = reports[1]
                self.assertTrue(report["ok"], report)
                self.assertNotEqual(report["stop_reason"], "method_error", report)
                self.assertEqual(report["evaluations"], 4)
                self.assertEqual(report["f_best_before"], -0.5)
                self.assertEqual(result.nfev, 1 + 7 + 4)
                # The repeat was measured twice and both values are kept.
                self.assertEqual([evaluations[3]["value"], evaluations[7]["value"]],
                                 [4.0, -0.5])

    def test_a_saved_trust_region_resumes_after_its_point_was_remeasured(self):
        for continuation in ("auto", "resume"):
            with self.subTest(continuation=continuation):
                result, reports, evaluations = self.solve([
                    ("run_trust_region", {"max_evaluations": 3}),
                    ("run_coordinate_search", {"max_evaluations": 12}),
                    ("run_trust_region", {"max_evaluations": 4,
                                          "continuation": continuation}),
                ])
                before = evaluations[: 1 + 3 + reports[1]["evaluations"]]
                lowest = min(before, key=lambda e: e["value"])
                earlier = [e for e in before if e["x"] == lowest["x"]
                           and e["eval_id"] < lowest["eval_id"]]
                self.assertTrue(earlier, "the scripted run must re-measure its incumbent")
                report = reports[2]
                self.assertTrue(report["ok"], report)
                self.assertNotEqual(report["stop_reason"], "method_error", report)
                self.assertTrue(report["summary"]["resumed"])
                # The incumbent's value is far below the quadratic the first
                # measurements lie on, so the whole-sample check must not
                # stop the campaign as "consistent" before it spends anything.
                self.assertNotEqual(report["stop_reason"], "quadratic_consistent", report)
                self.assertEqual(report["evaluations"], 4)
                # The saved set is centred on the incumbent measurement and
                # holds its point once, not also as its first measurement.
                saved = report["continuation"]
                self.assertEqual(saved["center_eval_id"], lowest["eval_id"])
                self.assertIn(lowest["eval_id"], saved["y_ids"])
                self.assertFalse({e["eval_id"] for e in earlier} & set(saved["y_ids"]))

    def test_a_repeat_that_is_not_better_changes_nothing(self):
        for repeat in ("equal", "worse"):
            with self.subTest(repeat=repeat):
                _, reports, evaluations = self.solve([
                    COORDINATE,
                    ("run_trust_region", {"max_evaluations": 4, "continuation": "reset"}),
                ], repeat=repeat)
                self.assertEqual(evaluations[3]["x"], evaluations[7]["x"])
                # The incumbent is still a first measurement: point 5.
                self.assertEqual(min(evaluations[:8], key=lambda e: e["value"])["eval_id"], 5)
                self.assertTrue(reports[1]["ok"], reports[1])
                self.assertNotEqual(reports[1]["stop_reason"], "method_error")
                self.assertEqual(reports[1]["f_best_before"], 0.0)


if __name__ == "__main__":
    unittest.main()
