"""Evidence-scope contracts for unsuccessful polls and unvalidated fits.

Grounded in an observed episode on a curved valley: the agent narrated an exactly
determined quadratic as trusted through negative realized ratios, spent a
fifth of the budget on a complete unsuccessful axis poll whose result read
as generic stationarity evidence, and had no surfaced way to inspect the
successful-displacement tangent/rotation evidence already in the ledger.

Contracts pinned here (all identity-free, dimension- and budget-generic):

(1) `no_descent_evidence` carries an `evidence_scope` naming the realized
    basis and finite length — basis-specific, scale-specific, never
    generic stationarity.
(2) A COMPLETE unsuccessful poll lists `post_no_descent_options`
    (inspect directional_evidence; model_aligned / orthogonal_random
    poll; last_successful_step / custom direction; smaller length) and
    chooses NONE of them. `directional_evidence` exposes a mechanical
    `successful_displacements` block: unit displacement sequence between
    successive incumbents, tangent estimate, turn cosines, axis
    alignment.
(3) A usable fit with no LOO folds class-attributed recent realized
    ratios into its credibility: weak/negative -> contradicted; none ->
    unvalidated; all acceptable -> ratio-consistent. Never "trusted".
"""
from __future__ import annotations

import unittest

import numpy as np

from tests.test_catalog_tool_quality import _RecordingRunner, _minimize, _sphere
from tests.test_catalog_tools import make_catalog_snapshot


def _decisions(entries):
    """entries: (tool, parameters, ratio, kernel_realized_model_class, improved)."""

    recent = [
        {
            "decision_id": i,
            "tool": tool,
            "parameters": params,
            "ratio": ratio,
            "model_class": model_class,
            "improved": improved,
        }
        for i, (tool, params, ratio, model_class, improved) in enumerate(
            entries, start=1
        )
    ]
    return {
        "total_decisions": len(recent),
        "window": len(recent),
        "rejected_decisions": 0,
        "by_tool": {},
        "recent": recent,
        "last_rejected": None,
    }


def _local_model(snapshot):
    return dict(snapshot.diagnostic("local_model"))


class CredibilityRatioDynamicsTests(unittest.TestCase):
    """(3): no-LOO credibility must reflect realized ratios, mechanically."""

    def test_no_ratios_yet_is_unvalidated_not_trusted(self) -> None:
        snapshot, _ = make_catalog_snapshot()
        quadratic = _local_model(snapshot)["quadratic"]
        self.assertEqual(quadratic["predictive_evidence"], "none")
        self.assertEqual(list(quadratic["recent_realized_ratios"]), [])
        self.assertTrue(
            quadratic["credibility"].startswith("interpolation_unvalidated"),
            quadratic["credibility"],
        )
        self.assertIn("NOT predictive", quadratic["credibility"])

    def test_negative_ratio_or_rejection_contradicts_the_interpolant(self) -> None:
        snapshot, _ = make_catalog_snapshot(
            decisions=_decisions(
                [
                    ("model_step", {"model": "quadratic"}, 0.9, "quadratic", True),
                    ("model_step", {"model": "quadratic"}, -0.22, "quadratic", False),
                ]
            )
        )
        quadratic = _local_model(snapshot)["quadratic"]
        self.assertEqual(list(quadratic["recent_realized_ratios"]), [0.9, -0.22])
        self.assertTrue(
            quadratic["credibility"].startswith("interpolation_contradicted"),
            quadratic["credibility"],
        )

    def test_weak_positive_ratio_is_accepted_not_calibrated(self) -> None:
        # eta_low is a step-control threshold, not predictive consistency:
        # a kernel-accepted 0.15 must read as acceptance, never calibration.
        snapshot, _ = make_catalog_snapshot(
            decisions=_decisions(
                [("model_step", {"model": "quadratic"}, 0.15, "quadratic", True)]
            )
        )
        quadratic = _local_model(snapshot)["quadratic"]
        self.assertTrue(
            quadratic["credibility"].startswith(
                "interpolation_kernel_accepted_recently"
            ),
            quadratic["credibility"],
        )
        self.assertIn("not predictive calibration", quadratic["credibility"])

    def test_accepted_ratios_never_read_as_trusted(self) -> None:
        snapshot, _ = make_catalog_snapshot(
            decisions=_decisions(
                [
                    ("model_step", {"model": "quadratic"}, 0.61, "quadratic", True),
                    ("model_step", {"model": "quadratic"}, 0.92, "quadratic", True),
                ]
            )
        )
        quadratic = _local_model(snapshot)["quadratic"]
        self.assertTrue(
            quadratic["credibility"].startswith(
                "interpolation_kernel_accepted_recently"
            ),
            quadratic["credibility"],
        )
        self.assertNotIn("trusted", quadratic["credibility"])
        self.assertNotIn("reliable", quadratic["credibility"])

    def test_auto_attribution_survives_a_later_class_switch(self) -> None:
        # The kernel realized diagonal_quadratic for an auto step; by
        # observation time the selected class is quadratic. The ratio must
        # stay with the class realized AT SETTLEMENT, never move to the
        # class selected now.
        snapshot, _ = make_catalog_snapshot(
            decisions=_decisions(
                [("model_step", {"model": "auto"}, -0.5, "diagonal_quadratic", False)]
            )
        )
        payload = _local_model(snapshot)
        self.assertEqual(payload["selected_class"], "quadratic")
        self.assertEqual(list(payload["quadratic"]["recent_realized_ratios"]), [])
        self.assertTrue(
            payload["quadratic"]["credibility"].startswith(
                "interpolation_unvalidated"
            )
        )
        diagonal = payload["diagonal_quadratic"]
        if diagonal.get("predictive_evidence") == "none":
            self.assertEqual(list(diagonal["recent_realized_ratios"]), [-0.5])
            self.assertTrue(
                diagonal["credibility"].startswith("interpolation_contradicted")
            )

    def test_legacy_records_without_realized_class_stay_unattributed(self) -> None:
        snapshot, _ = make_catalog_snapshot(
            decisions=_decisions(
                [
                    ("poll_set", {"basis": "maximal_positive"}, None, None, False),
                    # Even an explicit parameter class is NOT attribution
                    # evidence without the kernel-persisted field.
                    ("model_step", {"model": "quadratic"}, -0.9, None, False),
                ]
            )
        )
        quadratic = _local_model(snapshot)["quadratic"]
        self.assertEqual(list(quadratic["recent_realized_ratios"]), [])
        self.assertTrue(
            quadratic["credibility"].startswith("interpolation_unvalidated")
        )

    def test_loo_backed_fits_keep_their_regression_narration(self) -> None:
        snapshot, _ = make_catalog_snapshot(
            decisions=_decisions(
                [("model_step", {"model": "linear"}, -0.9, "linear", False)]
            )
        )
        linear = _local_model(snapshot)["linear"]
        self.assertEqual(linear["predictive_evidence"], "loo")
        self.assertTrue(linear["credibility"].startswith("regression_with_loo"))

    def test_live_kernel_persists_the_realized_model_class(self) -> None:
        # End to end through minimize: an auto model step's settled decision
        # carries the class the kernel actually fitted.
        design = {
            "tool": "design_batch",
            "parameters": {"count": 3, "design": "maximin_lhs", "scale": 1.0},
        }
        step = {"tool": "model_step", "parameters": {"model": "auto"}}
        runner = _RecordingRunner(
            [
                ("execute_action", design),
                ("execute_action", step),
                ("read_diagnostic", {"name": "decision_log"}),
            ]
        )
        _minimize(runner, _sphere, [0.5, -0.5])
        log = runner.results[-1]["data"]
        model_steps = [
            r for r in log["recent"] if r["tool"] == "model_step"
        ]
        self.assertTrue(model_steps)
        self.assertIn(
            model_steps[-1]["model_class"],
            ("linear", "diagonal_quadratic", "quadratic"),
        )
        polls = [r for r in log["recent"] if r["tool"] != "model_step"]
        for record in polls:
            self.assertIsNone(record["model_class"])


class SuccessfulDisplacementEvidenceTests(unittest.TestCase):
    """(2): rotation/tangent evidence, mechanically from the ledger."""

    def test_displacement_sequence_tangent_and_turn(self) -> None:
        snapshot, _ = make_catalog_snapshot(
            [
                (np.array([0.0, 0.0]), 10.0),
                (np.array([1.0, 0.0]), 8.0),   # improve: disp (1, 0)
                (np.array([1.5, 0.5]), 9.0),   # not an improvement
                (np.array([2.0, 1.0]), 6.0),   # improve: disp (1, 1)
                (np.array([2.5, 2.0]), 4.0),   # improve: disp (0.5, 1)
            ]
        )
        block = dict(snapshot.diagnostic("directional_evidence"))[
            "successful_displacements"
        ]
        self.assertEqual(block["status"], "ok")
        self.assertEqual(block["count"], 3)
        units = [np.asarray(u, dtype=float) for u in block["unit_displacements"]]
        np.testing.assert_allclose(units[0], [1.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(units[1], np.array([1.0, 1.0]) / np.sqrt(2))
        np.testing.assert_allclose(
            units[2], np.array([0.5, 1.0]) / np.linalg.norm([0.5, 1.0])
        )
        turns = block["turn_cosines"]
        self.assertEqual(len(turns), 2)
        self.assertAlmostEqual(turns[0], float(units[0] @ units[1]), places=12)
        self.assertAlmostEqual(turns[1], float(units[1] @ units[2]), places=12)
        # The latest raw improving direction is always exposed.
        np.testing.assert_allclose(
            np.asarray(block["latest_successful_unit_direction"], dtype=float),
            units[2],
            atol=1e-12,
        )
        # All turns positive: the coherent tail is the whole window and the
        # RESULTANT (explicitly not a tangent estimate) covers all three.
        tail = block["coherent_tail"]
        self.assertEqual(tail["length"], 3)
        self.assertIn("resultant", tail["rule"])
        resultant = np.asarray(tail["resultant_unit"], dtype=float)
        expected = np.sum(units, axis=0)
        expected = expected / np.linalg.norm(expected)
        np.testing.assert_allclose(resultant, expected, atol=1e-12)
        self.assertAlmostEqual(
            tail["resultant_max_axis_alignment"],
            float(np.max(np.abs(resultant))),
            places=12,
        )

    def test_reversal_confines_the_resultant_to_the_latest_coherent_tail(self) -> None:
        # The observed abstract pattern: an older segment travels one
        # way, then the path reverses sharply. A windowed MEAN would point
        # into the wrong region (in one such case the pre-poll window averaged to
        # ~[0.716, 0.698] while the latest displacement was [0.409, -0.912]).
        # The reported local direction must stay with the latest coherent
        # tail — here, exactly the last displacement.
        snapshot, _ = make_catalog_snapshot(
            [
                (np.array([0.0, 0.0]), 20.0),
                (np.array([0.0, 1.0]), 15.0),   # improve: (0, 1)
                (np.array([0.0, 2.0]), 11.0),   # improve: (0, 1)
                (np.array([0.409, 1.088]), 5.0),  # improve: ~(0.409, -0.912)
            ]
        )
        block = dict(snapshot.diagnostic("directional_evidence"))[
            "successful_displacements"
        ]
        units = [np.asarray(u, dtype=float) for u in block["unit_displacements"]]
        self.assertLess(block["turn_cosines"][-1], 0.0)
        tail = block["coherent_tail"]
        self.assertEqual(tail["length"], 1)
        np.testing.assert_allclose(
            np.asarray(tail["resultant_unit"], dtype=float), units[-1], atol=1e-12
        )
        np.testing.assert_allclose(
            np.asarray(block["latest_successful_unit_direction"], dtype=float),
            units[-1],
            atol=1e-12,
        )
        # And a naive mean of the window would NOT equal the reported
        # direction — the wrong-quadrant hazard this contract prevents.
        mean = np.mean(units, axis=0)
        mean = mean / np.linalg.norm(mean)
        self.assertLess(
            float(mean @ np.asarray(tail["resultant_unit"], dtype=float)), 0.99
        )

    def test_insufficient_history_is_reported_not_invented(self) -> None:
        snapshot, _ = make_catalog_snapshot([(np.zeros(2), 1.0)])
        payload = dict(snapshot.diagnostic("directional_evidence"))
        block = payload["successful_displacements"]
        self.assertEqual(block["status"], "insufficient_evidence")
        self.assertEqual(block["count"], 0)


class SweepEvidenceScopeTests(unittest.TestCase):
    """(1) + (2): scope and options on the kernel-realized sweep result."""

    _POLL = {
        "tool": "poll_set",
        "parameters": {"basis": "maximal_positive", "count": 3, "length": 1.0},
    }

    def test_complete_no_descent_carries_scope_and_options(self) -> None:
        runner = _RecordingRunner([("execute_action", dict(self._POLL))] * 2)
        _minimize(runner, _sphere, [0.0, 0.0])
        first, second = runner.results

        # An INCOMPLETE sweep asserts nothing and offers nothing.
        self.assertNotIn("post_no_descent_options", first["poll_sweep"])

        sweep = second["poll_sweep"]
        self.assertTrue(sweep["no_descent_evidence"])
        scope = sweep["evidence_scope"]
        self.assertEqual(scope["basis_realized"], "maximal_positive")
        self.assertEqual(scope["size"], sweep["size"])
        self.assertEqual(scope["length"], sweep["length"])
        statement = scope["statement"]
        self.assertIn("directions", statement)
        self.assertIn("length", statement)
        self.assertIn("not", statement.lower())

        options = sweep["post_no_descent_options"]
        joined = " ".join(options)
        self.assertIn("directional_evidence", joined)
        self.assertIn("model_aligned", joined)
        self.assertIn("last_successful_step", joined)
        self.assertIn("smaller length", joined)
        # The kernel lists choices; it never makes one.
        self.assertNotIn("chosen", joined)

    def test_nonspanning_complete_sweep_gets_scope_and_options_too(self) -> None:
        poll = {
            "tool": "poll_set",
            "parameters": {"basis": "coordinate", "count": 2, "length": 1.0},
        }
        runner = _RecordingRunner([("execute_action", poll)])
        _minimize(runner, _sphere, [0.0, 0.0])
        sweep = runner.results[0]["poll_sweep"]
        self.assertTrue(sweep["complete_unsuccessful_poll"])
        self.assertFalse(sweep["no_descent_evidence"])
        self.assertIn("evidence_scope", sweep)
        self.assertIn("post_no_descent_options", sweep)

    def test_improving_poll_offers_no_options(self) -> None:
        runner = _RecordingRunner([("execute_action", dict(self._POLL))])
        _minimize(runner, _sphere, [1.0, 1.0])
        sweep = runner.results[0]["poll_sweep"]
        self.assertTrue(sweep["invalidated_by_improvement"])
        self.assertNotIn("post_no_descent_options", sweep)


if __name__ == "__main__":
    unittest.main()
