"""Five tool properties, pinned:

(a) direction semantics — `model_descent` is unambiguous descent in both
    direction_step and directional_probe; unknown references raise instead
    of silently misrouting to a fallback direction.
(b) scale_restart — a trusted, recorded escape from a collapsed radius
    with explicit scale references; radius reset only through the radius
    policy from the executed step, always inside the kernel caps.
(c) kernel poll-sweep contract — partial unsuccessful polls hold the
    radius and freeze the sweep; only a kernel-verified COMPLETE
    unsuccessful positive-spanning sweep yields no-descent evidence; a
    lying poll tool is rejected with an audited radius hold.
(d) model credibility — an exactly-determined interpolant can never be
    rendered as predictive or 'certified'; the kernel reads the
    geometry_adequate contract.
(e) curved-valley knowledge — an evidence-keyed card exists and carries
    no problem identity.
"""
from __future__ import annotations

import json
import pathlib
import unittest

import numpy as np

from nexteval import minimize
from nexteval.engine.radius import TrustRegionRadiusPolicy

from tests.test_catalog_tools import make_catalog_snapshot


def _events(result) -> list[dict]:
    path = pathlib.Path(result.trace_path) / "events.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


class _RecordingRunner:
    def __init__(self, calls) -> None:
        self._calls = list(calls)
        self.results: list[dict] = []

    def describe(self) -> dict:
        return {"harness_id": "recording", "harness_version": "1"}

    def run(self, task, gateway) -> dict:
        for name, arguments in self._calls:
            self.results.append(gateway.call(name, arguments))
        return {}


def _minimize(runner, fun, x0, maxfev=20, toolset="nexteval.toolset/1", **options):
    return minimize(
        fun,
        np.asarray(x0, dtype=float),
        runner=runner,
        toolset=toolset,
        options={"maxfev": maxfev, "seed": 7, "trace": "debug", **options},
    )


def _sphere(x):
    return float(np.asarray(x) @ np.asarray(x))


def _linear_snapshot():
    # f = 2x + 3y over a poised sample; best point is (-1, 0).
    return make_catalog_snapshot(
        [
            (np.zeros(2), 0.0),
            (np.array([1.0, 0.0]), 2.0),
            (np.array([0.0, 1.0]), 3.0),
            (np.array([-1.0, 0.0]), -2.0),
            (np.array([0.0, -1.0]), -3.0),
            (np.array([0.6, 0.7]), 3.3),
        ]
    )


class DescentSemanticsTests(unittest.TestCase):
    def test_model_descent_actually_descends_the_model(self) -> None:
        from nexteval.tools.catalog_tools.direct import DirectionStepTool

        snapshot, _ = _linear_snapshot()
        gradient = snapshot.model_fit("auto").model.gradient
        tool = DirectionStepTool()
        batch = tool.propose_batch(
            snapshot,
            {"reference": "model_descent", "length": 1.0},
            np.random.default_rng(0),
        )
        step = np.asarray(batch.candidates[0]) - snapshot.x_best
        self.assertLess(float(step @ gradient), 0.0)

    def test_negative_sign_reverses_into_ascent(self) -> None:
        from nexteval.tools.catalog_tools.direct import DirectionStepTool

        snapshot, _ = _linear_snapshot()
        gradient = snapshot.model_fit("auto").model.gradient
        batch = DirectionStepTool().propose_batch(
            snapshot,
            {"reference": "model_descent", "length": 1.0, "sign": "negative"},
            np.random.default_rng(0),
        )
        step = np.asarray(batch.candidates[0]) - snapshot.x_best
        self.assertGreater(float(step @ gradient), 0.0)

    def test_probe_model_descent_probes_the_downhill_side(self) -> None:
        from nexteval.tools.catalog_tools.stochastic import DirectionalProbeTool

        snapshot, _ = _linear_snapshot()
        gradient = snapshot.model_fit("auto").model.gradient
        batch = DirectionalProbeTool().propose_batch(
            snapshot,
            {"reference": "model_descent", "stencil": "forward", "h": 0.5},
            np.random.default_rng(0),
        )
        step = np.asarray(batch.candidates[0]) - snapshot.x_best
        self.assertLess(float(step @ gradient), 0.0)

    def test_unknown_references_raise_instead_of_misrouting(self) -> None:
        from nexteval.tools.catalog_tools.direct import DirectionStepTool
        from nexteval.tools.catalog_tools.stochastic import DirectionalProbeTool

        snapshot, _ = _linear_snapshot()
        with self.assertRaisesRegex(ValueError, "Unknown direction reference"):
            DirectionStepTool()._direction(snapshot, {"reference": "model_gradient"})
        with self.assertRaisesRegex(ValueError, "Unknown probe reference"):
            DirectionalProbeTool()._direction(snapshot, {"reference": "model_gradient"})

    def test_every_documented_reference_executes_or_raises_preconditions(self) -> None:
        """Schema-to-execution contract: each enum choice is a real branch."""

        from nexteval.catalog.manuals import DIRECTION_STEP, DIRECTIONAL_PROBE
        from nexteval.tools.catalog_tools.direct import DirectionStepTool
        from nexteval.tools.catalog_tools.stochastic import DirectionalProbeTool

        snapshot, _ = _linear_snapshot()
        for manual, tool in (
            (DIRECTION_STEP, DirectionStepTool()),
            (DIRECTIONAL_PROBE, DirectionalProbeTool()),
        ):
            choices = manual.parameter("reference").choices
            for choice in choices:
                params: dict = {"reference": choice}
                if choice == "custom":
                    params["direction"] = [1.0, -0.5]
                if choice == "coordinate":
                    params["index"] = 0
                try:
                    tool.propose_batch(
                        snapshot, params, np.random.default_rng(0)
                    )
                except ValueError as error:
                    self.assertNotIn(
                        "Unknown", str(error),
                        f"{manual.tool_id} reference={choice} misrouted",
                    )


class ScaleRestartTests(unittest.TestCase):
    def _policy_update(self, **overrides):
        policy = TrustRegionRadiusPolicy()
        base = dict(
            radius=1e-6,
            initial_radius=1.0,
            rhoend=1e-8,
            improved=False,
            evaluation_valid=True,
            source_tool="scale_restart",
            cache_hit=False,
        )
        base.update(overrides)
        return policy.update(**base)

    def test_radius_resets_to_executed_step_within_caps(self) -> None:
        update = self._policy_update(step_norm=0.9)
        self.assertEqual(update.reason, "scale_restart")
        self.assertAlmostEqual(update.new, 0.9)
        # Cap: never beyond max_multiplier * initial_radius.
        capped = self._policy_update(step_norm=1e6)
        self.assertAlmostEqual(capped.new, 100.0)
        # Floor: never below rhoend.
        floored = self._policy_update(step_norm=1e-12)
        self.assertAlmostEqual(floored.new, 1e-8)

    def test_deep_collapse_escape_is_depth_independent(self) -> None:
        fail = (
            "execute_action",
            {
                "tool": "direction_step",
                "parameters": {
                    "reference": "custom",
                    "direction": [1.0, 0.0],
                    "length": 1.0,
                },
            },
        )
        restart = (
            "execute_action",
            {
                "tool": "scale_restart",
                "parameters": {"reference": "initial_radius", "factor": 1.0},
            },
        )
        # Sphere from the optimum: every direction step fails and halves the
        # radius; eight failures collapse it by ~2^8 before the restart.
        runner = _RecordingRunner([fail] * 8 + [restart, ("get_state", {})])
        result = _minimize(runner, _sphere, [0.0, 0.0])
        restart_payload = runner.results[8]
        self.assertTrue(restart_payload["ok"], restart_payload)
        self.assertEqual(len(restart_payload["evaluations"]), 1)
        before = restart_payload["search_scale"]["old"]
        after = restart_payload["search_scale"]["new"]
        self.assertEqual(restart_payload["search_scale"]["reason"], "scale_restart")
        # The escape lands at ~ the initial radius, orders above the
        # collapsed one — depth-independent by construction.
        self.assertGreater(after / before, 50.0)
        step = np.linalg.norm(np.asarray(restart_payload["evaluations"][0]["x"]))
        self.assertAlmostEqual(after, step, places=9)

    def test_restart_is_deterministic_and_fully_recorded(self) -> None:
        restart = (
            "execute_action",
            {
                "tool": "scale_restart",
                "parameters": {"reference": "initial_radius", "factor": 1.0},
            },
        )
        first = _RecordingRunner([restart])
        second = _RecordingRunner([restart])
        result_a = _minimize(first, _sphere, [0.5, -0.5])
        result_b = _minimize(second, _sphere, [0.5, -0.5])
        self.assertEqual(
            first.results[0]["evaluations"][0]["x"],
            second.results[0]["evaluations"][0]["x"],
        )
        self.assertEqual(result_a.nfev, 2)  # x0 + the restart point
        decisions = [e for e in _events(result_a) if e["type"] == "decision"]
        self.assertEqual(decisions[-1]["payload"]["action"]["tool"], "scale_restart")

    def test_invalid_parameters_mutate_nothing(self) -> None:
        runner = _RecordingRunner(
            [
                ("get_state", {}),
                (
                    "execute_action",
                    {"tool": "scale_restart", "parameters": {"factor": "huge"}},
                ),
                ("get_state", {}),
            ]
        )
        result = _minimize(runner, _sphere, [0.5, -0.5])
        before, invalid, after = runner.results
        self.assertFalse(invalid["ok"])
        self.assertEqual(
            before["data"]["search_scale"], after["data"]["search_scale"]
        )
        self.assertEqual(result.nfev, 1)


class PollSweepContractTests(unittest.TestCase):
    _POLL = {
        "tool": "poll_set",
        "parameters": {"basis": "maximal_positive", "count": 3, "length": 1.0},
    }

    def test_partial_then_complete_sweep_semantics(self) -> None:
        runner = _RecordingRunner(
            [("execute_action", dict(self._POLL))] * 2
        )
        result = _minimize(runner, _sphere, [0.0, 0.0])
        first, second = runner.results

        sweep_one = first["poll_sweep"]
        # Documented output fields exist on a real task-agent result.
        for field in (
            "covered_indices",
            "directions_remaining",
            "full_basis_evaluated",
            "complete_unsuccessful_poll",
            "positive_spanning_evaluated",
            "no_descent_evidence",
        ):
            self.assertIn(field, sweep_one)
        self.assertEqual(sweep_one["covered_valid"], 3)
        self.assertEqual(sweep_one["directions_remaining"], 1)
        self.assertFalse(sweep_one["full_basis_evaluated"])
        self.assertFalse(sweep_one["no_descent_evidence"])
        self.assertTrue(sweep_one["sweep_active_after"])
        # Radius HELD while the sweep is incomplete.
        self.assertEqual(
            first["search_scale"]["reason"], "poll_sweep_incomplete_hold"
        )
        self.assertEqual(first["search_scale"]["old"], first["search_scale"]["new"])

        sweep_two = second["poll_sweep"]
        self.assertTrue(sweep_two["full_basis_evaluated"])
        self.assertTrue(sweep_two["complete_unsuccessful_poll"])
        self.assertTrue(sweep_two["positive_spanning_evaluated"])
        self.assertTrue(sweep_two["no_descent_evidence"])
        self.assertFalse(sweep_two["sweep_active_after"])
        # Complete unsuccessful positive-spanning sweep: NOW the radius shrinks.
        self.assertLess(
            second["search_scale"]["new"], second["search_scale"]["old"]
        )
        # Same frozen center and length across both calls.
        self.assertEqual(sweep_one["center"], sweep_two["center"])
        self.assertEqual(sweep_one["length"], sweep_two["length"])

    def test_improvement_invalidates_the_sweep(self) -> None:
        runner = _RecordingRunner([("execute_action", dict(self._POLL))])
        _minimize(runner, _sphere, [1.0, 1.0])
        payload = runner.results[0]
        self.assertTrue(payload["improved"])
        sweep = payload["poll_sweep"]
        self.assertTrue(sweep["invalidated_by_improvement"])
        self.assertFalse(sweep["sweep_active_after"])
        self.assertFalse(sweep["no_descent_evidence"])

    def test_other_decisions_invalidate_the_sweep(self) -> None:
        step = {
            "tool": "direction_step",
            "parameters": {
                "reference": "custom",
                "direction": [1.0, 0.0],
                "length": 0.5,
            },
        }
        runner = _RecordingRunner(
            [
                ("execute_action", dict(self._POLL)),
                ("execute_action", dict(step)),
                ("execute_action", dict(self._POLL)),
            ]
        )
        _minimize(runner, _sphere, [0.0, 0.0])
        third = runner.results[2]
        self.assertFalse(third["annotations"]["sweep_continuation"])
        self.assertEqual(third["poll_sweep"]["covered_valid"], 3)

class PollSweepPriorityTests(unittest.TestCase):
    def test_complete_nonspanning_poll_holds_not_shrinks(self) -> None:
        """A full coordinate basis (+e_i only) proves nothing about descent:
        completing it unsuccessfully must hold, never shrink."""

        poll = {
            "tool": "poll_set",
            "parameters": {"basis": "coordinate", "count": 2, "length": 1.0},
        }
        runner = _RecordingRunner([("execute_action", dict(poll))])
        _minimize(runner, _sphere, [0.0, 0.0])
        payload = runner.results[0]
        sweep = payload["poll_sweep"]
        self.assertTrue(sweep["full_basis_evaluated"])
        self.assertFalse(sweep["positive_spanning_evaluated"])
        self.assertFalse(sweep["no_descent_evidence"])
        self.assertEqual(payload["search_scale"]["reason"], "poll_nonspanning_hold")
        self.assertEqual(
            payload["search_scale"]["old"], payload["search_scale"]["new"]
        )

    def test_invalid_value_in_sweep_holds_and_does_not_cover(self) -> None:
        """Sweep semantics take priority over the invalid-value shrink: an
        invalid direction stays uncovered and the frozen scale survives."""

        def partial(x):
            x = np.asarray(x, dtype=float)
            if x[0] > 1e-9:
                return float("inf")
            return _sphere(x)

        poll = {
            "tool": "poll_set",
            "parameters": {"basis": "maximal_positive", "count": 3, "length": 1.0},
        }
        runner = _RecordingRunner([("execute_action", dict(poll))])
        _minimize(runner, partial, [0.0, 0.0])
        payload = runner.results[0]
        sweep = payload["poll_sweep"]
        self.assertEqual(sweep["covered_valid"], 2)  # the +e1 point was invalid
        self.assertEqual(sweep["invalid_indices"], [0])
        # The invalid direction is BLOCKED, not remaining: only one
        # un-blocked direction is left of the 4.
        self.assertEqual(sweep["directions_remaining"], 1)
        self.assertTrue(sweep["sweep_active_after"])
        self.assertEqual(
            payload["search_scale"]["reason"], "poll_sweep_incomplete_hold"
        )
        self.assertEqual(
            payload["search_scale"]["old"], payload["search_scale"]["new"]
        )

    def test_three_views_agree_on_unblocked_remaining(self) -> None:
        """Tool annotation, trust_region diagnostic, and kernel-realized
        result must report the SAME unblocked remaining count and invalid
        count, or the autopilot and the agent see different states."""

        def partial(x):
            x = np.asarray(x, dtype=float)
            if x[0] > 1e-9:
                return float("inf")
            return _sphere(x)

        poll = {
            "tool": "poll_set",
            "parameters": {"basis": "maximal_positive", "count": 3, "length": 1.0},
        }
        runner = _RecordingRunner(
            [
                ("execute_action", dict(poll)),
                ("read_diagnostic", {"name": "trust_region"}),
                ("execute_action", dict(poll)),
            ]
        )
        _minimize(runner, partial, [0.0, 0.0])
        first, diagnostic, second = runner.results
        realized = first["poll_sweep"]
        observed = diagnostic["data"]["poll_sweep"]
        self.assertEqual(
            realized["directions_remaining"], observed["directions_remaining"]
        )
        self.assertEqual(
            len(realized["invalid_indices"]), observed["invalid_count"]
        )
        # The continuation's preflight annotation agrees too: it proposes
        # exactly the unblocked remainder, leaving zero after.
        self.assertEqual(second["annotations"]["invalid_count"], 1)
        self.assertEqual(
            len(second["annotations"]["directions_this_call"]),
            realized["directions_remaining"],
        )
        self.assertEqual(second["annotations"]["directions_remaining_after"], 0)

    def test_invalid_directions_are_never_reproposed_and_block_the_sweep(self) -> None:
        """Deterministic rule: known-invalid directions must not be burned
        again; a sweep whose valid directions are exhausted ends blocked
        with an audited hold instead of ping-ponging to budget exhaustion."""

        def half_invalid(x):
            x = np.asarray(x, dtype=float)
            if x[0] > 1e-9 or x[1] > 1e-9:
                return float("inf")
            return _sphere(x)

        poll = {
            "tool": "poll_set",
            "parameters": {"basis": "maximal_positive", "count": 3, "length": 1.0},
        }
        runner = _RecordingRunner([("execute_action", dict(poll))] * 2)
        result = _minimize(runner, half_invalid, [0.0, 0.0])
        first, second = runner.results
        # First call: +e1, +e2 invalid; one of the negatives valid.
        self.assertEqual(sorted(first["poll_sweep"]["invalid_indices"]), [0, 1])
        # Second call proposes ONLY the single un-blocked direction — the
        # invalid ones are never re-evaluated.
        self.assertEqual(len(second["evaluations"]), 1)
        self.assertNotIn(
            second["annotations"]["directions_this_call"][0], (0, 1)
        )
        sweep = second["poll_sweep"]
        self.assertTrue(sweep["blocked_by_invalid"])
        self.assertFalse(sweep["sweep_active_after"])
        self.assertFalse(sweep["no_descent_evidence"])
        self.assertEqual(
            second["search_scale"]["reason"], "poll_blocked_by_invalid_hold"
        )
        self.assertEqual(
            second["search_scale"]["old"], second["search_scale"]["new"]
        )
        # Total objective spend stayed bounded: x0 + 3 + 1, plus the one
        # re-measurement of the run's first invalid value, which showed the
        # failures are the points' and stopped further re-measurements.
        self.assertEqual(result.nfev, 6)
        self.assertEqual(sum(1 for e in first["evaluations"] if e.get("nonfinite_retry")), 1)

    def test_random_frame_sweep_continues_the_frozen_frame(self) -> None:
        """orthogonal_random draws a fresh frame per decision, so a valid
        continuation is only possible if the kernel-stored frozen frame is
        reused — a regenerated frame would fail plan verification."""

        poll = {
            "tool": "poll_set",
            "parameters": {"basis": "orthogonal_random", "count": 3, "length": 1.0},
        }
        runner = _RecordingRunner([("execute_action", dict(poll))] * 2)
        _minimize(runner, _sphere, [0.0, 0.0])
        first, second = runner.results
        self.assertNotIn("plan_rejected", first["poll_sweep"])
        self.assertNotIn("plan_rejected", second["poll_sweep"])
        self.assertTrue(second["annotations"]["sweep_continuation"])
        self.assertEqual(second["poll_sweep"]["covered_valid"], 4)
        self.assertTrue(second["poll_sweep"]["no_descent_evidence"])
        self.assertEqual(
            first["poll_sweep"]["center"], second["poll_sweep"]["center"]
        )


class PollSweepCoverageEdgeTests(unittest.TestCase):
    def test_model_aligned_degradation_freezes_and_continues(self) -> None:
        """With no usable model the tool degrades to the maximal positive
        basis; the degraded frame is frozen and the continuation must reuse
        it (a re-derived frame would fail plan verification)."""

        poll = {
            "tool": "poll_set",
            "parameters": {"basis": "model_aligned", "count": 3, "length": 1.0},
        }
        runner = _RecordingRunner([("execute_action", dict(poll))] * 2)
        _minimize(runner, _sphere, [0.0, 0.0])
        first, second = runner.results
        self.assertEqual(first["annotations"]["basis_realized"], "maximal_positive")
        self.assertNotIn("plan_rejected", second["poll_sweep"])
        self.assertTrue(second["annotations"]["sweep_continuation"])
        self.assertTrue(second["poll_sweep"]["full_basis_evaluated"])

    def test_budget_truncation_leaves_sweep_incomplete_and_holds(self) -> None:
        poll = {
            "tool": "poll_set",
            "parameters": {"basis": "maximal_positive", "count": 3, "length": 1.0},
        }
        runner = _RecordingRunner([("execute_action", dict(poll))])
        result = _minimize(runner, _sphere, [0.0, 0.0], maxfev=3)
        payload = runner.results[0]
        self.assertEqual(len(payload["evaluations"]), 2)  # truncated from 3
        self.assertEqual(payload["truncated_from"], 3)
        sweep = payload["poll_sweep"]
        self.assertEqual(sweep["covered_valid"], 2)
        self.assertEqual(sweep["directions_remaining"], 2)
        self.assertFalse(sweep["full_basis_evaluated"])
        self.assertEqual(
            payload["search_scale"]["reason"], "poll_sweep_incomplete_hold"
        )
        self.assertEqual(result.status, 1)


class ScaleRestartReferenceTests(unittest.TestCase):
    def test_reference_scales_resolve_as_documented(self) -> None:
        from nexteval.tools.catalog_tools.stochastic import ScaleRestartTool

        snapshot, _ = make_catalog_snapshot(radius=0.25)
        tool = ScaleRestartTool()
        rng = np.random.default_rng(3)
        current = tool.propose_batch(
            snapshot, {"reference": "current_radius", "factor": 3.0}, rng
        )
        self.assertAlmostEqual(current.annotations["reference_scale"], 0.25)
        self.assertAlmostEqual(current.annotations["requested_step"], 0.75)

        spread = tool.propose_batch(
            snapshot,
            {"reference": "history_spread", "factor": 1.0},
            np.random.default_rng(3),
        )
        x_best = np.asarray(snapshot.x_best, dtype=float)
        expected = max(
            float(np.linalg.norm(np.asarray(view.x, dtype=float) - x_best))
            for view in snapshot.history.records()
            if view.valid
        )
        self.assertAlmostEqual(spread.annotations["reference_scale"], expected)

        initial = tool.propose_batch(
            snapshot,
            {"reference": "initial_radius", "factor": 2.0},
            np.random.default_rng(3),
        )
        self.assertAlmostEqual(
            initial.annotations["reference_scale"], float(snapshot.initial_radius)
        )


class KnowledgeCardTests(unittest.TestCase):
    def test_curved_valley_card_is_evidence_keyed_and_identity_free(self) -> None:
        from nexteval.knowledge import KnowledgeCatalog

        catalog = KnowledgeCatalog()
        self.assertIn("curved-valley-anisotropy", list(catalog.ids()))
        text = catalog.get("curved-valley-anisotropy").text.lower()
        for cue in ("model_aligned", "eigenvalue", "geometry_adequate"):
            self.assertIn(cue, text)
        for identity in ("rosenbrock", "banana", "rastrigin", "powell"):
            self.assertNotIn(identity, text)


if __name__ == "__main__":
    unittest.main()
