"""Kernel-owned scale state, reported after every sampling action.

Motivation (replicated episodes of one fixed configuration): one episode spent eleven consecutive decisions with the
radius unchanged at its initial value and finished worst; the episode
that grew the scale early finished best. The radius branch that governs
this is already reported per action (`ratio_high_interior` holds,
`ratio_high_boundary` expands), but nothing accumulated it, so a long
run at one scale was only visible by manually diffing prior results.

This block REPORTS that accumulated state. It is deliberately not a
recommendation: no action is forced, removed, re-ordered, or scored, and
the wording carries no continue/finalize instruction. The honest target
is recovery from an unproductive family once already inside one — it is
returned only AFTER an action settles and therefore cannot influence an
episode's first action.
"""
from __future__ import annotations

import json
import unittest


from nexteval.engine.solver import TrustRegionState
from tests.test_catalog_tool_quality import (
    _RecordingRunner,
    _events,
    _minimize,
    _sphere,
)

MODEL_STEP = ("execute_action", {"tool": "model_step", "parameters": {"model": "auto"}})
DESIGN = (
    "execute_action",
    {"tool": "design_batch", "parameters": {"count": 3, "design": "maximin_lhs"}},
)
POLL = (
    "execute_action",
    {"tool": "poll_set", "parameters": {"basis": "coordinate", "count": 2}},
)


def _custom_step(direction, length=1.0):
    return (
        "execute_action",
        {
            "tool": "direction_step",
            "parameters": {
                "reference": "custom",
                "direction": list(direction),
                "length": length,
            },
        },
    )


def _blocks(results):
    return [r["scale_progress"] for r in results if r.get("ok")]


class FieldContractTests(unittest.TestCase):
    def test_every_sampling_family_carries_the_block(self) -> None:
        runner = _RecordingRunner([DESIGN, POLL, MODEL_STEP, _custom_step([1.0, 0.0])])
        _minimize(runner, _sphere, [1.0, 1.0], maxfev=14, rhobeg=1.0)
        self.assertEqual(len(runner.results), 4)
        for result in runner.results:
            self.assertIn("scale_progress", result, result.get("error"))
            block = result["scale_progress"]
            for key in (
                "decisions_since_scale_change",
                "last_model_step_was_interior",
                "radius_now",
                "radius_initial",
                "radius_max_reached",
                "budget_fraction_used",
            ):
                self.assertIn(key, block)

    def test_block_is_json_serializable(self) -> None:
        runner = _RecordingRunner([DESIGN, MODEL_STEP])
        _minimize(runner, _sphere, [1.0, 1.0], maxfev=10, rhobeg=1.0)
        for block in _blocks(runner.results):
            round_tripped = json.loads(json.dumps(block))
            self.assertEqual(round_tripped, block)

    def test_search_scale_and_realized_step_are_unchanged(self) -> None:
        runner = _RecordingRunner([DESIGN, MODEL_STEP])
        _minimize(runner, _sphere, [1.0, 1.0], maxfev=10, rhobeg=1.0)
        result = runner.results[1]
        self.assertEqual(set(result["search_scale"]), {"old", "new", "reason"})
        for key in (
            "reference_point",
            "requested_parameters",
            "displacement",
            "displacement_norm",
            "radius_before",
            "radius_after",
            "radius_update_reason",
        ):
            self.assertIn(key, result["realized_step"])


class CounterSemanticsTests(unittest.TestCase):
    def test_reset_on_change_and_increment_across_holds(self) -> None:
        # design_batch holds the radius (geometry_hold); a custom step that
        # improves changes it. The counter must reset exactly on change.
        runner = _RecordingRunner([DESIGN, DESIGN, _custom_step([-1.0, -1.0])])
        _minimize(runner, _sphere, [1.0, 1.0], maxfev=14, rhobeg=1.0)
        first, second, third = runner.results
        self.assertEqual(first["search_scale"]["old"], first["search_scale"]["new"])
        self.assertEqual(first["scale_progress"]["decisions_since_scale_change"], 1)
        self.assertEqual(second["scale_progress"]["decisions_since_scale_change"], 2)
        self.assertNotEqual(third["search_scale"]["old"], third["search_scale"]["new"])
        self.assertEqual(third["scale_progress"]["decisions_since_scale_change"], 0)

    def test_counter_is_derived_only_from_the_radius_transition(self) -> None:
        # Whatever the tool or outcome, the rule is exactly: 0 on a changed
        # radius, prior + 1 otherwise.
        runner = _RecordingRunner([DESIGN, MODEL_STEP, MODEL_STEP, POLL, MODEL_STEP])
        _minimize(runner, _sphere, [1.0, 1.0], maxfev=16, rhobeg=1.0)
        expected = 0
        for result in runner.results:
            if not result.get("ok"):
                continue
            changed = result["search_scale"]["old"] != result["search_scale"]["new"]
            expected = 0 if changed else expected + 1
            self.assertEqual(
                result["scale_progress"]["decisions_since_scale_change"], expected
            )

    def test_interior_field_is_tri_state(self) -> None:
        runner = _RecordingRunner([DESIGN, MODEL_STEP, POLL])
        _minimize(runner, _sphere, [1.0, 1.0], maxfev=14, rhobeg=1.0)
        design, model, poll = (r["scale_progress"] for r in runner.results)
        # Non-model actions never assert anything about boundary contact.
        self.assertIsNone(design["last_model_step_was_interior"])
        self.assertIsNone(poll["last_model_step_was_interior"])
        # An evaluated model step reports a real boolean.
        self.assertIn(model["last_model_step_was_interior"], (True, False))

    def test_interior_matches_the_kernel_boundary_fact(self) -> None:
        runner = _RecordingRunner([DESIGN, MODEL_STEP, MODEL_STEP])
        _minimize(runner, _sphere, [1.0, 1.0], maxfev=14, rhobeg=1.0)
        for result in runner.results[1:]:
            block = result["scale_progress"]
            if block["last_model_step_was_interior"] is None:
                continue
            # ratio_high_boundary is the only expanding model branch, and
            # it requires boundary contact: the two must never disagree.
            if result["search_scale"]["reason"] == "ratio_high_boundary":
                self.assertFalse(block["last_model_step_was_interior"])

    def test_max_radius_is_monotonic_within_an_episode(self) -> None:
        runner = _RecordingRunner(
            [_custom_step([-1.0, -1.0]), _custom_step([-1.0, -1.0]), MODEL_STEP]
        )
        _minimize(runner, _sphere, [1.0, 1.0], maxfev=14, rhobeg=1.0)
        seen = [b["radius_max_reached"] for b in _blocks(runner.results)]
        self.assertEqual(seen, sorted(seen))
        for block in _blocks(runner.results):
            self.assertGreaterEqual(block["radius_max_reached"], block["radius_now"])
            self.assertGreaterEqual(
                block["radius_max_reached"], block["radius_initial"]
            )

    def test_budget_fraction_is_exact_and_clipped(self) -> None:
        runner = _RecordingRunner([DESIGN, MODEL_STEP])
        result = _minimize(runner, _sphere, [1.0, 1.0], maxfev=10, rhobeg=1.0)
        used = 1  # the initial evaluation
        for payload in runner.results:
            used += len(payload["evaluations"])
            self.assertAlmostEqual(
                payload["scale_progress"]["budget_fraction_used"], used / 10.0, places=12
            )
            self.assertTrue(0.0 <= payload["scale_progress"]["budget_fraction_used"] <= 1.0)
        self.assertEqual(result.nfev, used)

    def test_truncated_action_is_none_safe(self) -> None:
        # Budget truncation leaves nothing evaluated: the interior flag must
        # be null rather than an invented boolean, and the block must exist.
        runner = _RecordingRunner([MODEL_STEP, MODEL_STEP, MODEL_STEP])
        _minimize(runner, _sphere, [1.0, 1.0], maxfev=3, rhobeg=1.0)
        for result in runner.results:
            if not result.get("ok"):
                continue
            block = result["scale_progress"]
            self.assertIn("last_model_step_was_interior", block)
            if not result["evaluations"]:
                self.assertIsNone(block["last_model_step_was_interior"])
                self.assertIsNotNone(block["radius_now"])


class StateOwnershipTests(unittest.TestCase):
    def test_fresh_state_starts_clean(self) -> None:
        state = TrustRegionState()
        self.assertEqual(state.decisions_since_scale_change, 0)
        self.assertIsNone(state.last_model_step_was_interior)
        self.assertIsNone(state.radius_max_reached)

    def test_rhoend_restart_resets_action_and_diagnostic_state(self) -> None:
        # A restart rebuilds the kernel trust-region state, so neither the
        # action payload nor the diagnostic may carry pre-restart counters.
        failing = _custom_step([1.0, 1.0])  # away from the optimum: shrinks
        runner = _RecordingRunner(
            [failing, failing, failing, ("read_diagnostic", {"name": "trust_region"})]
        )
        result = _minimize(
            runner, _sphere, [1.0, 1.0], maxfev=12, rhobeg=1.0,
            rhoend=0.4, rhoend_restarts=1,
            # Declared deterministic: the repeated step is a free cache hit
            # that shrinks the scale, which is what drives the restart here.
            objective_noise="none",
        )
        # The test is worthless unless a restart actually happened.
        reasons = [
            event["payload"]["radius"]["reason"]
            for event in _events(result)
            if event["type"] == "transition" and "radius" in event.get("payload", {})
        ]
        self.assertIn("rhoend_restart", reasons, reasons)
        blocks = [r["scale_progress"] for r in runner.results if "scale_progress" in r]
        self.assertTrue(blocks)
        radii = [b["radius_now"] for b in blocks]
        # The radius fell and then returned to its initial value.
        self.assertIn(1.0, radii[1:], radii)
        after = blocks[-1]
        self.assertEqual(after["radius_now"], after["radius_initial"])
        # Post-restart state is fresh: max radius is back to the initial
        # value rather than remembering the pre-restart history.
        self.assertEqual(after["radius_max_reached"], after["radius_initial"])
        mirrored = runner.results[-1]["data"]["scale_progress"]
        self.assertEqual(dict(mirrored), dict(after))

    def test_a_new_episode_cannot_inherit_prior_counters(self) -> None:
        # Regression: counters live on the kernel-owned trust-region state,
        # which is constructed fresh per episode and per restart. Two runs
        # in the same process must not share accumulated scale history.
        first = _RecordingRunner([DESIGN, DESIGN])
        _minimize(first, _sphere, [1.0, 1.0], maxfev=12, rhobeg=1.0)
        self.assertEqual(
            first.results[-1]["scale_progress"]["decisions_since_scale_change"], 2
        )
        second = _RecordingRunner([DESIGN])
        _minimize(second, _sphere, [1.0, 1.0], maxfev=12, rhobeg=1.0)
        self.assertEqual(
            second.results[0]["scale_progress"]["decisions_since_scale_change"], 1
        )
        self.assertEqual(
            second.results[0]["scale_progress"]["radius_max_reached"],
            second.results[0]["scale_progress"]["radius_initial"],
        )


class BoundaryMeasurementSemanticsTests(unittest.TestCase):
    """The tri-state asserts interior/boundary ONLY when the kernel measured it.

    Exact semantics, exhaustively: ``last_model_step_was_interior`` is a
    boolean if and only if the settled action was a model action whose
    FIRST candidate consumed a fresh (non-cached) objective evaluation
    that returned a VALID value, and a usable kernel model existed so the
    step was actually measured against the trust-region cap. In every
    other case — non-model action, nothing evaluated, a cache hit, a
    fresh-but-invalid evaluation, or no usable kernel model — it is null.
    A cached or invalid model step must never be reported as interior
    merely because the kernel's internal boundary flag defaults to false.
    """

    def test_truth_table(self) -> None:
        from nexteval.engine.solver import boundary_contact_measured

        # Only the all-true row asserts anything.
        self.assertTrue(
            boundary_contact_measured(
                is_model_action=True,
                first_evaluation_fresh=True,
                first_evaluation_valid=True,
                kernel_model_available=True,
            )
        )
        for kwargs in (
            {"is_model_action": False},          # non-model action
            {"first_evaluation_fresh": False},   # cache hit
            {"first_evaluation_valid": False},   # fresh but invalid
            {"kernel_model_available": False},   # no usable kernel model
        ):
            base = {
                "is_model_action": True,
                "first_evaluation_fresh": True,
                "first_evaluation_valid": True,
                "kernel_model_available": True,
            }
            base.update(kwargs)
            self.assertFalse(
                boundary_contact_measured(**base), f"asserted despite {kwargs}"
            )

    def test_unmeasured_step_reports_null_not_interior(self) -> None:
        from nexteval.engine.solver import TrustRegionState

        state = TrustRegionState()
        # An unmeasured decision must NOT inherit the previous boolean and
        # must NOT become "interior" from the default false boundary flag.
        state.record_scale_progress(
            radius_before=1.0, radius_after=1.0, initial_radius=1.0,
            boundary_contact_measured=True, hit_boundary=False,
        )
        self.assertIs(state.last_model_step_was_interior, True)
        state.record_scale_progress(
            radius_before=1.0, radius_after=1.0, initial_radius=1.0,
            boundary_contact_measured=False, hit_boundary=False,
        )
        self.assertIsNone(state.last_model_step_was_interior)

    def test_cache_hit_model_step_is_null(self) -> None:
        # A model step whose candidate is already in the ledger consumes no
        # fresh evaluation; the kernel measured nothing, so the field is
        # null even though `evaluations` is non-empty.
        from nexteval.engine.solver import boundary_contact_measured

        self.assertFalse(
            boundary_contact_measured(
                is_model_action=True,
                first_evaluation_fresh=False,   # cache hit
                first_evaluation_valid=True,
                kernel_model_available=True,
            )
        )


class DiagnosticMirrorTests(unittest.TestCase):
    def test_trust_region_read_first_succeeds_with_null_block(self) -> None:
        # Regression: reading the diagnostic BEFORE any action settles must
        # return a truthful null rather than erroring on an absent block.
        runner = _RecordingRunner([("read_diagnostic", {"name": "trust_region"})])
        _minimize(runner, _sphere, [1.0, 1.0], maxfev=8, rhobeg=1.0)
        payload = runner.results[0]
        self.assertTrue(payload.get("ok"), payload)
        data = payload["data"]
        self.assertNotIn("error", data, data)
        self.assertIn("scale_progress", data)
        self.assertIsNone(data["scale_progress"])

    def test_trust_region_mirrors_the_same_block(self) -> None:
        runner = _RecordingRunner(
            [DESIGN, MODEL_STEP, ("read_diagnostic", {"name": "trust_region"})]
        )
        _minimize(runner, _sphere, [1.0, 1.0], maxfev=12, rhobeg=1.0)
        action_block = runner.results[1]["scale_progress"]
        mirrored = runner.results[2]["data"]["scale_progress"]
        self.assertEqual(dict(mirrored), dict(action_block))

    def test_no_new_tool_or_observer_was_added(self) -> None:
        from nexteval.tools import resolve_toolset

        registry = resolve_toolset("nexteval.toolset/1")
        self.assertNotIn("scale_progress", registry.proposal_names)
        self.assertNotIn("scale_progress", registry.observer_names)


class NoForcingTests(unittest.TestCase):
    def test_action_surface_and_order_are_unchanged(self) -> None:
        from nexteval.agent.task_tools import action_tool_specs
        from nexteval.tools import resolve_toolset

        registry = resolve_toolset("nexteval.toolset/1")
        names = [s.name for s in action_tool_specs(registry)]
        self.assertEqual(
            names, [f"act_{tool}" for tool in registry.proposal_names]
        )
        # Exactly the expected action set: nothing added, removed, or re-ordered.
        self.assertEqual(
            sorted(registry.proposal_names),
            [
                "design_batch", "direction_step", "directional_probe", "es_sample",
                "explicit_points", "geometry_repair", "model_step", "poll_set",
                "scale_restart", "stochastic_probe",
            ],
        )

    def test_block_carries_no_recommendation_wording(self) -> None:
        runner = _RecordingRunner([DESIGN, MODEL_STEP])
        _minimize(runner, _sphere, [1.0, 1.0], maxfev=10, rhobeg=1.0)
        blob = json.dumps(runner.results[1]["scale_progress"]).lower()
        for word in ("should", "recommend", "must ", "try ", "finalize", "instead"):
            self.assertNotIn(word, blob)


class WordingAndVersionTests(unittest.TestCase):

    def test_model_step_clause(self) -> None:
        from nexteval.catalog.manuals import MODEL_STEP as MANUAL

        text = MANUAL.interactions.lower()
        self.assertIn("scale_progress", text)
        self.assertIn("registered", text)
        # Still describes the branches, and still recommends nothing.
        self.assertIn("ratio_high_interior", text)
        for banned in ("you should", "recommended", "prefer to"):
            self.assertNotIn(banned, text)


if __name__ == "__main__":
    unittest.main()
