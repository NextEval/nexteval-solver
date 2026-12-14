"""The length-multiplier / shared-radius coupling, made unambiguous.

Observed in an agent episode and reproduced here on a plain
sphere (no benchmark-specific logic): ``length`` multiplies the CURRENT
kernel-owned radius, and that radius expands on success. So repeating the
same ``length`` after an improvement takes a LARGER physical step — the
agent's second identical call doubled its displacement and overshot.

Two contracts are pinned:

(1) the ``direction_step`` manual — and therefore its generated schema —
    states that ``length`` is measured against the current radius and
    exactly how success and failure move that shared radius;
(2) every sampling action returns a kernel-realized ``realized_step``
    block: the reference point the step was measured from, the
    kernel-resolved parameters, the realized displacement and its norm,
    and radius before/after with the update reason. Preflight annotations
    predict; this block is the recorded truth. ``search_scale`` stays
    exactly as it was, so existing consumers keep working.
"""
from __future__ import annotations

import unittest

import numpy as np

from tests.test_catalog_tool_quality import _RecordingRunner, _minimize, _sphere


def _step_call(direction, length=1.0):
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


class ManualAndSchemaTests(unittest.TestCase):
    def test_length_is_documented_against_the_current_radius(self) -> None:
        from nexteval.catalog.manuals import DIRECTION_STEP

        spec = next(s for s in DIRECTION_STEP.parameters if s.name == "length")
        text = spec.description.lower()
        self.assertIn("current radius", text)
        # The coupling itself, at the choice point: same multiplier does
        # not mean same physical step.
        self.assertIn("expand", text)
        self.assertIn("shrink", text)

    def test_schema_carries_the_same_wording_single_source(self) -> None:
        from nexteval.catalog.manuals import DIRECTION_STEP

        schema = DIRECTION_STEP.json_schema()
        described = schema["properties"]["length"]["description"].lower()
        self.assertIn("current radius", described)
        self.assertIn("expand", described)

    def test_manual_states_the_success_and_failure_radius_rule(self) -> None:
        from nexteval.catalog.manuals import DIRECTION_STEP

        blob = " ".join(
            [DIRECTION_STEP.interactions, *DIRECTION_STEP.failure_modes]
        ).lower()
        self.assertIn("expand", blob)
        self.assertIn("shrink", blob)
        # And that the consequence is a different PHYSICAL step.
        self.assertIn("physical", blob)


class RealizedStepTests(unittest.TestCase):
    def test_direction_step_reports_what_physically_happened(self) -> None:
        runner = _RecordingRunner([_step_call([-1.0, -1.0], 1.0)])
        _minimize(runner, _sphere, [1.0, 1.0], rhobeg=1.0)
        result = runner.results[0]
        step = result["realized_step"]

        np.testing.assert_allclose(step["reference_point"], [1.0, 1.0], atol=1e-12)
        evaluated = np.asarray(result["evaluations"][0]["x"], dtype=float)
        np.testing.assert_allclose(
            step["displacement"], evaluated - np.array([1.0, 1.0]), atol=1e-12
        )
        self.assertAlmostEqual(
            step["displacement_norm"],
            float(np.linalg.norm(evaluated - np.array([1.0, 1.0]))),
            places=12,
        )
        # length * radius_before is exactly the physical step taken.
        self.assertEqual(step["radius_before"], 1.0)
        self.assertAlmostEqual(step["displacement_norm"], 1.0, places=12)
        self.assertEqual(step["requested_parameters"]["length"], 1.0)
        self.assertEqual(step["radius_after"], result["search_scale"]["new"])
        self.assertEqual(
            step["radius_update_reason"], result["search_scale"]["reason"]
        )

    def test_identical_parameters_can_mean_a_doubled_physical_step(self) -> None:
        # The pathology, on a sphere: same tool, same direction, same
        # length; the improvement between them expands the shared radius,
        # so the second physical step is twice as long and overshoots.
        call = _step_call([-1.0, -1.0], 1.0)
        runner = _RecordingRunner([call, call])
        _minimize(runner, _sphere, [1.0, 1.0], rhobeg=1.0)
        first, second = runner.results

        self.assertTrue(first["improved"])
        self.assertGreater(
            second["realized_step"]["radius_before"],
            first["realized_step"]["radius_before"],
        )
        self.assertAlmostEqual(
            second["realized_step"]["displacement_norm"],
            2.0 * first["realized_step"]["displacement_norm"],
            places=9,
        )
        # Identical requested parameters, different physical step: the
        # payload makes exactly that visible.
        self.assertEqual(
            first["realized_step"]["requested_parameters"]["length"],
            second["realized_step"]["requested_parameters"]["length"],
        )
        self.assertFalse(second["improved"])

    def test_every_sampling_action_carries_the_block(self) -> None:
        calls = [
            (
                "execute_action",
                {
                    "tool": "design_batch",
                    "parameters": {"count": 2, "design": "maximin_lhs", "scale": 1.0},
                },
            ),
            (
                "execute_action",
                {
                    "tool": "poll_set",
                    "parameters": {"basis": "coordinate", "count": 2, "length": 1.0},
                },
            ),
            ("execute_action", {"tool": "model_step", "parameters": {"model": "auto"}}),
        ]
        runner = _RecordingRunner(calls)
        _minimize(runner, _sphere, [1.0, 1.0], maxfev=12, rhobeg=1.0)
        for result in runner.results:
            self.assertIn("realized_step", result, result.get("error"))
            step = result["realized_step"]
            for key in (
                "reference_point",
                "requested_parameters",
                "displacement",
                "displacement_norm",
                "radius_before",
                "radius_after",
                "radius_update_reason",
            ):
                self.assertIn(key, step)
            # For a batch, the displacement is the FIRST evaluated point's,
            # which is the one the kernel's radius rule measures.
            evaluated = np.asarray(result["evaluations"][0]["x"], dtype=float)
            reference = np.asarray(step["reference_point"], dtype=float)
            np.testing.assert_allclose(
                step["displacement"], evaluated - reference, atol=1e-12
            )

    def test_search_scale_stays_for_existing_consumers(self) -> None:
        runner = _RecordingRunner([_step_call([-1.0, -1.0], 1.0)])
        _minimize(runner, _sphere, [1.0, 1.0], rhobeg=1.0)
        result = runner.results[0]
        self.assertEqual(
            set(result["search_scale"]), {"old", "new", "reason"}
        )
        self.assertEqual(
            result["search_scale"]["old"], result["realized_step"]["radius_before"]
        )

    def test_no_evaluation_reports_no_displacement_rather_than_inventing(self) -> None:
        # Budget truncation: the action settles with nothing evaluated, so
        # there is no realized displacement to report.
        call = _step_call([-1.0, -1.0], 1.0)
        runner = _RecordingRunner([call, call])
        _minimize(runner, _sphere, [1.0, 1.0], maxfev=2, rhobeg=1.0)
        last = runner.results[-1]
        if last.get("ok") and not last["evaluations"]:
            step = last["realized_step"]
            self.assertIsNone(step["displacement"])
            self.assertIsNone(step["displacement_norm"])
            self.assertIsNotNone(step["radius_before"])


if __name__ == "__main__":
    unittest.main()
