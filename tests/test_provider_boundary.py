"""The provider boundary: exactly the shapes a live provider was seen emitting.

Captured from a live episode via `argument_shapes`, not imagined:

    length 17, radius_fraction 7, count 3, scale 1   -> numeric_string
    direction 9                                      -> object

28 malformed arguments across 25 tool calls. Under strict validation the
episode spent 50 rejected actions and stopped at 13 of 25 evaluations, and the
agent's finalize_reason said every sampling action was being rejected "despite
the parameters being valid".

These run the shapes through the REAL gateway, so a repair that works in
isolation but not in the episode fails here.
"""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from nexteval import minimize
from nexteval.agent.action_schema import MAX_UNWRAP_DEPTH, normalize_parameters
from nexteval.agent.policy import Action
from nexteval.agent.action_schema import validate_action
from nexteval.tools import resolve_toolset

REGISTRY = resolve_toolset("nexteval.toolset/1")
SCHEMAS = REGISTRY.parameter_schemas()
TOOLS = tuple(REGISTRY.proposal_names)

#: The mixed shapes, as observed.
OBSERVED = [
    ("poll_set", {"count": "1", "basis": "coordinate"}),
    ("poll_set", {"length": "0.5", "basis": "coordinate", "count": "2"}),
    ("model_step", {"radius_fraction": "1.0", "model": "auto"}),
    ("design_batch", {"scale": "2.0", "count": "1", "design": "lhs"}),
    ("direction_step", {"reference": "custom", "direction": {"item": ["1.0", "0.0"]}}),
    ("direction_step", {"reference": "custom",
                        "direction": {"item": {"item": [1.0, 0.0]}}}),
]


def _valid(tool, parameters):
    return validate_action(Action(tool=tool, parameters=parameters),
                           TOOLS, SCHEMAS).valid


class StrictModeTests(unittest.TestCase):
    """Strict mode must keep rejecting these. It is the reliability signal."""

    def test_every_observed_shape_is_rejected_under_strict_validation(self):
        for tool, parameters in OBSERVED:
            with self.subTest(tool=tool, parameters=parameters):
                self.assertFalse(_valid(tool, parameters))

    def test_the_repaired_form_is_accepted(self):
        for tool, parameters in OBSERVED:
            normalized, notes = normalize_parameters(parameters, SCHEMAS[tool])
            with self.subTest(tool=tool):
                self.assertTrue(notes, "nothing was repaired")
                self.assertTrue(_valid(tool, normalized),
                                f"{tool}: {normalized} still invalid")

    def test_a_well_formed_call_is_untouched(self):
        parameters = {"count": 1, "basis": "coordinate"}
        normalized, notes = normalize_parameters(parameters, SCHEMAS["poll_set"])
        self.assertEqual(normalized, parameters)
        self.assertEqual(notes, ())


class UnwrapDepthTests(unittest.TestCase):
    """Bounded, and it must refuse to guess."""

    def _direction(self, value):
        return normalize_parameters(
            {"reference": "custom", "direction": value}, SCHEMAS["direction_step"])

    def test_one_level(self):
        normalized, notes = self._direction({"item": [1.0, 0.0]})
        self.assertEqual(normalized["direction"], [1.0, 0.0])
        self.assertIn("unwrapped 1 single-key object level(s)", notes[0])

    def test_two_levels(self):
        normalized, notes = self._direction({"item": {"item": [1.0, 0.0]}})
        self.assertEqual(normalized["direction"], [1.0, 0.0])
        self.assertIn("unwrapped 2 single-key object level(s)", notes[0])

    def test_the_depth_limit_holds(self):
        deep = [1.0, 0.0]
        for _ in range(MAX_UNWRAP_DEPTH + 1):
            deep = {"item": deep}
        normalized, notes = self._direction(deep)
        self.assertEqual(notes, (), "unwrapped past the declared limit")
        self.assertFalse(_valid("direction_step", normalized))

    def test_exactly_at_the_limit_is_still_unwrapped(self):
        deep = [1.0, 0.0]
        for _ in range(MAX_UNWRAP_DEPTH):
            deep = {"item": deep}
        normalized, _ = self._direction(deep)
        self.assertEqual(normalized["direction"], [1.0, 0.0])

    def test_a_multi_key_object_is_never_unwrapped(self):
        """Two keys is data, not packaging. Guessing here would be wrong."""

        normalized, notes = self._direction({"x": 1.0, "y": 0.0})
        self.assertEqual(notes, ())
        self.assertFalse(_valid("direction_step", normalized))

    def test_a_wrapper_that_never_reaches_an_array_is_left_alone(self):
        normalized, notes = self._direction({"a": {"b": "not a list"}})
        self.assertEqual(notes, ())
        self.assertFalse(_valid("direction_step", normalized))

    def test_an_empty_object_is_left_alone(self):
        normalized, notes = self._direction({})
        self.assertEqual(notes, ())
        self.assertFalse(_valid("direction_step", normalized))

    def test_a_json_encoded_array_string_still_works(self):
        normalized, notes = self._direction("[1.0, 0.0]")
        self.assertEqual(normalized["direction"], [1.0, 0.0])
        self.assertTrue(notes)

    def test_items_inside_an_unwrapped_array_are_coerced(self):
        normalized, notes = self._direction({"item": ["1.0", "0.0"]})
        self.assertEqual(normalized["direction"], [1.0, 0.0])
        self.assertGreaterEqual(len(notes), 2, "unwrap and item coercion")


class GatewayIntegrationTests(unittest.TestCase):
    """Through the real gateway, in a real episode."""

    def _episode(self, script, coercion, maxfev=12):
        events = []

        class Runner:
            def bind_model(self, model): pass

            def describe(self):
                return {"class": "R", "harness_id": "t", "contract": "t/1"}

            def run(self, task, gateway):
                for tool, parameters in script:
                    events.append(gateway.call(
                        "execute_action",
                        {"tool": tool, "parameters": parameters, "rationale": "x"}))
                    if gateway.done:
                        break
                return {}

        def objective(x):
            x = list(x)
            return float((1.5 - x[0] + x[0] * x[1]) ** 2)

        result = minimize(objective, np.array([0.8, 0.8]), runner=Runner(),
                          toolset="nexteval.toolset/1",
                          options={"maxfev": maxfev, "seed": 3,
                                   "param_coercion": coercion})
        return result, events

    def test_strict_rejects_every_observed_shape_through_the_gateway(self):
        result, events = self._episode(OBSERVED, "strict")
        self.assertEqual(result.invalid_action_count, len(OBSERVED))
        for event in events:
            self.assertFalse(event.get("ok", False))

    def test_lossless_accepts_every_observed_shape_through_the_gateway(self):
        result, events = self._episode(OBSERVED, "lossless")
        self.assertEqual(result.invalid_action_count, 0,
                         "a shape survived repair and was rejected")
        for event in events:
            self.assertTrue(event.get("ok", False), json.dumps(event)[:200])

    def test_lossless_still_counts_every_shape_as_a_contract_violation(self):
        """A repaired call is executable but the provider still failed."""

        result, _ = self._episode(OBSERVED, "lossless")
        self.assertGreaterEqual(result.raw_schema_issue_count, len(OBSERVED))

    def test_the_repairs_are_recorded_and_not_silent(self):
        result, _ = self._episode(OBSERVED, "lossless")
        self.assertGreater(result.raw_schema_issue_count, 0)

    def test_an_unrepairable_shape_is_still_rejected_under_lossless(self):
        """Lossless is a repair for packaging, not a bypass of validation."""

        result, events = self._episode(
            [("direction_step", {"reference": "custom",
                                 "direction": {"x": 1.0, "y": 0.0}})],
            "lossless")
        self.assertEqual(result.invalid_action_count, 1)
        self.assertFalse(events[0].get("ok", False))

    def test_the_rejection_message_is_actionable(self):
        _, events = self._episode(
            [("poll_set", {"count": "1"})], "strict")
        payload = json.dumps(events[0])
        self.assertIn("count", payload)
        self.assertIn("valid_example", payload)




class RejectionCategoryTests(unittest.TestCase):
    """Every refused call must say WHICH KIND of refusal it was.

    A trace that records `ok: false` and nothing else cannot distinguish a
    provider serialization bug from the kernel correctly refusing an
    impossible request. Those are different findings and only one of them is
    a defect. The category is emitted at the site that knows the cause, not
    inferred downstream from prose.
    """

    def _payloads(self):
        seen = {}

        class Probe:
            def bind_model(self, model): pass

            def describe(self):
                return {"class": "P", "harness_id": "t", "contract": "t/1"}

            def run(self, task, gateway):
                seen["schema"] = gateway.call("execute_action", {
                    "tool": "poll_set", "parameters": {"count": "1"},
                    "rationale": "x"})
                seen["precondition"] = gateway.call("execute_action", {
                    "tool": "directional_probe",
                    "parameters": {"reference": "model_descent", "h": 0.1},
                    "rationale": "x"})
                seen["unknown_tool"] = gateway.call("submit_action", {})
                seen["ok"] = gateway.call("execute_action", {
                    "tool": "poll_set", "parameters": {"count": 1},
                    "rationale": "x"})
                gateway.call("finalize", {"reason": "done"})
                return {}

        def objective(x):
            x = list(x)
            return float((1.5 - x[0] + x[0] * x[1]) ** 2)

        minimize(objective, np.array([0.8, 0.8]), runner=Probe(),
                 toolset="nexteval.toolset/1", options={"maxfev": 10, "seed": 3, "param_coercion": "strict"})
        return seen

    def test_a_bad_type_is_a_schema_rejection(self):
        self.assertEqual(self._payloads()["schema"]["rejection_category"], "schema")

    def test_an_unsatisfiable_state_is_a_precondition_rejection(self):
        """The kernel refusing an impossible request is not a defect."""

        payload = self._payloads()["precondition"]
        self.assertEqual(payload["rejection_category"], "precondition")
        self.assertFalse(payload["ok"])

    def test_a_wrong_tool_name_is_an_unknown_tool_rejection(self):
        self.assertEqual(self._payloads()["unknown_tool"]["rejection_category"],
                         "unknown_tool")

    def test_an_accepted_call_carries_no_category(self):
        self.assertNotIn("rejection_category", self._payloads()["ok"])

    def test_every_emitted_category_is_declared(self):
        from nexteval.engine.episode import DFOTaskEnvironment

        declared = set(DFOTaskEnvironment.REJECTION_CATEGORIES)
        for key, payload in self._payloads().items():
            category = payload.get("rejection_category")
            if category is None:
                continue
            with self.subTest(case=key):
                self.assertIn(category, declared)

    def test_coercions_are_disclosed_not_hidden(self):
        """The agent is told what was changed on its behalf."""

        seen = {}

        class Probe:
            def bind_model(self, model): pass

            def describe(self):
                return {"class": "P", "harness_id": "t", "contract": "t/1"}

            def run(self, task, gateway):
                seen["repaired"] = gateway.call("execute_action", {
                    "tool": "direction_step",
                    "parameters": {"reference": "custom",
                                   "direction": {"item": ["1.0", "0.0"]}},
                    "rationale": "x"})
                gateway.call("finalize", {"reason": "done"})
                return {}

        def objective(x):
            x = list(x)
            return float((1.5 - x[0] + x[0] * x[1]) ** 2)

        minimize(objective, np.array([0.8, 0.8]), runner=Probe(),
                 toolset="nexteval.toolset/1",
                 options={"maxfev": 10, "seed": 3,
                          "param_coercion": "lossless"})
        payload = seen["repaired"]
        self.assertTrue(payload.get("ok"))
        self.assertTrue(payload.get("coercions_applied"),
                        "a repaired call must say what was repaired")

    def test_the_rejection_reason_is_credential_redacted(self):
        source = (Path(__file__).resolve().parents[1]
                  / "src/nexteval/engine/episode.py").read_text()
        self.assertIn('"error": redact_credentials(', source)


class ActionSurfaceTests(unittest.TestCase):
    """`per_tool` makes an unknown tool NAME impossible by construction.

    225 of the 480 classified rejections in the archive are one string:
    `Unknown proposal tool: linear_model_step` -- a name from another
    catalog emitted against this one. Validation catches it; a
    schema-aware provider offered only declared tools cannot emit it at all.
    """

    def test_per_tool_declares_exactly_the_registry_tools(self):
        from nexteval.agent.task_tools import ACTION_TOOL_PREFIX, action_tool_specs

        specs = action_tool_specs(REGISTRY)
        declared = {s.name[len(ACTION_TOOL_PREFIX):] for s in specs}
        self.assertEqual(declared, set(TOOLS))

    def test_an_invented_name_is_not_declarable(self):
        from nexteval.agent.task_tools import action_tool_specs

        names = {s.name for s in action_tool_specs(REGISTRY)}
        for invented in ("act_linear_model_step", "act_direct_poll",
                         "act_restart", "act_free_point"):
            with self.subTest(invented=invented):
                self.assertNotIn(invented, names)

    def test_each_declared_tool_closes_its_argument_schema(self):
        from nexteval.agent.task_tools import action_tool_specs

        for spec in action_tool_specs(REGISTRY):
            with self.subTest(tool=spec.name):
                self.assertIs(spec.input_schema.get("additionalProperties"), False)

    def test_the_declared_schema_is_the_catalog_schema(self):
        """One source: a divergence here would reintroduce the name drift."""

        from nexteval.agent.task_tools import ACTION_TOOL_PREFIX, action_tool_specs

        wrapper = {"purpose", "rationale"}
        for spec in action_tool_specs(REGISTRY):
            tool = spec.name[len(ACTION_TOOL_PREFIX):]
            declared = set(spec.input_schema.get("properties") or {}) - wrapper
            catalog = set((SCHEMAS[tool].get("properties") or {}))
            with self.subTest(tool=tool):
                self.assertEqual(declared, catalog)

    def test_the_action_surface_is_recorded_in_the_summary(self):
        """83 archived cells cannot say which surface they used."""

        import glob
        import tempfile

        class Probe:
            def bind_model(self, model): pass

            def describe(self):
                return {"class": "P", "harness_id": "t", "contract": "t/1"}

            def run(self, task, gateway):
                gateway.call("finalize", {"reason": "done"})
                return {}

        def objective(x):
            x = list(x)
            return float((1.5 - x[0] + x[0] * x[1]) ** 2)

        with tempfile.TemporaryDirectory() as root:
            minimize(objective, np.array([0.8, 0.8]), runner=Probe(),
                     toolset="nexteval.toolset/1",
                     options={"maxfev": 6, "seed": 3, "run_dir": root,
                              "trace": "debug", "param_coercion": "strict"})
            path = glob.glob(root + "/**/summary.json", recursive=True)[0]
            summary = json.loads(Path(path).read_text())
        self.assertEqual(summary["action_surface"], "generic")
        self.assertEqual(summary["param_coercion"], "strict")


if __name__ == "__main__":
    unittest.main()
