"""Declarative conditional parameters, and truthful radius wording.

Two protocol-reliability defects observed in replicated agent episodes,
both independent of any performance hypothesis:

(a) three of five episodes emitted an invalid ``direction_step`` because
    the provider-visible schema marked ``direction`` optional while
    execution required it for ``reference='custom'``. The fix is a
    GENERAL, declarative conditional-parameter contract carried by
    ``ToolManual`` — the generated JSON Schema and the internal shape
    validator read the SAME emitted condition, so they cannot disagree —
    covering ``direction_step`` and ``directional_probe``, which share
    the source-of-direction contract. Named references additionally may
    not carry a stray ``direction``, so the source is unambiguous.

(b) the ``model_step`` manual claimed a high ratio means "the radius
    expanded" and that it is the only tool that can expand the radius.
    Both are false against the kernel's registered update branches.

Scope of the agreement claim, deliberately narrow: these tests cover
PARAMETER SHAPE and CONDITIONAL LEGALITY only. They do NOT claim that
every schema-valid action can execute — state-dependent preconditions
(no usable model for ``model_descent``, no improving step yet for
``last_successful_step``, an unavailable covariance axis) legitimately
fail at runtime and are a separate contract.
"""
from __future__ import annotations

import json
import unittest

import numpy as np

from nexteval.agent import validate_parameters
from nexteval.catalog.manuals import DIRECTION_STEP, DIRECTIONAL_PROBE, MODEL_STEP
from nexteval.catalog.spec import ConditionalRequirement
from nexteval.catalog import TOOL_MANUALS
from tests.test_catalog_tools import make_catalog_snapshot

SOURCE_CONTRACT_MANUALS = (DIRECTION_STEP, DIRECTIONAL_PROBE)


def _named_references(manual):
    return [c for c in manual.parameter("reference").choices if c != "custom"]


class DeclarativeContractTests(unittest.TestCase):
    """The contract lives on ToolManual, not in a per-tool validator hack."""

    def test_both_source_of_direction_tools_declare_it(self) -> None:
        for manual in SOURCE_CONTRACT_MANUALS:
            declared = manual.conditional_requirements
            self.assertTrue(declared, f"{manual.tool_id} declares no condition")
            rule = declared[0]
            self.assertIsInstance(rule, ConditionalRequirement)
            self.assertEqual(rule.parameter, "reference")
            self.assertEqual(rule.when_value, "custom")
            self.assertEqual(rule.dependent, "direction")

    def test_contract_is_validated_at_construction(self) -> None:
        # A rule naming a parameter the tool does not have, or a value
        # outside the discriminator's choices, is a specification bug and
        # must fail loudly rather than silently never firing.
        for bad in (
            ConditionalRequirement("nope", "custom", "direction"),
            ConditionalRequirement("reference", "custom", "nope"),
            ConditionalRequirement("reference", "not-a-choice", "direction"),
        ):
            with self.assertRaises(ValueError, msg=f"accepted {bad}"):
                DIRECTION_STEP.replace_conditional_requirements((bad,))

    def test_mechanism_is_generic_over_any_manual(self) -> None:
        # Same machinery, a different discriminator/dependent pair: the
        # contract is a property of ToolManual, not of direction tools.
        manual = DIRECTIONAL_PROBE.replace_conditional_requirements(
            (ConditionalRequirement("stencil", "central", "h"),)
        )
        schema = manual.json_schema()
        self.assertIsNone(validate_parameters({"stencil": "central", "h": 0.5}, schema))
        self.assertIsNotNone(validate_parameters({"stencil": "central"}, schema))
        self.assertIsNotNone(
            validate_parameters({"stencil": "forward", "h": 0.5}, schema)
        )


class ShapeContractTests(unittest.TestCase):
    """Schema and internal validator enforce the identical rule."""

    def test_custom_without_vector_is_rejected(self) -> None:
        for manual in SOURCE_CONTRACT_MANUALS:
            error = validate_parameters({"reference": "custom"}, manual.json_schema())
            self.assertIsNotNone(error, f"{manual.tool_id} accepted custom w/o vector")
            self.assertIn("direction", error)

    def test_named_reference_with_a_stray_vector_is_rejected(self) -> None:
        for manual in SOURCE_CONTRACT_MANUALS:
            for reference in _named_references(manual):
                params = {"reference": reference, "direction": [1.0, 0.0]}
                error = validate_parameters(params, manual.json_schema())
                self.assertIsNotNone(
                    error, f"{manual.tool_id}/{reference} accepted a stray direction"
                )
                self.assertIn("direction", error)

    def test_named_reference_without_a_vector_is_accepted(self) -> None:
        for manual in SOURCE_CONTRACT_MANUALS:
            for reference in _named_references(manual):
                params = {"reference": reference}
                if reference == "coordinate":
                    params["index"] = 0
                self.assertIsNone(
                    validate_parameters(params, manual.json_schema()),
                    f"{manual.tool_id}/{reference} was rejected",
                )

    def test_omitted_reference_uses_the_named_default(self) -> None:
        # The default of both tools is a NAMED reference, so an omitted
        # discriminator must behave like the named case in both directions.
        for manual in SOURCE_CONTRACT_MANUALS:
            self.assertNotEqual(manual.parameter("reference").default, "custom")
            self.assertIsNone(validate_parameters({}, manual.json_schema()))
            self.assertIsNotNone(
                validate_parameters({"direction": [1.0, 0.0]}, manual.json_schema())
            )

    def test_custom_with_a_vector_passes_shape_then_reaches_runtime(self) -> None:
        # Schema legality is about SHAPE. Dimension, finiteness, and
        # nonzero-norm remain runtime checks, and must still fire.
        from nexteval.tools.catalog_tools.direct import DirectionStepTool

        snapshot, _ = make_catalog_snapshot()  # dimension 2
        schema = DIRECTION_STEP.json_schema()
        tool = DirectionStepTool()
        rng = np.random.default_rng(0)

        good = {"reference": "custom", "direction": [1.0, -0.5], "length": 1.0}
        self.assertIsNone(validate_parameters(good, schema))
        self.assertIsNotNone(tool.propose_batch(snapshot, good, rng))

        for bad, needle in (
            ({"reference": "custom", "direction": [1.0, 2.0, 3.0]}, "components"),
            ({"reference": "custom", "direction": [0.0, 0.0]}, "zero length"),
        ):
            self.assertIsNone(
                validate_parameters(bad, schema), "shape check should pass"
            )
            with self.assertRaises(ValueError) as caught:
                tool.propose_batch(snapshot, bad, rng)
            self.assertIn(needle, str(caught.exception))

    def test_documented_good_examples_satisfy_the_shape_contract(self) -> None:
        for manual in TOOL_MANUALS:
            schema = manual.json_schema()
            for example in manual.good_examples:
                self.assertIsNone(
                    validate_parameters(dict(example.parameters), schema),
                    f"{manual.tool_id} good example violates its own schema: "
                    f"{dict(example.parameters)}",
                )


class ProviderSchemaTests(unittest.TestCase):
    """The condition must survive the per-tool wrapper and stay portable."""

    def _wrapped(self):
        from nexteval.agent.task_tools import action_tool_specs
        from nexteval.tools import resolve_toolset

        specs = {s.name: s for s in action_tool_specs(resolve_toolset("nexteval.toolset/1"))}
        return specs

    def test_wrapper_preserves_the_condition(self) -> None:
        specs = self._wrapped()
        for manual in SOURCE_CONTRACT_MANUALS:
            schema = specs["act_" + manual.tool_id].input_schema
            # Wrapper fields present ...
            self.assertIn("purpose", schema["properties"])
            self.assertIn("rationale", schema["properties"])
            # ... and the condition still enforced, including on the
            # wrapped schema the provider actually receives.
            self.assertIn("allOf", schema)
            self.assertIsNotNone(
                validate_parameters(
                    {"reference": "custom", "purpose": "exploit"}, schema
                )
            )
            self.assertIsNone(
                validate_parameters(
                    {
                        "reference": "custom",
                        "direction": [1.0, 0.0],
                        "purpose": "exploit",
                        "rationale": "because",
                    },
                    schema,
                )
            )

    def test_condition_survives_the_anthropic_wire_format(self) -> None:
        # ToolSpec.to_dict is what the Anthropic-compatible client puts
        # in body["tools"][i]["input_schema"]; the condition must still be
        # there after that hop and after a JSON round trip. (No provider
        # call: this pins serialisation, not provider-side enforcement.)
        for manual in SOURCE_CONTRACT_MANUALS:
            spec = self._wrapped()["act_" + manual.tool_id]
            wire = json.loads(json.dumps(spec.to_dict()))
            schema = wire["input_schema"]
            self.assertEqual(schema["allOf"], list(spec.input_schema["allOf"]))
            self.assertIsNotNone(
                validate_parameters({"reference": "custom"}, schema),
                "condition lost in the wire format",
            )

    def test_emitted_schema_is_portable_json_schema(self) -> None:
        # Anthropic-compatible tool schemas are plain JSON Schema
        # objects: serialisable, object-typed, and built only from
        # standard keywords. (No provider call is made here.)
        allowed = {
            "type", "properties", "required", "additionalProperties", "items",
            "enum", "minimum", "maximum", "minItems", "maxItems", "description",
            "allOf", "if", "then", "else", "not", "anyOf", "const",
        }

        def walk(node, path="root"):
            if isinstance(node, dict):
                for key, value in node.items():
                    if key in ("properties",):
                        for name, sub in value.items():
                            walk(sub, f"{path}.{name}")
                        continue
                    self.assertIn(key, allowed, f"non-standard keyword at {path}: {key}")
                    walk(value, f"{path}.{key}")
            elif isinstance(node, list):
                for index, item in enumerate(node):
                    walk(item, f"{path}[{index}]")

        for spec in self._wrapped().values():
            schema = spec.input_schema
            self.assertEqual(schema["type"], "object")
            json.dumps(schema)  # must serialise
            walk(schema, spec.name)


class ModelStepWordingTests(unittest.TestCase):
    """The manual must state the kernel's registered branches, truthfully."""

    def test_success_signal_distinguishes_boundary_from_interior(self) -> None:
        text = MODEL_STEP.success_signal.lower()
        self.assertIn("boundary", text)
        self.assertIn("interior", text)
        self.assertIn("hold", text)

    def test_interactions_no_longer_claims_sole_expansion(self) -> None:
        text = MODEL_STEP.interactions.lower()
        self.assertNotIn("only tool that can expand", text)
        self.assertIn("boundary", text)
        # Non-model actions have their own rule and do expand on improvement.
        self.assertIn("improvement", text)

    def test_wording_is_attributed_to_this_solver_not_to_a_theorem(self) -> None:
        blob = (MODEL_STEP.success_signal + " " + MODEL_STEP.interactions).lower()
        self.assertNotIn("theorem", blob)
        self.assertTrue(
            "this solver" in blob or "registered" in blob or "kernel" in blob,
            MODEL_STEP.interactions,
        )


if __name__ == "__main__":
    unittest.main()
