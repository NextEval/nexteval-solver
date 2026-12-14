"""Audit of every tool surface the agent can see: input, output, use case.

Three surfaces are exposed to a task agent, and each has a manual that is the
single source of truth for its schema, its prompt text and its docs:

- **session tools** (``agent/session_tools.py``) -- read/memory;
- **task tools** (``agent/task_tools.py``) -- the above plus ``get_state``,
  ``execute_action``, ``finalize``;
- **catalog tools and observations** (``catalog/manuals.py``) -- the
  proposal actions and the diagnostics behind ``read_manual`` /
  ``read_diagnostic``.

This file audits the CONTRACT of each, exhaustively and by enumeration, so a
tool added later cannot ship without an input schema, an output description,
a stated use case, or a budget class. Drift tests elsewhere check the
generated docs match; this checks the contracts are complete and coherent.

It also pins the structured-error behaviour for unknown ids: the observed
``read_manual{tool_id: "act_model_step"}`` failures returned a bare KeyError
naming no valid ids, costing a tool call each to recover from.

Offline only.
"""
from __future__ import annotations

import unittest

from nexteval.agent.contracts import ACTION_TOOL_PREFIX, unknown_id_message
from nexteval.agent.session_tools import SESSION_TOOLS
from nexteval.agent.task_tools import TASK_TOOLS, task_tool_specs
from nexteval.catalog import toolset_catalog


class SessionToolContractTests(unittest.TestCase):
    """Every session tool declares a complete, coherent contract."""

    def test_every_tool_has_the_full_contract(self) -> None:
        for manual in SESSION_TOOLS:
            with self.subTest(tool=manual.tool_id):
                self.assertTrue(manual.tool_id, "missing tool_id")
                self.assertTrue(manual.summary.strip(), "missing summary")
                self.assertTrue(str(manual.output).strip(), "missing output")
                self.assertIsInstance(manual.input_schema, dict)
                self.assertEqual(manual.input_schema.get("type"), "object")

    def test_input_schemas_are_well_formed_json_schema(self) -> None:
        for manual in SESSION_TOOLS:
            with self.subTest(tool=manual.tool_id):
                schema = dict(manual.input_schema)
                properties = schema.get("properties", {})
                self.assertIsInstance(properties, dict)
                for name, spec in properties.items():
                    self.assertIsInstance(spec, dict, name)
                    self.assertIn("type", spec, f"{manual.tool_id}.{name} has no type")
                for required in schema.get("required", ()):
                    self.assertIn(
                        required,
                        properties,
                        f"{manual.tool_id} requires undeclared {required!r}",
                    )

    def test_every_declared_property_is_documented(self) -> None:
        """A parameter with no description is a parameter the agent guesses."""

        for manual in SESSION_TOOLS:
            for name, spec in dict(manual.input_schema).get("properties", {}).items():
                with self.subTest(tool=manual.tool_id, parameter=name):
                    self.assertTrue(
                        str(spec.get("description", "")).strip(),
                        f"{manual.tool_id}.{name} has no description",
                    )

    def test_examples_validate_against_their_own_schema(self) -> None:
        """A manual's example must be a legal call, or it teaches an error."""

        for manual in SESSION_TOOLS:
            example = getattr(manual, "example", None)
            if not example:
                continue
            with self.subTest(tool=manual.tool_id):
                schema = dict(manual.input_schema)
                properties = schema.get("properties", {})
                for key in example:
                    self.assertIn(
                        key,
                        properties,
                        f"{manual.tool_id} example uses undeclared {key!r}",
                    )
                for required in schema.get("required", ()):
                    self.assertIn(
                        required,
                        example,
                        f"{manual.tool_id} example omits required {required!r}",
                    )

    def test_tool_ids_are_unique(self) -> None:
        ids = [manual.tool_id for manual in SESSION_TOOLS]
        self.assertEqual(len(ids), len(set(ids)), ids)

    def test_specs_match_the_manuals_one_for_one(self) -> None:
        specs = tuple(manual.tool_spec() for manual in SESSION_TOOLS)
        self.assertEqual(
            [spec.name for spec in specs], [m.tool_id for m in SESSION_TOOLS]
        )
        for spec, manual in zip(specs, SESSION_TOOLS):
            self.assertEqual(dict(spec.input_schema), dict(manual.input_schema))
            self.assertTrue(spec.description.strip())


class TaskToolContractTests(unittest.TestCase):
    def test_every_task_tool_declares_a_budget_class(self) -> None:
        """Budget class is what makes 'nothing an agent tries is free' true."""

        for manual in TASK_TOOLS:
            with self.subTest(tool=manual.tool_id):
                self.assertTrue(
                    str(getattr(manual, "budget_class", "")).strip(),
                    f"{manual.tool_id} declares no budget class",
                )

    def test_exactly_one_tool_spends_evaluations(self) -> None:
        """The action/ledger split: only execute_action reaches the objective."""

        spenders = [
            manual.tool_id
            for manual in TASK_TOOLS
            if "evaluation" in str(getattr(manual, "budget_class", "")).lower()
        ]
        self.assertEqual(spenders, ["execute_action"], spenders)

    def test_task_surface_is_the_session_surface_plus_five(self) -> None:
        session_ids = {m.tool_id for m in SESSION_TOOLS}
        task_ids = {m.tool_id for m in TASK_TOOLS}
        self.assertEqual(
            task_ids - session_ids,
            {"get_situation", "get_state", "preview_model", "execute_action", "finalize"},
        )

    def test_no_record_or_log_tool_is_exposed(self) -> None:
        """Recording is the environment's job; an agent cannot write evidence."""

        forbidden = {"record", "log", "append_ledger", "write_trace", "report"}
        for manual in TASK_TOOLS:
            self.assertNotIn(manual.tool_id, forbidden)

    def test_specs_match_the_manuals_one_for_one(self) -> None:
        specs = task_tool_specs()
        self.assertEqual(
            [spec.name for spec in specs], [m.tool_id for m in TASK_TOOLS]
        )
        for spec, manual in zip(specs, TASK_TOOLS):
            self.assertEqual(dict(spec.input_schema), dict(manual.input_schema))


class CatalogContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = toolset_catalog()

    def test_every_tool_manual_is_complete(self) -> None:
        for manual in self.catalog.tools:
            with self.subTest(tool=manual.tool_id):
                self.assertTrue(manual.summary.strip())
                self.assertTrue(manual.parameters, "no parameters declared")

    def test_every_observation_manual_is_complete(self) -> None:
        for manual in self.catalog.observations:
            with self.subTest(observation=manual.tool_id):
                self.assertTrue(manual.summary.strip())
                self.assertTrue(manual.fields, "no fields documented")
                for name, text in manual.fields.items():
                    self.assertTrue(str(text).strip(), f"{manual.tool_id}.{name}")

    def test_generated_schemas_are_object_typed_with_documented_properties(
        self,
    ) -> None:
        for manual in self.catalog.tools:
            schema = manual.json_schema()
            with self.subTest(tool=manual.tool_id):
                self.assertEqual(schema.get("type"), "object")
                for name, spec in schema.get("properties", {}).items():
                    self.assertTrue(
                        str(spec.get("description", "")).strip(),
                        f"{manual.tool_id}.{name} undocumented",
                    )

    def test_ids_are_unique_across_tools_and_observations(self) -> None:
        tools = list(self.catalog.tool_ids())
        observations = list(self.catalog.observation_ids())
        self.assertEqual(len(tools), len(set(tools)))
        self.assertEqual(len(observations), len(set(observations)))
        self.assertEqual(
            set(tools) & set(observations),
            set(),
            "an id means two different things",
        )

    def test_fingerprint_is_stable_and_covers_the_manuals(self) -> None:
        self.assertEqual(self.catalog.fingerprint(), toolset_catalog().fingerprint())


class UnknownIdErrorTests(unittest.TestCase):
    """An unknown id must be actionable."""

    def setUp(self) -> None:
        self.catalog = toolset_catalog()

    def test_unknown_tool_id_lists_the_valid_ids(self) -> None:
        with self.assertRaises(KeyError) as caught:
            self.catalog.tool("nonsense")
        message = str(caught.exception)
        self.assertIn("Valid:", message)
        self.assertIn("model_step", message)

    def test_action_prefix_is_named_not_aliased(self) -> None:
        """`act_model_step` must fail, and must say why. Never resolve it."""

        with self.assertRaises(KeyError) as caught:
            self.catalog.tool("act_model_step")
        message = str(caught.exception)
        self.assertIn("action-tool name", message)
        self.assertIn("'model_step'", message)
        self.assertIn("drop the", message)

    def test_unknown_observation_id_lists_the_valid_ids(self) -> None:
        with self.assertRaises(KeyError) as caught:
            self.catalog.observation("act_geometry")
        message = str(caught.exception)
        self.assertIn("geometry", message)
        self.assertIn("Valid:", message)

    def test_prefixed_id_with_no_real_counterpart_gets_no_false_hint(self) -> None:
        message = unknown_id_message("tool id", "act_invented", ["model_step"])
        self.assertNotIn("drop the", message)
        self.assertIn("Valid:", message)

    def test_message_is_deterministic_and_sorted(self) -> None:
        first = unknown_id_message("tool id", "x", ["b", "a", "c"])
        second = unknown_id_message("tool id", "x", ["c", "b", "a"])
        self.assertEqual(first, second)
        self.assertIn("['a', 'b', 'c']", first)

    def test_prefix_constant_matches_the_action_surface(self) -> None:
        from nexteval.agent.task_tools import action_tool_name

        self.assertTrue(
            action_tool_name("model_step").startswith(ACTION_TOOL_PREFIX)
        )


if __name__ == "__main__":
    unittest.main()
