"""Read and memory tools are specified once; every derived artifact must agree."""
from __future__ import annotations

import unittest
from nexteval.agent import validate_parameters
from nexteval.agent.contracts import ModelToolCall
from nexteval.agent.session import READ_KINDS, DecisionSession, SessionBudget
from nexteval.agent.session_tools import (
    BUDGET_CLASSES,
    SESSION_TOOLS,
    session_request_for,
)


class SessionToolSpecTests(unittest.TestCase):
    def test_manuals_are_complete_and_well_formed(self) -> None:
        seen = set()
        for manual in SESSION_TOOLS:
            self.assertNotIn(manual.tool_id, seen)
            seen.add(manual.tool_id)
            self.assertIn(manual.budget_class, BUDGET_CLASSES)
            self.assertTrue(manual.summary and manual.output)
            schema = dict(manual.input_schema)
            self.assertEqual(schema.get("type"), "object")
            # Closed schemas: a provider cannot smuggle unknown arguments.
            self.assertFalse(schema.get("additionalProperties", False))

    def test_every_example_satisfies_its_own_schema(self) -> None:
        for manual in SESSION_TOOLS:
            self.assertIsNone(
                validate_parameters(dict(manual.example), dict(manual.input_schema)),
                f"{manual.tool_id} example fails its own schema",
            )

    def test_wire_specs_are_generated_from_the_manuals(self) -> None:
        specs = {spec.name: spec for spec in (m.tool_spec() for m in SESSION_TOOLS)}
        self.assertEqual(set(specs), {m.tool_id for m in SESSION_TOOLS})
        for manual in SESSION_TOOLS:
            self.assertEqual(specs[manual.tool_id].description, manual.summary)
            self.assertEqual(
                specs[manual.tool_id].input_schema, dict(manual.input_schema)
            )

    def test_every_tool_maps_onto_a_known_session_kind(self) -> None:
        for manual in SESSION_TOOLS:
            call = ModelToolCall(
                id="t", name=manual.tool_id, arguments=dict(manual.example)
            )
            request = session_request_for(call)
            self.assertIsNotNone(request)
            self.assertIn(request["kind"], READ_KINDS, manual.tool_id)

    def test_unknown_tool_flows_through_the_charged_error_path(self) -> None:
        session = DecisionSession(
            observe=lambda name: {},
            observation_tools=(),
            manuals=None,
            knowledge=None,
            history_view=None,
            budget=SessionBudget(max_reads=4, max_chars=1000),
        )
        call = ModelToolCall(id="t", name="launch_rocket", arguments={"target": "moon"})
        result = session.serve(session_request_for(call) or {})
        self.assertFalse(result["ok"])
        self.assertEqual(session.reads_used, 1)  # charged, logged
        self.assertFalse(session.log[0].ok)


if __name__ == "__main__":
    unittest.main()
