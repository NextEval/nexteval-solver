"""Task tools are specified once; every derived artifact must agree."""
from __future__ import annotations

import unittest
from pathlib import Path

from nexteval.agent import validate_parameters
from nexteval.agent.contracts import ModelToolCall
from nexteval.agent.session import READ_KINDS
from nexteval.agent.session_tools import SESSION_TOOLS
from nexteval.agent.task_tools import (
    GATEWAY_TOOLS,
    TASK_BUDGET_CLASSES,
    TASK_CONTRACT_VERSION,
    TASK_TOOLS,
    render_markdown,
    task_read_request_for,
    task_tool_specs,
)

ROOT = Path(__file__).resolve().parents[1]


class TaskToolSpecTests(unittest.TestCase):
    def test_read_and_memory_tools_are_the_session_objects(self) -> None:
        # Same objects, not copies: the specification cannot fork.
        session_by_id = {manual.tool_id: manual for manual in SESSION_TOOLS}
        for manual in TASK_TOOLS:
            if manual.tool_id in session_by_id:
                self.assertIs(manual, session_by_id[manual.tool_id])

    def test_manuals_are_complete_and_well_formed(self) -> None:
        seen = set()
        for manual in TASK_TOOLS:
            self.assertNotIn(manual.tool_id, seen)
            seen.add(manual.tool_id)
            self.assertIn(manual.budget_class, TASK_BUDGET_CLASSES)
            self.assertTrue(manual.summary and manual.output)
            self.assertIsNone(
                validate_parameters(dict(manual.example), dict(manual.input_schema)),
                f"{manual.tool_id} example fails its own schema",
            )

    def test_exactly_one_tool_spends_objective_evaluations(self) -> None:
        spenders = [m.tool_id for m in TASK_TOOLS
                    if m.budget_class == "objective-evaluations"]
        self.assertEqual(spenders, ["execute_action"])

    def test_no_record_or_log_tool_exists(self) -> None:
        names = {manual.tool_id for manual in TASK_TOOLS}
        for forbidden in ("record", "log", "append", "trace", "ledger"):
            for name in names:
                self.assertNotIn(forbidden, name)

    def test_gateway_tools_do_not_map_to_session_requests(self) -> None:
        for name in GATEWAY_TOOLS:
            call = ModelToolCall(id="t", name=name, arguments={})
            self.assertIsNone(task_read_request_for(call))

    def test_other_tools_map_onto_known_session_kinds(self) -> None:
        for manual in TASK_TOOLS:
            if manual.tool_id in GATEWAY_TOOLS:
                continue
            request = task_read_request_for(
                ModelToolCall(id="t", name=manual.tool_id,
                              arguments=dict(manual.example))
            )
            self.assertIsNotNone(request)
            self.assertIn(request["kind"], READ_KINDS, manual.tool_id)

    def test_wire_specs_are_generated_from_the_manuals(self) -> None:
        specs = {spec.name: spec for spec in task_tool_specs()}
        self.assertEqual(set(specs), {m.tool_id for m in TASK_TOOLS})
        for manual in TASK_TOOLS:
            self.assertEqual(specs[manual.tool_id].description, manual.summary)


class GeneratedDocumentTests(unittest.TestCase):
    def test_committed_manual_matches_the_source(self) -> None:
        from nexteval.catalog.render_task_tools import render

        committed = (ROOT / "docs" / "task-tools.md").read_text(encoding="utf-8")
        self.assertEqual(
            committed,
            render(),
            "docs/task-tools.md is stale; regenerate with\n"
            "  python -m nexteval.catalog.render_task_tools > docs/task-tools.md",
        )

    def test_contract_version_is_stated(self) -> None:
        self.assertIn(TASK_CONTRACT_VERSION, render_markdown())


if __name__ == "__main__":
    unittest.main()
