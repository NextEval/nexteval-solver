"""TraceConfig tiers, precedence, the boolean shorthand, and no-write default."""
from __future__ import annotations

import json
import os
import pathlib
import tempfile
import unittest

import numpy as np

from nexteval import TraceConfig, minimize
from nexteval.options import SolverOptions
from nexteval.engine.autopilot import AutopilotRunner


def _run(tmp: str, **options):
    return minimize(
        lambda x: float(x @ x),
        np.array([1.5, -0.5]),
        options={"maxfev": 6, "seed": 3, "run_dir": os.path.join(tmp, "runs"), **options},
        runner=AutopilotRunner(), toolset="nexteval.toolset/1",
    )


def _events(result) -> list[dict]:
    path = pathlib.Path(result.trace_path) / "events.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


class TraceConfigTests(unittest.TestCase):
    def test_default_is_off_and_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = _run(tmp)
            self.assertIsNone(result.trace_path)
            self.assertEqual(os.listdir(tmp), [])  # not even run_dir created
            # mandatory in-memory ledger invariants hold regardless
            self.assertEqual(result.nfev, result.ledger_length)

    def test_summary_writes_manifest_and_summary_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = _run(tmp, trace="summary")
            root = pathlib.Path(result.trace_path)
            self.assertTrue((root / "manifest.json").exists())
            self.assertTrue((root / "summary.json").exists())
            self.assertFalse((root / "events.jsonl").exists())

    def test_trajectory_event_set(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = _run(tmp, trace="trajectory")
            kinds = {event["type"] for event in _events(result)}
            self.assertIn("evaluation", kinds)
            self.assertIn("decision", kinds)
            self.assertIn("transition", kinds)
            self.assertNotIn("tool_read", kinds)

    def test_manifest_carries_replay_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = _run(tmp, trace="debug")
            manifest = json.loads(
                (pathlib.Path(result.trace_path) / "manifest.json").read_text())
            self.assertEqual(manifest["trace_config"]["preset"], "debug")
            self.assertEqual(manifest["seed"], 3)
            self.assertEqual(manifest["options"]["trace"]["preset"], "debug")

    def test_unknown_preset_and_profile_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SolverOptions(trace="verbose").validate()
        with self.assertRaises(ValueError):
            SolverOptions(profile="prod").validate()
        with self.assertRaises(ValueError):
            TraceConfig.from_preset("everything")


if __name__ == "__main__":
    unittest.main()
