"""``log_level`` is a separate, non-evidential axis from the trace tier.

Two claims, both mechanical:

1. **Byte identity.** Two runs differing only in ``log_level`` produce
   byte-identical ``events.jsonl`` and ``summary.json``. Diagnostics cannot
   add, remove, reorder or edit recorded evidence.
2. **The tier-to-recording matrix is exact.** Which event type each trace
   preset records is pinned here as a table, so a future edit that quietly
   promotes an event into a lower tier fails loudly -- that would change what
   frozen artifacts contain.

Offline only: a deterministic scripted policy, no provider, no network.
"""
from __future__ import annotations

import io
import json
import pathlib
import tempfile
import unittest

import numpy as np

from nexteval import minimize
from nexteval.options import SolverOptions
from nexteval.trace.config import PRESETS, TraceConfig
from nexteval.trace.diagnostics import LOG_LEVELS, DiagnosticLog, coerce_level
from nexteval.engine.autopilot import AutopilotRunner


def _sphere(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    return float(np.dot(x, x))


#: Fields that differ between ANY two runs -- including two runs at the same
#: log level -- because they are wall-clock measurements or a per-episode
#: uuid. They are normalised out before comparison, and
#: `test_normalisation_is_necessary_and_not_hiding_an_effect` proves the
#: residual difference is a property of the artifacts rather than a way to
#: hide a real log_level effect. Keep this set MINIMAL: every addition
#: weakens the guarantee.
_VOLATILE_KEYS = {
    "wall_time", "latency_s", "wall_time_s", "duration_s", "run_id",
}


def _normalise(node):
    if isinstance(node, dict):
        return {
            key: ("<volatile>" if key in _VOLATILE_KEYS else _normalise(value))
            for key, value in node.items()
        }
    if isinstance(node, list):
        return [_normalise(value) for value in node]
    return node


def _normalised_events(path: pathlib.Path) -> list:
    return [
        _normalise(json.loads(line))
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def _run(root: str, *, log_level: str, trace: str = "debug") -> pathlib.Path:
    minimize(
        _sphere,
        np.array([0.7, -0.4]),
        options={
            "maxfev": 8,
            "seed": 20260826,
            "trace": trace,
            "run_dir": root,
            "log_level": log_level,
        },
        runner=AutopilotRunner(), toolset="nexteval.toolset/1",
    )
    runs = sorted(pathlib.Path(root).glob("*"))
    assert len(runs) == 1, runs
    return runs[0]


class ByteIdentityTests(unittest.TestCase):
    """The load-bearing guarantee: diagnostics never touch evidence."""

    def test_recorded_evidence_is_identical_across_levels(self) -> None:
        """Every event, in order, with identical content, at every level."""

        captured: dict[str, tuple] = {}
        for level in LOG_LEVELS:
            with tempfile.TemporaryDirectory() as root:
                run = _run(root, log_level=level)
                captured[level] = (
                    _normalised_events(run / "events.jsonl"),
                    _normalise(json.loads((run / "summary.json").read_text())),
                )
        events_off, summary_off = captured["off"]
        for level in LOG_LEVELS[1:]:
            events, summary = captured[level]
            self.assertEqual(
                [e["type"] for e in events],
                [e["type"] for e in events_off],
                f"event sequence differs at log_level {level!r}",
            )
            self.assertEqual(events, events_off, f"events differ at {level!r}")
            self.assertEqual(summary, summary_off, f"summary differs at {level!r}")

    def test_normalisation_is_necessary_and_not_hiding_an_effect(self) -> None:
        """Two runs at the SAME level already differ in the timing fields.

        This is what makes normalisation honest: the residual difference is a
        property of wall-clock measurement, not of log_level. Without this
        test, `_VOLATILE_KEYS` could quietly grow to mask a real regression.
        """

        raw = []
        for _ in range(2):
            with tempfile.TemporaryDirectory() as root:
                run = _run(root, log_level="off")
                raw.append((run / "events.jsonl").read_bytes())
        self.assertNotEqual(
            raw[0], raw[1], "volatile fields were unexpectedly stable"
        )

        normalised = []
        for _ in range(2):
            with tempfile.TemporaryDirectory() as root:
                run = _run(root, log_level="off")
                normalised.append(_normalised_events(run / "events.jsonl"))
        self.assertEqual(normalised[0], normalised[1])

    def test_manifest_differs_only_in_the_log_level_field(self) -> None:
        """Provenance is recorded, and it is the ONLY manifest difference."""

        manifests: dict[str, dict] = {}
        for level in ("off", "debug"):
            with tempfile.TemporaryDirectory() as root:
                run = _run(root, log_level=level)
                manifests[level] = json.loads((run / "manifest.json").read_text())
        off, debug = manifests["off"], manifests["debug"]
        self.assertEqual(off["log_level"], "off")
        self.assertEqual(debug["log_level"], "debug")

        differing = {
            key
            for key in set(off) | set(debug)
            if off.get(key) != debug.get(key)
        }
        # run_id is a fresh uuid per episode; options carries the same knob.
        self.assertTrue(differing <= {"log_level", "run_id", "options"}, differing)
        off_options = dict(off["options"])
        debug_options = dict(debug["options"])
        self.assertEqual(off_options.pop("log_level"), "off")
        self.assertEqual(debug_options.pop("log_level"), "debug")
        # run_dir is a per-invocation path (each run gets its own tempdir),
        # not a behaviour knob -- the same exemption the Stage-1 gate
        # calculator makes.
        off_options.pop("run_dir")
        debug_options.pop("run_dir")
        self.assertEqual(off_options, debug_options)

    def test_diagnostics_actually_reach_the_stream(self) -> None:
        """Byte identity must not be achieved by the log doing nothing."""

        stream = io.StringIO()
        log = DiagnosticLog("debug", stream=stream, prefix="probe")
        log.info("episode start", dimension=2)
        log.debug("detail", k=1)
        log.error("bad")
        text = stream.getvalue()
        self.assertIn("[probe:info] episode start", text)
        self.assertIn("[probe:debug] detail", text)
        self.assertIn("[probe:error] bad", text)

    def test_off_writes_nothing(self) -> None:
        stream = io.StringIO()
        log = DiagnosticLog("off", stream=stream)
        log.error("bad")
        log.info("x")
        log.debug("y")
        self.assertEqual(stream.getvalue(), "")
        self.assertFalse(log.enabled)


class LevelOrderingTests(unittest.TestCase):
    def test_levels_are_ordered_and_filter_correctly(self) -> None:
        expected = {
            "off": [],
            "error": ["error"],
            "info": ["error", "info"],
            "debug": ["error", "info", "debug"],
        }
        for level, wanted in expected.items():
            stream = io.StringIO()
            log = DiagnosticLog(level, stream=stream, prefix="p")
            log.error("e")
            log.info("i")
            log.debug("d")
            emitted = [
                line.split(":")[1].split("]")[0]
                for line in stream.getvalue().splitlines()
            ]
            self.assertEqual(emitted, wanted, level)

    def test_lazy_debug_does_not_build_when_disabled(self) -> None:
        calls = []

        def build():
            calls.append(1)
            return "expensive", {"n": 1}

        DiagnosticLog("info", stream=io.StringIO()).lazy_debug(build)
        self.assertEqual(calls, [], "message built while debug was off")
        DiagnosticLog("debug", stream=io.StringIO()).lazy_debug(build)
        self.assertEqual(len(calls), 1)

    def test_unknown_level_is_rejected_with_the_known_set(self) -> None:
        for bogus in ("verbose", "DEBUG", "", None, 2, True):
            with self.assertRaises(ValueError) as caught:
                coerce_level(bogus)
            self.assertIn("known:", str(caught.exception))

    def test_options_validate_rejects_an_unknown_level(self) -> None:
        with self.assertRaises(ValueError):
            SolverOptions(log_level="chatty").validate()

    def test_default_is_off(self) -> None:
        self.assertEqual(SolverOptions().log_level, "off")
        self.assertEqual(SolverOptions().resolved_log_level(), "off")

class TierToRecordingMatrixTests(unittest.TestCase):
    """Exact, pinned table of which preset records which event type."""

    #: preset -> event types the tier ALLOWS. Anything not listed is denied.
    MATRIX: dict[str, set[str]] = {
        "off": set(),
        "summary": set(),
        "trajectory": {
            "evaluation",
            "cache_hit",
            "decision",
            "transition",
            "model_call",
        },
        "debug": {
            "evaluation",
            "cache_hit",
            "decision",
            "transition",
            "model_call",
            "tool_read",
            "session_turn",
            "tool_call",
        },        "develop": {
            "evaluation",
            "cache_hit",
            "decision",
            "transition",
            "model_call",
            "tool_read",
            "session_turn",
            "tool_call",
        },
    }

    EVENT_TYPES = (
        "evaluation",
        "cache_hit",
        "decision",
        "transition",
        "model_call",
        "tool_read",
        "session_turn",
        "tool_call",
    )

    def test_matrix_is_exact(self) -> None:
        for preset in PRESETS:
            config = TraceConfig.from_preset(preset)
            allowed = {e for e in self.EVENT_TYPES if config.allows(e)}
            self.assertEqual(allowed, self.MATRIX[preset], preset)

    def test_every_preset_is_covered_by_the_matrix(self) -> None:
        self.assertEqual(set(self.MATRIX), set(PRESETS))

    def test_unknown_event_types_follow_the_decisions_gate(self) -> None:
        """Documented safe default for future kernel events."""

        self.assertFalse(TraceConfig.from_preset("summary").allows("future_event"))
        self.assertTrue(TraceConfig.from_preset("trajectory").allows("future_event"))

    def test_persist_false_denies_everything(self) -> None:
        config = TraceConfig(
            persist=False, evaluations=True, decisions=True,
            model_calls=True, tool_reads=True,
        )
        for event in self.EVENT_TYPES:
            self.assertFalse(config.allows(event), event)

    def test_summary_tier_persists_without_events(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            run = _run(root, log_level="off", trace="summary")
            self.assertTrue((run / "manifest.json").exists())
            self.assertTrue((run / "summary.json").exists())
            self.assertFalse((run / "events.jsonl").exists())


class SeparationTests(unittest.TestCase):
    def test_diagnostics_module_imports_nothing_from_the_kernel(self) -> None:
        """Structural, not textual: the docstring may name the trace files.

        What must not exist is a code path from diagnostics to the writer.
        """

        import ast

        path = (
            pathlib.Path(__file__).resolve().parents[1]
            / "src" / "nexteval" / "trace" / "diagnostics.py"
        )
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imported: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported += [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.append(node.module)
        self.assertEqual(
            [name for name in imported if name.startswith("nexteval")],
            [],
            f"diagnostics imports kernel modules: {imported}",
        )
        # And no name in the module body refers to a writer object.
        names = {
            node.id for node in ast.walk(tree) if isinstance(node, ast.Name)
        } | {
            node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
        }
        for forbidden in ("TraceWriter", "write_manifest", "event", "finish"):
            self.assertNotIn(forbidden, names, f"diagnostics uses {forbidden!r}")


if __name__ == "__main__":
    unittest.main()
