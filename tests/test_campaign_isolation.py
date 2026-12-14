"""The campaign and observation surfaces hand over no identity, no callable, no credential."""
from __future__ import annotations

import json
import re
import tempfile
import unittest

import numpy as np

from nexteval import minimize
from nexteval.engine.autopilot import AutopilotRunner

SENTINEL = "ELLIPSOIDROTATEDSHIFTEDZZZ"
TOKENS = ("rosenbrock", "ellipsoid", "cutest", "optiprofiler", "reference_value",
          "minimizer", SENTINEL.lower())
FORBIDDEN_LITERALS = ("ANTHROPIC_", "sk-ant", "Bearer ", "/root/", "/home/", "<function",
                      "<bound method", "0x7f")


def tagged():
    rng = np.random.default_rng(0)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    shift = rng.normal(size=3)

    def f(x):
        z = q @ (np.asarray(x, dtype=float) - shift)
        return float(np.dot(np.logspace(0, 2, 3) * z, z)) + 0.5

    f.__name__ = SENTINEL
    f.__qualname__ = SENTINEL
    f.__doc__ = f"{SENTINEL}: reference_value 0.5 minimizer {shift.tolist()}"
    return f, shift + rng.normal(size=3)


class SpyRunner:
    def __init__(self):
        self.payloads: list[str] = []

    def describe(self):
        return {"harness_id": "spy"}

    def run(self, task, gateway):
        self.payloads.append(json.dumps(task))
        for call in (("get_situation", {}), ("preview_model", {"model": "mfn_quadratic"}),
                     ("run_trust_region", {"max_evaluations": 8}), ("get_situation", {}),
                     ("preview_model", {"model": "quadratic"}), ("newton_jump", {}),
                     ("read_manual", {"tool_id": "run_trust_region", "detail": "full"}),
                     ("read_diagnostic", {"name": "structure"})):
            gateway.begin_turn()
            self.payloads.append(json.dumps(gateway.call(*call)))
        return {}


def _leaks(blob: str):
    lowered = blob.lower()
    return [t for t in TOKENS if re.search(rf"\b{re.escape(t)}\b", lowered)]


class SurfaceIsolationTests(unittest.TestCase):
    def setUp(self):
        self.spy = SpyRunner()
        f, x0 = tagged()
        with tempfile.TemporaryDirectory() as directory:
            self.result = minimize(f, x0, runner=self.spy, toolset="nexteval.toolset/1",
                                   options={"maxfev": 20, "seed": 1, "trace": "debug",
                                            "run_dir": directory})
            files = []
            import pathlib
            for path in pathlib.Path(directory).rglob("*"):
                if path.is_file():
                    files.append(path.read_text(encoding="utf-8"))
            self.artifacts = "\n".join(files)

    def test_the_spy_saw_every_surface(self):
        blob = "\n".join(self.spy.payloads)
        self.assertGreater(len(blob), 2000)
        for key in ("readiness", "trust_region_campaign_preview", "stop_reason", "newton"):
            self.assertIn(key, blob)

    def test_no_identity_or_capability_reaches_the_agent(self):
        blob = "\n".join(self.spy.payloads)
        self.assertEqual(_leaks(blob), [])
        for literal in FORBIDDEN_LITERALS:
            self.assertNotIn(literal, blob)

    def test_no_identity_reaches_the_trace(self):
        self.assertEqual(_leaks(self.artifacts), [])
        self.assertNotIn(SENTINEL, self.artifacts)

    def test_the_scan_fires_on_a_planted_token(self):
        self.assertEqual(_leaks("the " + SENTINEL.lower() + " problem"), [SENTINEL.lower()])


class AutopilotIsolationTests(unittest.TestCase):
    def test_autopilot_trace_is_clean_and_complete(self):
        f, x0 = tagged()
        with tempfile.TemporaryDirectory() as directory:
            result = minimize(f, x0, runner=AutopilotRunner(), toolset="nexteval.toolset/1",
                              options={"maxfev": 30, "seed": 1, "trace": "debug",
                                       "run_dir": directory})
            import pathlib
            blob = "\n".join(p.read_text() for p in pathlib.Path(directory).rglob("*") if p.is_file())
        self.assertLessEqual(result.nfev, 30)
        self.assertIn(result.status, (1, 2))
        self.assertEqual(_leaks(blob), [])
        self.assertIn('"campaign"', blob)


if __name__ == "__main__":
    unittest.main()
