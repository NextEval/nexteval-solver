"""Observation noise: the trust region detects it and stops shrinking into it.

With ``objective_noise="unknown"`` the evaluation cache is off, so a repeated
point is measured again. The region re-measures its incumbent once it
resolves differences below a percent of the value; a deterministic objective
answers identically and the run continues exactly as a resolution reduction.
A noisy one answers differently, and once the region's values within twice
its resolution span fewer than 300 noise deviations it refines a
least-squares quadratic at that resolution instead of shrinking to ``rhoend``.

Offline and deterministic; no provider, no network.
"""
from __future__ import annotations

import json
import pathlib
import tempfile
import types
import unittest

import numpy as np

from nexteval.engine.methods import _replicate_noise
from tests.reference_controllers import reference_solve


def _campaigns(result) -> list[dict]:
    path = pathlib.Path(result.trace_path) / "events.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [e["payload"] for e in events
            if e.get("type") == "campaign" and e["payload"]["kind"] == "run_trust_region"]


def _bowl(noise: float, seed: int = 0):
    """A three-dimensional bowl with mixed noise ``noise * max(1, |f|)``.
    Returns the objective and the list of its noise-free values."""

    rng = np.random.default_rng(seed)
    shift = np.array([0.3, -0.2, 0.5])
    clean: list[float] = []

    def f(x):
        z = np.asarray(x, dtype=float) - shift
        value = float(z @ z) + 1.0
        clean.append(value)
        return value + noise * max(1.0, abs(value)) * float(rng.standard_normal())

    return f, np.array([1.5, 1.0, -1.0]), clean


def _solve(fun, x0, maxfev: int = 150):
    run_dir = tempfile.mkdtemp(prefix="nexteval-noise-")
    return reference_solve(fun, x0, {"maxfev": maxfev, "seed": 0, "trace": "trajectory",
                                     "run_dir": run_dir})


class ReplicateNoiseUnit(unittest.TestCase):
    def _snapshot(self, records):
        rows = [types.SimpleNamespace(x=np.asarray(x, dtype=float), value=v,
                                      valid=bool(np.isfinite(v))) for x, v in records]
        return types.SimpleNamespace(history=types.SimpleNamespace(records=lambda: tuple(rows)))

    def test_identical_remeasurements_are_deterministic(self):
        snapshot = self._snapshot([([0.0, 0.0], 1.0), ([0.0, 0.0], 1.0), ([1.0, 0.0], 2.0)])
        self.assertEqual(_replicate_noise(snapshot), (1, 0.0))

    def test_pooled_deviation_of_repeated_points(self):
        snapshot = self._snapshot([([0.0, 0.0], 1.0), ([0.0, 0.0], 1.2), ([1.0, 0.0], 2.0),
                                   ([1.0, 0.0], 2.2), ([2.0, 0.0], float("nan"))])
        replicated, sigma = _replicate_noise(snapshot)
        self.assertEqual(replicated, 2)
        self.assertAlmostEqual(sigma, float(np.sqrt(2 * 0.02 / 2)))

    def test_nothing_repeated_is_no_evidence(self):
        snapshot = self._snapshot([([0.0, 0.0], 1.0), ([0.0, 0.0], float("nan"))])
        self.assertEqual(_replicate_noise(snapshot), (0, 0.0))


class NoiseFloorEndToEnd(unittest.TestCase):

    def test_a_deterministic_run_never_reports_the_noise_floor_phase(self):
        fun, x0, _ = _bowl(0.0)
        phases = {c["summary"]["phase"] for c in _campaigns(_solve(fun, x0))}
        self.assertNotIn("noise_floor", phases)

if __name__ == "__main__":
    unittest.main()
