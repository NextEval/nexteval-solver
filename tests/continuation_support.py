"""Shared fixtures for the trust-region continuation tests. Offline."""
from __future__ import annotations

import json
import pathlib

import numpy as np

from nexteval import minimize

OBJECTIVES = {
    "curved_valley": (lambda x: 100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2, [-1.13, 0.94]),
    "rotated_quadratic": (
        lambda x: (x[0] + 2 * x[1] - 0.7) ** 2 + 100 * (2 * x[0] - x[1] + 0.3) ** 2, [0.4, -0.8]),
    "quartic": (lambda x: float(np.sum((x - np.array([0.15, -0.35, 0.8])) ** 4)), [1.2, -1.3, 0.2]),
}


def trust(cap, continuation="auto", **parameters):
    return ("run_trust_region", {"max_evaluations": cap, "continuation": continuation,
                                 **parameters})


class Script:
    """Scripted strategist over the gateway. It reads nothing unless told to."""

    def __init__(self, calls, *, stop_on_method_stop=True):
        self.calls = list(calls)
        self.stop_on_method_stop = stop_on_method_stop
        self.results: list[dict] = []

    def describe(self):
        return {"harness_id": "continuation-script", "harness_version": "1"}

    def run(self, task, gateway):
        for name, arguments in self.calls:
            gateway.begin_turn()
            result = gateway.call(name, arguments)
            self.results.append(result)
            if gateway.done:
                break
            if (self.stop_on_method_stop and name == "run_trust_region"
                    and result.get("ok") and result.get("stop_reason") != "evaluation_cap"):
                break
        return {"calls": len(self.results)}


def solve(calls, name, run_dir, *, noisy=False, seed=0, stop_on_method_stop=True,
          outlier_at=None, **options):
    fn, x0 = OBJECTIVES[name]
    noise = np.random.default_rng(112 + seed)
    observations: list[tuple] = []

    def objective(x):
        clean = float(fn(np.asarray(x, dtype=float)))
        value = clean + (1e-3 * max(1.0, abs(clean)) * float(noise.normal()) if noisy else 0.0)
        if len(observations) + 1 == outlier_at:
            value = 1e13
        observations.append((tuple(float(v) for v in x), value))
        return value

    runner = Script(calls, stop_on_method_stop=stop_on_method_stop)
    settings = {"maxfev": 41, "seed": 4 + seed, "rhobeg": 0.3, "rhoend": 1e-10,
                "trace": "debug", "run_dir": str(run_dir), "cache_evaluations": False,
                "objective_noise": "unknown", "max_evals_per_method_call": None}
    settings.update(options)
    result = minimize(objective, np.asarray(x0, dtype=float), runner=runner,
                      toolset="nexteval.toolset/1", options=settings)
    return Run(result, runner.results, observations)


class Run:
    def __init__(self, result, reports, observations):
        self.result, self.reports, self.observations = result, reports, observations
        trace = pathlib.Path(result.trace_path)
        self.events = [json.loads(line) for line in
                       (trace / "events.jsonl").read_text().splitlines() if line.strip()]
        self.summary = json.loads((trace / "summary.json").read_text())

    @property
    def campaigns(self):
        return [e["payload"] for e in self.events if e["type"] == "campaign"]

    @property
    def modes(self):
        return [(c.get("continuation_receipt") or {}).get("mode") for c in self.campaigns]

    def public_state(self):
        """What a later campaign or reader can see of the final numerical state."""

        entry = dict((self.summary.get("method_book") or {}).get("trust_region") or {})
        for local in ("campaign_evaluations", "rho_reductions", "last_phase"):
            entry.pop(local, None)
        return {"book": entry, "final_radius": self.summary.get("final_radius"),
                "nfev": self.result.nfev, "fun": float(self.result.fun),
                "x": [float(v) for v in self.result.x]}
