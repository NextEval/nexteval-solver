"""Batch protocol: budget accounting, truncation, rejection, and the ratio test."""
import tempfile
import unittest

import numpy as np

from nexteval import minimize
from nexteval.engine.radius import TrustRegionRadiusPolicy
from nexteval.tools import resolve_toolset


def sphere(x):
    return float(np.asarray(x) @ np.asarray(x))


def run(policy, *, maxfev=20, toolset="nexteval.toolset/1", trace=False, **options):
    calls = []

    def counted(x):
        calls.append(np.array(x, dtype=float))
        return sphere(x)

    directory = tempfile.mkdtemp() if trace else "runs"
    result = minimize(
        counted,
        np.array([1.0, -1.0]),
        agent=policy,
        toolset=toolset,
        options={
            "maxfev": maxfev,
            "seed": 0,
            # The accounting fixtures were laid out at this scale.
            "rhobeg": 0.1,
            "trace": ("trajectory" if trace else "off"),
            "run_dir": directory,
            "return_evaluation_history": True,
            **options,
        },
    )
    return result, calls


class RatioTestTests(unittest.TestCase):

    def test_uncertified_model_holds_the_radius_instead_of_shrinking(self) -> None:
        policy = TrustRegionRadiusPolicy()
        shrunk = policy.update(
            radius=1.0,
            initial_radius=1.0,
            rhoend=1e-9,
            improved=False,
            evaluation_valid=True,
            source_tool="model_step",
            cache_hit=False,
            ratio=-5.0,
            model_certified=True,
        )
        held = policy.update(
            radius=1.0,
            initial_radius=1.0,
            rhoend=1e-9,
            improved=False,
            evaluation_valid=True,
            source_tool="model_step",
            cache_hit=False,
            ratio=-5.0,
            model_certified=False,
        )
        self.assertEqual(shrunk.new, 0.5)
        self.assertEqual(held.new, 1.0)
        self.assertEqual(held.reason, "ratio_low_uncertified_hold")

    def test_expansion_requires_reaching_the_boundary(self) -> None:
        policy = TrustRegionRadiusPolicy()
        interior = policy.update(
            radius=1.0, initial_radius=1.0, rhoend=1e-9, improved=True,
            evaluation_valid=True, source_tool="model_step", cache_hit=False,
            ratio=0.95, hit_boundary=False,
        )
        boundary = policy.update(
            radius=1.0, initial_radius=1.0, rhoend=1e-9, improved=True,
            evaluation_valid=True, source_tool="model_step", cache_hit=False,
            ratio=0.95, hit_boundary=True,
        )
        self.assertEqual(interior.new, 1.0)
        self.assertEqual(boundary.new, 2.0)

class EveryToolEndToEndTests(unittest.TestCase):
    """Drive each tool through the real kernel loop, not just in isolation.

    The live gate run exercised three of the eight tools. Unit tests cover the
    rest in isolation, but "produces a valid candidate" and "survives a whole
    solve with the ledger invariant intact" are different claims.
    """

    TOOL_PARAMETERS = {
        "model_step": {"model": "auto", "step": "trust_region"},
        "geometry_repair": {"strategy": "lagrange", "count": 2},
        "direction_step": {"reference": "model_descent", "length": 1.0},
        "scale_restart": {"reference": "initial_radius", "factor": 1.0},
        "poll_set": {"basis": "maximal_positive", "count": 3},
        "stochastic_probe": {"distribution": "gaussian", "count": 2},
        "es_sample": {"count": 2, "covariance": "diagonal"},
        "directional_probe": {"stencil": "central", "reference": "coordinate"},
        "design_batch": {"design": "maximin_lhs", "count": 3},
        "explicit_points": {"point": [0.5, -0.5, 0.25]},
    }

    def _drive(self, tool: str, parameters: dict, *, dimension: int = 3, maxfev: int = 24):
        calls = []

        def counted(x):
            calls.append(np.array(x, dtype=float))
            return sphere(x)

        class Alternating:
            """Seeds the sample with polls, then uses the tool under test."""

            def describe(self):
                return {"harness_id": "alternating", "harness_version": "1"}

            def run(self, task, gateway):
                n = 0
                while not gateway.done and n < 4 * maxfev:
                    n += 1
                    if n <= 3:
                        action = {"tool": "poll_set",
                                  "parameters": {"basis": "maximal_positive", "count": 3}}
                    else:
                        action = {"tool": tool, "parameters": dict(parameters)}
                    gateway.begin_turn()
                    gateway.call("execute_action", action)
                return {}

        result = minimize(
            counted,
            np.full(dimension, 1.0),
            runner=Alternating(),
            toolset="nexteval.toolset/1",
            options={
                "maxfev": maxfev,
                "seed": 0,
                "trace": "off",
                "return_evaluation_history": True,
                },
        )
        return result, calls

    def test_every_default_tool_survives_a_solve(self) -> None:
        registry = resolve_toolset("nexteval.toolset/1")
        self.assertEqual(set(registry.proposal_names), set(self.TOOL_PARAMETERS))
        for tool, parameters in sorted(self.TOOL_PARAMETERS.items()):
            with self.subTest(tool=tool):
                result, calls = self._drive(tool, parameters)
                self.assertEqual(len(calls), result.nfev, tool)
                self.assertEqual(result.nfev, result.ledger_length, tool)
                self.assertLessEqual(result.nfev, 24, tool)
                ids = [record["eval_id"] for record in result.history]
                self.assertEqual(ids, list(range(1, len(ids) + 1)), tool)
                for record in result.history:
                    self.assertTrue(
                        all(np.isfinite(v) for v in record["x"]),
                        f"{tool} produced a non-finite point",
                    )

if __name__ == "__main__":
    unittest.main()
