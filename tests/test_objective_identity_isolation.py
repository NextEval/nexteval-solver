"""Nothing about WHICH objective this is may reach the model.

The solver is handed a bare callable. That callable carries a name, a
`__qualname__`, a docstring and a module — any of which would identify a
textbook problem if the solver ever serialized it. This spies on every payload
the solver hands a model, on BOTH runner paths, using an objective whose
name, qualname and docstring are a sentinel.

What is deliberately NOT claimed: `x0`, `f(x0)` and every observed value are
visible to the agent by construction — that is what a derivative-free optimizer
does. An agent may still recognize an objective from its VALUES or geometry.
This module proves the environment does not *hand over* the identity; it cannot
and does not prove anonymity. `perturbed_x0` only reduces recognition of a
canonical START.

Prompt-level anti-guessing instructions are the evaluator's; the system
prompt's own disclaimer ("You never see the objective function, its name,
formula, optimum...") is the interface between the two, and is asserted here so
a rewrite cannot silently drop it.
"""
from __future__ import annotations

import glob
import json
import re
import os
import tempfile
import unittest

import numpy as np

from nexteval import minimize

#: Planted in the objective's name, qualname and docstring.
SENTINEL = "ROSENBROCKBANANAVALLEYZZZ"

#: Identity a benchmark objective would carry. Deliberately excluded:
#: `optimum`, `formula`, `name` and `canonical` -- the system prompt and the
#: task instructions state the agent never sees those, and forbidding the WORDS
#: would forbid saying so. Matched on word boundaries: `sphere` occurs inside
#: `uniform_sphere`, a sampling distribution, which is not an identity leak.
#:
#: `sphere` is excluded entirely, even on a word boundary: the tool prose says
#: "'isotropic' is a plain sphere" about the SHAPE OF A DRAW. In a
#: derivative-free optimizer that word is geometry vocabulary, not a problem
#: name, and a scan that flagged it would be crying wolf on the one surface
#: this test exists to police. The bench suite, where `sphere2` really is a
#: task id, scans for that specific id instead.
IDENTITY_TOKENS = ("rosenbrock", "banana", "beale", "cutest",
                   "s2mpj", "optiprofiler", SENTINEL.lower())


def tagged_objective():
    def f(x):
        x = np.asarray(x, dtype=float)
        return float(100.0 * (x[1] - x[0] ** 2) ** 2 + (1.0 - x[0]) ** 2)

    f.__name__ = SENTINEL
    f.__qualname__ = SENTINEL
    f.__doc__ = f"{SENTINEL}: canonical start [-1.2, 1.0], optimum 0 at (1, 1)"
    return f


class SpyRunner:
    """Task-agent mode: records the task description and every gateway reply."""

    def __init__(self):
        self.payloads: list[str] = []

    def run(self, task, gateway):
        self.payloads.append(json.dumps(task, default=str))
        for _ in range(8):
            result = gateway.call("execute_action", {
                "tool": "poll_set", "parameters": {"basis": "coordinate"}})
            self.payloads.append(json.dumps(result, default=str))
            if isinstance(result, dict) and result.get("terminated"):
                break
        return {"stopped": "done"}

    def transcript(self) -> str:
        return "\n".join(self.payloads)


def _leaks(blob: str) -> list[str]:
    """Word-boundary matching, not substring.

    `sphere` appears inside `uniform_sphere`, a SAMPLING DISTRIBUTION in the
    tool schema, and `_` is a word character -- so `\bsphere\b` does not match
    it while a bare `in` test does. A substring scan reports that as an
    identity leak and would have been wrong.
    """

    lowered = blob.lower()
    return [token for token in IDENTITY_TOKENS
            if re.search(rf"\b{re.escape(token)}\b", lowered)]


class TaskAgentIsolationTests(unittest.TestCase):
    def setUp(self):
        self.runner = SpyRunner()
        with tempfile.TemporaryDirectory() as directory:
            minimize(tagged_objective(), np.array([-1.19, 1.02]),
                     runner=self.runner, toolset="nexteval.toolset/1",
                     options={"maxfev": 8, "seed": 1, "trace": "debug",
                              "run_dir": directory})
            self.artifacts = _read_all(directory)

    def test_the_runner_actually_saw_traffic(self):
        self.assertGreater(len(self.runner.payloads), 1)

    def test_no_identity_token_reaches_the_runner(self):
        self.assertEqual(_leaks(self.runner.transcript()), [])

    def test_the_task_description_carries_no_objective_identity(self):
        description = self.runner.payloads[0]
        self.assertNotIn(SENTINEL.lower(), description.lower())
        self.assertEqual(_leaks(description), [])
        # The task description DOES state the no-identity contract, and must.
        self.assertIn("never see its name, formula, or optimum",
                      description.lower())

    def test_the_objectives_name_never_reaches_the_trace(self):
        self.assertNotIn(SENTINEL.lower(), self.artifacts.lower())


class EvaluatorMetadataBoundaryTests(unittest.TestCase):
    """Evaluator metadata never reaches the runner.

    An evaluator names its run directories after benchmark cells
    (``<kind>-<n>d-i<instance_seed>``) and hands that path to the solver in
    ``options.run_dir``; the solver writes its trace there. A reader of
    the cell directory can then mistake evaluator-owned sidecars
    (spec, manifest) for agent-visible payload. The contract is asserted at
    the actual boundary: the task payload's top-level keys are EXACTLY the
    anonymous whitelist, and the cell-shaped path never appears in anything
    the runner is handed — while ``label``/``kind`` fields inside campaign
    RESULTS remain legal, because there they are method vocabulary (step
    labels, campaign kinds), which must not be
    misread as identity.
    """

    CANARY = "kind-2d-i0001"  # a cell-shaped directory name

    #: Everything the agent may be told about the task, and nothing else.
    #: (The provider-native runner serves the same payload minus the four
    #: structural keys `tools`/`catalog`/`turn_protocol`/`action_surface`,
    #: which it renders as native tool definitions instead.)
    TASK_KEYS = {
        "schema", "contract", "instructions", "instructions_version",
        "dimension", "x0", "f0", "budgets", "action_tools",
        "campaign_tools", "campaign_max_evals", "toolset", "memory_budget",
        "tools", "catalog", "turn_protocol", "action_surface",
        "tool_schema_version", "tool_schema_sha256",
        # The delivered instructions' hash and the user's observation
        # declaration (objective_noise, resolved evaluation cache, statement
        # version): run settings, not cell identity.
        "instructions_sha256", "observation_policy",
        # The resolved run_analysis helpers setting: a run setting.
        "analysis_helpers",
    }

    #: Key names an evaluator's cell record carries and a task payload never
    #: may, at any nesting depth of the payload's own data blocks.
    FORBIDDEN_KEYS = {"kind", "label", "instance_seed", "problem", "case",
                      "family", "benchmark", "suite", "reference_value",
                      "minimizer", "value_offset", "value_scale"}

    def setUp(self):
        self.runner = SpyRunner()
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        run_dir = os.path.join(self.directory.name, "runs", self.CANARY,
                               "fev-100", "seed-0", "agent", "trace")
        minimize(tagged_objective(), np.array([-1.19, 1.02]),
                 runner=self.runner, toolset="nexteval.toolset/1",
                 options={"maxfev": 8, "seed": 1, "trace": "debug",
                          "run_dir": run_dir})

    def test_the_canary_scenario_is_real(self):
        """Non-vacuity: the evaluator path went in and the trace landed there."""

        written = glob.glob(os.path.join(self.directory.name, "runs", self.CANARY,
                                         "**", "manifest.json"), recursive=True)
        self.assertTrue(written)
        self.assertTrue(self.runner.payloads)

    def test_the_task_payload_keys_are_exactly_the_anonymous_whitelist(self):
        task = json.loads(self.runner.payloads[0])
        self.assertEqual(set(task), self.TASK_KEYS)

    def test_no_forbidden_key_at_any_depth_outside_tool_schemas(self):
        # Tool SCHEMAS describe parameters and may legally use generic words
        # in prose; the check walks the payload's data blocks and stops at
        # any `schema` subtree, which is where JSON-Schema vocabulary lives.
        task = json.loads(self.runner.payloads[0])

        def walk(node, path):
            if isinstance(node, dict):
                for key, value in node.items():
                    if key == "schema" and path:
                        continue
                    self.assertNotIn(key, self.FORBIDDEN_KEYS,
                                     f"forbidden key {key!r} at {'/'.join(path)}")
                    walk(value, path + [key])
            elif isinstance(node, list):
                for item in node:
                    walk(item, path)

        walk(task, [])

    def test_no_cell_identity_reaches_the_runner(self):
        transcript = self.runner.transcript()
        self.assertNotIn(self.CANARY, transcript)
        self.assertNotIn("instance_seed", transcript)
        self.assertNotIn("i606", transcript)

    def test_the_budgets_block_is_numbers_not_provenance(self):
        budgets = json.loads(self.runner.payloads[0])["budgets"]
        for key, value in budgets.items():
            self.assertNotIsInstance(value, str,
                                     f"budgets.{key} carries text, not a number")


class DetectorIsNotVacuousTests(unittest.TestCase):
    def test_the_scan_fires_on_a_planted_token(self):
        self.assertIn("rosenbrock", _leaks("a prompt naming Rosenbrock"))

    def test_the_scan_is_quiet_on_clean_text(self):
        self.assertEqual(_leaks("a prompt about a 2-dimensional objective"), [])


def _read_all(directory: str) -> str:
    parts = []
    for path in glob.glob(os.path.join(directory, "**", "*"), recursive=True):
        if os.path.isfile(path):
            try:
                with open(path, encoding="utf-8", errors="ignore") as handle:
                    parts.append(handle.read())
            except OSError:
                pass
    return "".join(parts)


if __name__ == "__main__":
    unittest.main()
