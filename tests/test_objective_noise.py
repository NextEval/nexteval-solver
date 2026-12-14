"""The three-state objective-noise declaration and its evaluation cache.

``objective_noise`` states what the USER knows about observation noise
("unknown" by default, "none", "present"). It resolves the automatic
evaluation cache (on only for "none"), and the kernel turns it -- once per
run -- into the observation statement every agent receives: the built-in,
Claude and Codex task runners alike. It never adds
evaluations, never changes a recorded value, and discloses nothing about the
objective.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import tempfile
import unittest
import warnings
from typing import ClassVar
from unittest.mock import patch

import numpy as np

from nexteval import (
    ClaudeCodeTaskRunner,
    CodexTaskRunner,
    ModelToolCall,
    ToolCallingTaskRunner,
    minimize,
)
from nexteval.agent.task_runner import build_task_messages
from nexteval.agent.task_tools import (
    OBSERVATION_STATEMENT_VERSION,
    TASK_INSTRUCTIONS,
    observation_information,
    observation_statement,
    task_instructions,
)
from nexteval.models.fake import FakeTextModel, tool_call_reply
from nexteval.options import ObjectiveNoiseWarning, SolverOptions, resolve_evaluation_cache
from tests.test_claude_task_runner import fake_runtime, fake_sdk
from tests.test_codex_task_runner import fake_connection, response

DECLARATIONS = ("unknown", "none", "present")


class OptionResolutionTests(unittest.TestCase):
    """Every construction path resolves the same way; requested stays requested."""

    EXPECTED: ClassVar[dict] = {
        ("unknown", None): (False, "automatic", False),
        ("unknown", False): (False, "explicit", False),
        ("unknown", True): (True, "explicit", True),
        ("none", None): (True, "automatic", False),
        ("none", False): (False, "explicit", False),
        ("none", True): (True, "explicit", False),
        ("present", None): (False, "automatic", False),
        ("present", False): (False, "explicit", False),
    }

    def test_the_default_is_unknown_with_automatic_caching_off(self):
        options = SolverOptions()
        self.assertEqual((options.objective_noise, options.cache_evaluations), ("unknown", None))
        self.assertFalse(options.resolved_evaluation_cache())
        self.assertEqual(options.observation_policy()["cache_source"], "automatic")

    def test_every_declaration_and_cache_setting(self):
        for (noise, cache), (effective, source, override) in self.EXPECTED.items():
            kwargs = {"objective_noise": noise}
            if cache is not None:
                kwargs["cache_evaluations"] = cache
            for label, build in (
                ("constructor", lambda kw=kwargs: SolverOptions(**kw)),
                ("mapping", lambda kw=kwargs: SolverOptions.from_mapping(dict(kw))),
                ("effective", lambda kw=kwargs: SolverOptions(**kw).with_effective(maxfev=7)),
            ):
                with self.subTest(noise=noise, cache=cache, path=label):
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", ObjectiveNoiseWarning)
                        options = build()
                        options.validate()
                    self.assertEqual(options.cache_evaluations, cache, "requested value kept")
                    self.assertEqual(options.resolved_evaluation_cache(), effective)
                    self.assertIs(type(options.resolved_evaluation_cache()), bool)
                    policy = options.observation_policy()
                    self.assertEqual(
                        (policy["cache_evaluations"], policy["cache_source"],
                         policy["expert_cache_override"]),
                        (effective, source, override))
                    self.assertEqual(policy["cache_evaluations_requested"], cache)
                    self.assertEqual("cache_evaluations" in options._explicit_fields,
                                     cache is not None, "a resolved default is not a choice")
                    self.assertEqual(options.to_dict()["cache_evaluations"], cache)
                    manifest = options.manifest_dict()
                    self.assertEqual(manifest["cache_evaluations"], cache)
                    self.assertEqual(manifest["objective_noise"], noise)

    def test_present_with_explicit_caching_is_refused_everywhere(self):
        for build in (
            lambda: SolverOptions.from_mapping({"objective_noise": "present",
                                                "cache_evaluations": True}),
            lambda: SolverOptions(cache_evaluations=True).with_effective(
                objective_noise="present"),
        ):
            with self.subTest(), self.assertRaisesRegex(ValueError, "contradicts"):
                build()

    def test_present_with_caching_fails_before_any_objective_evaluation(self):
        calls = []
        with self.assertRaisesRegex(ValueError, "contradicts"):
            minimize(lambda x: calls.append(1) or float(x @ x), [1.0, 2.0],
                     options={"objective_noise": "present", "cache_evaluations": True})
        self.assertEqual(calls, [])

    def test_the_unknown_override_warns_and_is_recorded(self):
        with self.assertWarnsRegex(ObjectiveNoiseWarning, "expert override"):
            options = SolverOptions.from_mapping({"cache_evaluations": True})
        self.assertTrue(options.observation_policy()["expert_cache_override"])

    def test_invalid_values_are_refused(self):
        for kwargs in ({"objective_noise": "yes"}, {"objective_noise": None},
                       {"objective_noise": "NONE"}, {"cache_evaluations": 1},
                       {"cache_evaluations": "true"}, {"cache_invalid_evaluations": "no"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SolverOptions.from_mapping(kwargs)
        with self.assertRaises(ValueError):
            resolve_evaluation_cache("maybe", None)

    def test_failure_caching_never_acts_without_the_evaluation_cache(self):
        options = SolverOptions(cache_invalid_evaluations=True)
        self.assertFalse(options.observation_policy()["cache_invalid_evaluations"])
        options = SolverOptions(cache_invalid_evaluations=True, objective_noise="none")
        self.assertTrue(options.observation_policy()["cache_invalid_evaluations"])


class Repeater:
    """A task runner that submits one fixed point at every turn."""

    def __init__(self, point, turns=12):
        self.point = list(point)
        self.turns = turns

    def describe(self):
        return {"harness_id": "repeater", "harness_version": "1"}

    def run(self, task, gateway):
        for _ in range(self.turns):
            if gateway.done:
                break
            gateway.begin_turn()
            gateway.call("execute_action", {"tool": "explicit_points",
                                            "parameters": {"point": self.point}})
        return {}


class Oracle:
    """A counting objective, noisy or deterministic, optionally failing at one point."""

    def __init__(self, noise=0.0, nan_at=None, seed=0):
        self.noise = noise
        self.nan_at = None if nan_at is None else np.asarray(nan_at, dtype=float)
        self.rng = np.random.default_rng(seed)
        self.points = []

    def __call__(self, x):
        x = np.asarray(x, dtype=float)
        self.points.append(x.copy())
        if self.nan_at is not None and np.array_equal(x, self.nan_at):
            return float("nan")
        return float(x @ x) + self.noise * float(self.rng.standard_normal())


def _repeat(oracle, *, maxfev=5, point=(0.5, -0.5), **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ObjectiveNoiseWarning)
        return minimize(oracle, np.array([1.0, -1.0]), runner=Repeater(point),
                        toolset="nexteval.toolset/1",
                        options={"maxfev": maxfev, "seed": 0, "trace": "off",
                                 "return_evaluation_history": True, **options})


class EvaluationCacheTests(unittest.TestCase):
    def test_a_repeated_point_is_a_new_paid_observation_unless_declared_deterministic(self):
        for noise, cache, fresh in (("unknown", None, True), ("present", None, True),
                                    ("unknown", False, True), ("none", None, False),
                                    ("unknown", True, False)):
            with self.subTest(noise=noise, cache=cache):
                oracle = Oracle(noise=1e-3)
                options = {"objective_noise": noise}
                if cache is not None:
                    options["cache_evaluations"] = cache
                result = _repeat(oracle, **options)
                self.assertEqual(result.nfev, len(oracle.points), "every call is paid")
                self.assertEqual(result.nfev, result.ledger_length)
                repeats = [e["value"] for e in result.history if e["x"] == [0.5, -0.5]]
                if fresh:
                    self.assertEqual(result.nfev, 5)
                    self.assertEqual(result.cache_hits, 0)
                    self.assertEqual(len(repeats), 4)
                    self.assertEqual(len(set(repeats)), 4, "distinct noisy observations")
                else:
                    self.assertEqual(result.nfev, 2)
                    self.assertGreater(result.cache_hits, 0)
                    self.assertEqual(len(repeats), 1, "cache hits append nothing")

    def test_invalid_values_stay_raw_and_failure_caching_needs_the_cache(self):
        point = (0.5, -0.5)
        for noise, calls_at_point in (("unknown", 4), ("present", 4), ("none", 1)):
            with self.subTest(noise=noise):
                oracle = Oracle(nan_at=point)
                result = _repeat(oracle, point=point, objective_noise=noise,
                                 cache_invalid_evaluations=True)
                at_point = [p for p in oracle.points if np.array_equal(p, point)]
                self.assertEqual(len(at_point), calls_at_point)
                self.assertEqual(result.nfev, len(oracle.points))
                self.assertEqual(result.nfev, result.ledger_length)
                records = [e for e in result.history if e["x"] == list(point)]
                self.assertEqual(len(records), calls_at_point)
                self.assertTrue(all(e["status"] == "invalid" and e["value"] is None
                                    for e in records), "raw invalid records")


class Script:
    def __init__(self, calls):
        self.calls = list(calls)
        self.results = []

    def bind_model(self, model):
        pass

    def describe(self):
        return {"class": "Script", "harness_id": "test", "contract": "test/1"}

    def run(self, task, gateway):
        self.task = task
        for name, arguments in self.calls:
            self.results.append(gateway.call(name, arguments))
            if gateway.done:
                break
        return {"scripted": True}


class DeliveredStatementTests(unittest.TestCase):
    def test_the_statement_claims_nothing_the_user_did_not_declare(self):
        unknown = observation_statement("unknown", False)
        self.assertNotIn("declared the objective deterministic", unknown)
        self.assertNotIn("declared the observations noisy", unknown)
        self.assertIn("has not been specified", unknown)
        self.assertIn("Evaluation caching is off", unknown)
        self.assertIn("deterministic", observation_statement("none", True))
        self.assertIn("noisy", observation_statement("present", False))
        self.assertIn("proof of convergence", observation_statement("present", False))
        self.assertIn("Evaluation caching is on", observation_statement("unknown", True))
        for noise in DECLARATIONS:
            self.assertNotIn("deterministic scalar objective", task_instructions(noise, False))
        self.assertEqual(TASK_INSTRUCTIONS, task_instructions("unknown", False))

    def test_the_task_manifest_and_summary_record_what_was_delivered(self):
        for noise in DECLARATIONS:
            with self.subTest(noise=noise), tempfile.TemporaryDirectory() as run_dir:
                runner = Script([("finalize", {})])
                result = minimize(lambda x: float(x @ x), [1.0, 2.0], runner=runner,
                                  toolset="nexteval.toolset/1",
                                  options={"objective_noise": noise, "trace": "summary",
                                           "run_dir": run_dir, "maxfev": 5})
                cache = noise == "none"
                instructions = task_instructions(noise, cache)
                digest = hashlib.sha256(instructions.encode()).hexdigest()
                task = runner.task
                self.assertEqual(task["instructions"], instructions)
                self.assertEqual(task["instructions_sha256"], digest)
                self.assertEqual(task["observation_policy"], {
                    "objective_noise": noise, "evaluation_cache": cache,
                    "statement_version": OBSERVATION_STATEMENT_VERSION})
                manifest = json.loads(
                    (pathlib.Path(result.trace_path) / "manifest.json").read_text())
                self.assertEqual(manifest["task_instructions_sha256"], digest)
                recorded = manifest["observation_policy"]
                self.assertEqual((recorded["objective_noise"], recorded["cache_evaluations"],
                                  recorded["cache_evaluations_requested"]), (noise, cache, None))
                self.assertEqual(recorded["statement_sha256"],
                                 observation_information(noise, cache)["statement_sha256"])
                self.assertEqual(result.observation_policy, recorded)
                user = build_task_messages(task)[1]["content"]
                self.assertIn(observation_statement(noise, cache), user)
                self.assertIn('"observation_policy"', user)

    def test_all_three_runners_receive_identical_declarations(self):
        action = ("run_line_search", {"direction": "coordinate", "max_evaluations": 2})
        finish = ("finalize", {"reason": "done"})
        for noise in DECLARATIONS:
            with self.subTest(noise=noise):
                options = {"maxfev": 10, "seed": 17, "objective_noise": noise}
                model = FakeTextModel([
                    tool_call_reply(ModelToolCall(id=str(i), name=name, arguments=args))
                    for i, (name, args) in enumerate((action, finish))])
                minimize(lambda x: float(x @ x), [1., 2.], runner=ToolCallingTaskRunner(),
                         model=model, options=options)
                sdk, claude_state = fake_sdk(script=[[[action], [finish]]])
                with patch.dict("sys.modules", {"claude_agent_sdk": sdk}), fake_runtime():
                    minimize(lambda x: float(x @ x), [1., 2.], runner=ClaudeCodeTaskRunner(),
                             options=options)
                connection, codex_state = fake_connection([
                    response("r1", [action]) + response("r2", [finish])])
                runner = CodexTaskRunner(model="test-model", effort="medium")
                with patch("nexteval.interop.codex_task._Connection", connection), \
                        patch.object(runner, "preflight"), \
                        patch.object(runner, "_binary", return_value="codex"), \
                        patch.object(runner, "_configuration", return_value={}):
                    minimize(lambda x: float(x @ x), [1., 2.], runner=runner, options=options)
                turn = next(p for m, p in codex_state.requests if m == "turn/start")
                builtin_task = model.requests[0].messages[1]["content"]
                self.assertEqual(builtin_task, claude_state.prompts[0])
                self.assertEqual(builtin_task, turn["input"][0]["text"])
                self.assertIn(observation_statement(noise, noise == "none"), builtin_task)


class DiagnosticWordingTests(unittest.TestCase):
    def test_noise_evidence_reports_the_actual_cache_setting(self):
        for noise, cache in (("unknown", False), ("none", True)):
            with self.subTest(noise=noise):
                runner = Script([("read_diagnostic", {"name": "noise_evidence"}),
                                 ("finalize", {})])
                minimize(lambda x: float(x @ x), [1.0, 2.0], runner=runner, toolset="nexteval.toolset/1",
                         options={"objective_noise": noise, "maxfev": 5, "trace": "off"})
                data = runner.results[0]
                self.assertTrue(data["ok"], data)
                text = json.dumps(data)
                self.assertNotIn("Deterministic scope", text)
                self.assertIn("caching is on" if cache else "caching is off", text)


if __name__ == "__main__":
    unittest.main()
