"""The agent's own analysis code (`run_analysis`), its restricted
process, and the campaign that evaluates the candidates it returns.
Offline and deterministic."""
from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import tempfile
import unittest

import numpy as np

from nexteval import minimize
from nexteval.agent.task_tools import (
    campaign_tool_specs,
    task_instructions_version,
)
from nexteval.engine.analysis_helpers import bind
from nexteval.engine.analysis_sandbox import HELPERS_SOURCE, MAX_CODE_CHARS, run_analysis_code
from nexteval.engine.episode import DFOTaskEnvironment
from nexteval.engine.radius import resolve_radius_policy
from nexteval.options import SolverOptions
from nexteval.tools.registry import resolve_toolset
from nexteval.catalog import toolset_catalog

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = {"n": 2, "X": [0.0, 0.0, 1.0, 0.5, 0.2, 0.9], "F": [1.0, 0.3, None],
        "valid": [True, True, False], "tools": ["initial_point", "run_trust_region", "run_trust_region"],
        "x0": [0.0, 0.0], "x_best": [1.0, 0.5], "f_best": 0.3, "budget_total": 100,
        "budget_used": 3, "budget_remaining": 97, "search_scale": 0.1, "max_step": 2.0}


def _bowl(x):
    x = np.asarray(x, dtype=float)
    return float((x[0] - 1.0) ** 2 + 3.0 * (x[1] + 0.5) ** 2 + (x[2] - 2.0) ** 2)


def _environment(fun, x0, *, toolset="nexteval.toolset/1", maxfev=120, analysis_helpers=None):
    options = {"maxfev": maxfev, "seed": 3, "trace": "off", "objective_noise": "unknown"}
    if analysis_helpers is not None:
        options["analysis_helpers"] = analysis_helpers
    env = DFOTaskEnvironment(fun, np.asarray(x0, dtype=float),
                             options=SolverOptions.from_mapping(options),
                             registry=resolve_toolset(toolset), toolset_source=toolset)
    env.initialize()
    return env


def _run(code, **kwargs):
    return run_analysis_code(code, DATA, seed=1, **kwargs)


class AnalysisSandbox(unittest.TestCase):
    def test_output_and_candidates_come_back(self):
        out = _run("print(X.shape, int(valid.sum()), np.isnan(F[2]), tools[1])\n"
                   "candidates = [x_best + 0.1, [0.0, 1.0]]")
        self.assertIsNone(out.error)
        self.assertEqual(out.output, "(3, 2) 2 True run_trust_region\n")
        np.testing.assert_allclose(np.array(out.candidates), [[1.1, 0.6], [0.0, 1.0]])

    def test_a_single_point_is_one_candidate_and_none_is_no_candidate(self):
        self.assertEqual(len(_run("candidates = x0").candidates), 1)
        self.assertEqual(_run("print('only analysis')").candidates, ())

    def test_the_ledger_copy_is_read_only(self):
        out = _run("X[0, 0] = 5.0")
        self.assertIn("read-only", out.error)

    def test_files_network_processes_threads_and_ctypes_are_refused(self):
        for code in ("open('note.txt', 'w').write('x')",
                     "open('/etc/hosts').read()",
                     "import os\nos.listdir('/')",
                     "import socket",
                     "import _socket\n_socket.socket()",
                     "import os\nos.system('true')",
                     "import _posixsubprocess",
                     "import _thread",
                     "import ctypes"):
            with self.subTest(code=code):
                out = _run(code)
                self.assertIsNotNone(out.error)
                self.assertIn("analysis sandbox", out.error)

    def test_the_environment_is_cleared(self):
        os.environ["NEXTEVAL_TEST_API_KEY"] = "do-not-forward-0123456789"
        try:
            out = _run("import os\nprint(sorted(os.environ))")
        finally:
            del os.environ["NEXTEVAL_TEST_API_KEY"]
        self.assertIsNone(out.error)
        self.assertNotIn("NEXTEVAL_TEST_API_KEY", out.output)
        self.assertNotIn("PYTHONPATH", out.output)

    def test_a_runaway_loop_is_stopped(self):
        out = _run("while True:\n    pass", timeout_s=1)
        self.assertIsNotNone(out.error)
        self.assertEqual(out.candidates, ())

    def test_malformed_candidates_are_an_error(self):
        self.assertIn("length 2", _run("candidates = [[1.0, 2.0, 3.0]]").error)
        self.assertIn("finite", _run("candidates = [[float('nan'), 1.0]]").error)
        self.assertIsNotNone(_run("candidates = 'origin'").error)

    def test_more_than_twenty_candidates_are_cut(self):
        out = _run("candidates = [[float(i), 0.0] for i in range(25)]")
        self.assertEqual(len(out.candidates), 20)
        self.assertEqual(out.dropped_candidates, 5)

    def test_empty_and_oversized_code_is_refused_without_a_process(self):
        self.assertEqual(_run("   ").error, "code is empty")
        self.assertIn(str(MAX_CODE_CHARS), _run("#" * (MAX_CODE_CHARS + 1)).error)

    def test_long_output_is_cut_in_the_middle(self):
        out = _run("print('a' * 20000)")
        self.assertTrue(out.truncated)
        self.assertIn("[output truncated]", out.output)

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "scipy is not installed")
    def test_scipy_is_available_when_installed(self):
        out = _run("from scipy.optimize import minimize\n"
                   "r = minimize(lambda z: float(((z - 1.0) ** 2).sum()), x0)\n"
                   "candidates = [r.x]")
        self.assertIsNone(out.error)
        self.assertTrue(out.scipy)
        np.testing.assert_allclose(out.candidates[0], [1.0, 1.0], atol=1e-5)


def _quadratic_sample(count=40, seed=0):
    rng = np.random.default_rng(seed)
    hessian = np.array([[3.0, 0.5, 0.0], [0.5, 1.0, 0.2], [0.0, 0.2, 2.0]])
    center = np.array([0.4, -0.3, 0.8])
    points = rng.normal(size=(count, 3))
    values = np.array([float((x - center) @ hessian @ (x - center)) + 1.5 for x in points])
    return points, values, center


def _helpers(points, values, max_step=10.0):
    best = int(np.argmin(values))
    return bind(points, values, np.ones(len(values), dtype=bool), points[best], values[best], max_step)


class AnalysisHelpers(unittest.TestCase):
    def test_a_quadratic_is_recovered_with_its_minimiser(self):
        points, values, center = _quadratic_sample()
        fit = _helpers(points, values)["fit_poly"](2)
        self.assertLess(fit.relative_error, 1e-9)
        self.assertTrue(fit.exact)
        np.testing.assert_allclose(fit.minimiser, center, atol=1e-6)
        self.assertAlmostEqual(fit.predict(center), 1.5, places=8)
        np.testing.assert_allclose(fit.gradient(center), 0.0, atol=1e-7)
        self.assertIn("degree-2 fit on all 40 distinct valid points", repr(fit))

    def test_a_quartic_fit_finds_the_minimum_of_a_quartic_valley(self):
        rng = np.random.default_rng(1)

        def valley(x):
            return float(1e-5 * np.sum((x - 1.0) ** 2) + (np.sum(x ** 2) - 0.25) ** 2)

        points = 0.5 * rng.normal(size=(150, 4))
        values = np.array([valley(x) for x in points])
        chosen = _helpers(points, values, max_step=2.0)["suggest"](3, verbose=False)
        self.assertTrue(chosen)
        self.assertLess(valley(chosen[0]), 2.25e-5 * (1 + 1e-6))
        self.assertLess(valley(chosen[0]), float(values.min()))

    def test_too_few_points_and_bad_degrees_are_explained(self):
        points, values, _ = _quadratic_sample(count=8)
        fit_poly = _helpers(points, values)["fit_poly"]
        with self.assertRaisesRegex(ValueError, "10 coefficients"):
            fit_poly(2)
        for degree in (0, 5, 2.5, True):
            with self.subTest(degree=degree), self.assertRaisesRegex(ValueError, "degree must be"):
                fit_poly(degree)
        self.assertEqual(fit_poly(1).degree, 1)

    def test_no_minimiser_is_offered_where_the_incumbent_is_the_fit_minimum(self):
        points, values, center = _quadratic_sample()
        helpers = _helpers(np.vstack([points, center]), np.append(values, 1.5))
        self.assertEqual(helpers["fit_poly"](2).minimisers(3), [])

    def test_minimisers_stay_inside_the_step_guard(self):
        points, values, _ = _quadratic_sample()
        best = points[int(np.argmin(values))]
        found = _helpers(points, values, max_step=0.05)["fit_poly"](2).minimisers(3)
        self.assertTrue(found)
        for x in found:
            self.assertLessEqual(float(np.linalg.norm(x - best)), 0.05 * (1 + 1e-9))

    def test_repeated_points_are_averaged_and_invalid_ones_ignored(self):
        points, values, _ = _quadratic_sample()
        doubled = np.vstack([points, points, [[9.0, 9.0, 9.0]]])
        noisy = np.concatenate([values + 0.01, values - 0.01, [np.nan]])
        valid = np.concatenate([np.ones(80, dtype=bool), [False]])
        fit = bind(doubled, noisy, valid, points[0], float(values[0]), 10.0)["fit_poly"](2)
        self.assertEqual(fit.points_used, 40)
        self.assertLess(fit.relative_error, 1e-9)

    def test_suggest_returns_nothing_when_no_fit_predicts(self):
        rng = np.random.default_rng(2)
        points = rng.normal(size=(60, 3))
        values = rng.normal(size=60)
        self.assertEqual(_helpers(points, values)["suggest"](3, verbose=False), [])

    def test_the_helper_source_imports_only_numpy_and_the_standard_library(self):
        import ast

        imported = set()
        for node in ast.walk(ast.parse(HELPERS_SOURCE)):
            if isinstance(node, ast.Import):
                imported |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                imported.add(str(node.module).split(".")[0])
        self.assertEqual(imported, {"itertools", "math", "numpy"})

    def test_the_helpers_run_in_the_analysis_process(self):
        points, values, center = _quadratic_sample()
        best = int(np.argmin(values))
        data = {"n": 3, "X": points.ravel().tolist(), "F": values.tolist(), "valid": [True] * 40,
                "tools": ["run_trust_region"] * 40, "x0": points[0].tolist(),
                "x_best": points[best].tolist(), "f_best": float(values[best]), "budget_total": 150,
                "budget_used": 40, "budget_remaining": 110, "search_scale": 0.5, "max_step": 10.0}
        out = run_analysis_code("candidates = suggest(3)", data, seed=1)
        self.assertIsNone(out.error)
        self.assertIn("suggest returns", out.output)
        np.testing.assert_allclose(out.candidates[0], center, atol=1e-6)

    def test_without_helpers_neither_name_exists_in_the_analysis_process(self):
        for name in ("suggest", "fit_poly", "bind", "PolyFit", "helper_space"):
            with self.subTest(name=name):
                out = _run(f"print({name})", helpers=False)
                self.assertIn("NameError", out.error)
        out = _run("print(sorted(k for k in globals() if not k.startswith('__')))", helpers=False)
        self.assertIsNone(out.error)
        self.assertNotIn("suggest", out.output)
        self.assertNotIn("fit_poly", out.output)
        self.assertIsNone(_run("print(callable(suggest), callable(fit_poly))").error)


class ToolsetShape(unittest.TestCase):

    def test_auto_radius_policy_holds_hypothesis_points(self):
        self.assertEqual(resolve_radius_policy("auto", "nexteval.toolset/1").name, "trust-region-hypothesis-hold")

    def test_the_model_sees_run_analysis_with_a_bounded_code_parameter(self):
        specs = {spec.name: spec for spec in campaign_tool_specs(resolve_toolset("nexteval.toolset/1"))}
        schema = specs["run_analysis"].input_schema
        self.assertEqual(schema["required"], ["code"])
        self.assertEqual(schema["properties"]["code"], {
            "type": "string", "maxLength": MAX_CODE_CHARS,
            "description": schema["properties"]["code"]["description"]})

    def test_the_registry_carries_the_run_analysis_manual_for_the_setting(self):
        toolset = resolve_toolset("nexteval.toolset/1")
        self.assertIs(toolset.with_analysis_helpers(True), toolset)
        off = toolset.with_analysis_helpers(False)
        self.assertEqual(off.catalog().fingerprint(), toolset_catalog(False).fingerprint())
        self.assertEqual(off.with_analysis_helpers(True).catalog().fingerprint(),
                         toolset.catalog().fingerprint())
        self.assertEqual(off.campaign_names, toolset.campaign_names)
        self.assertEqual(off.proposal_names, toolset.proposal_names)
        self.assertEqual(off.observer_names, toolset.observer_names)

    def test_only_the_manual_with_helpers_names_them(self):
        def text(registry):
            spec = {s.name: s for s in campaign_tool_specs(registry)}["run_analysis"]
            manual = registry.campaign_manuals()["run_analysis"]
            return spec.description + json.dumps(spec.input_schema) + manual.render("full")

        toolset = resolve_toolset("nexteval.toolset/1")
        for name in ("suggest", "fit_poly"):
            self.assertIn(name, text(toolset))
            self.assertNotIn(name, text(toolset.with_analysis_helpers(False)))


class AnalysisCampaign(unittest.TestCase):
    def test_analysis_only_spends_nothing_and_keeps_the_scale(self):
        env = _environment(_bowl, np.zeros(3))
        env.call_tool("run_trust_region", {"max_evaluations": 10})
        env._state.radius = float(env._options.rhoend)
        before = env._state.budget.nfev
        out = env.call_tool("run_analysis", {
            "code": "print(X.shape == (budget_used, n), round(float(np.nanmin(F)), 12) == round(f_best, 12))",
            "max_evaluations": 0})
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["summary"]["output"], "True True\n")
        self.assertEqual(out["evaluations"], 0)
        self.assertEqual(env._state.budget.nfev, before)
        self.assertEqual(env._state.radius, float(env._options.rhoend))
        self.assertNotIn("scale_reference_escaped", out)

    def test_candidates_are_evaluated_in_order_and_the_radius_is_held(self):
        env = _environment(_bowl, np.zeros(3))
        env.call_tool("run_trust_region", {"max_evaluations": 10})
        radius = env._state.radius
        out = env.call_tool("run_analysis", {
            "code": "candidates = [[0.5, 0.0, 1.0], [1.0, -0.5, 2.0]]\nprint('two')",
            "purpose": "explore", "rationale": "test"})
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["evaluations"], 2)
        self.assertEqual(out["f_best_after"], 0.0)
        self.assertEqual(env._state.radius, radius)
        self.assertTrue(all(step["radius_reason"] == "method_hold" for step in out["steps"]))
        summary = out["summary"]
        self.assertEqual([c["candidate_rank"] for c in summary["candidates"]], [1, 2])
        self.assertEqual(summary["output"], "two\n")
        self.assertEqual(summary["tested"], 2)
        self.assertIn("analysis", env._book.view())
        records = env._current_snapshot().history.records()
        self.assertEqual([view.source_tool for view in records[-2:]], ["run_analysis", "run_analysis"])

    def test_max_evaluations_caps_the_queue(self):
        env = _environment(_bowl, np.zeros(3))
        out = env.call_tool("run_analysis", {
            "code": "candidates = [[0.1 * i, 0.0, 0.0] for i in range(1, 6)]", "max_evaluations": 2})
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["evaluations"], 2)

    def test_evaluated_and_distant_candidates_are_skipped(self):
        env = _environment(_bowl, np.zeros(3))
        out = env.call_tool("run_analysis", {
            "code": "candidates = [x0, [1e6, 0.0, 0.0], [0.2, 0.0, 0.0]]"})
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["evaluations"], 1)
        reasons = sorted(item["reason"] for item in out["summary"]["skipped_candidates"])
        self.assertEqual(reasons, ["already evaluated", "beyond the step guard"])

    def test_a_failing_code_is_a_precondition_error_at_no_cost(self):
        env = _environment(_bowl, np.zeros(3))
        before = env._state.budget.nfev
        out = env.call_tool("run_analysis", {"code": "print('partial')\n1 / 0"})
        self.assertFalse(out["ok"])
        self.assertEqual(out["rejection_category"], "precondition")
        self.assertIn("ZeroDivisionError", out["error"])
        self.assertIn("partial", out["error"])
        self.assertEqual(env._state.budget.nfev, before)

    def test_wrong_length_candidates_refuse_the_call_at_no_cost(self):
        env = _environment(_bowl, np.zeros(3))
        before = env._state.budget.nfev
        out = env.call_tool("run_analysis", {"code": "candidates = [[1.0, 2.0]]"})
        self.assertFalse(out["ok"])
        self.assertIn("length 3", out["error"])
        self.assertEqual(env._state.budget.nfev, before)

    def test_oversized_code_fails_the_schema(self):
        env = _environment(_bowl, np.zeros(3))
        out = env.call_tool("run_analysis", {"code": "#" * (MAX_CODE_CHARS + 1)})
        self.assertFalse(out["ok"])
        self.assertEqual(out["rejection_category"], "schema")

    def test_suggest_evaluates_the_minimiser_of_a_quadratic(self):
        env = _environment(_bowl, np.zeros(3))
        env.call_tool("run_trust_region", {"max_evaluations": 10})
        env.call_tool("run_poll_sweep", {"max_evaluations": 6})
        before = env._state.budget.nfev
        out = env.call_tool("run_analysis", {"code": "candidates = suggest(3)", "max_evaluations": 3})
        self.assertTrue(out["ok"], out)
        self.assertIn("degree-2 fit on all", out["summary"]["output"])
        self.assertEqual(out["evaluations"], 1)
        self.assertEqual(env._state.budget.nfev, before + 1)
        self.assertLess(out["f_best_after"], 1e-12)

    def test_without_helpers_a_call_to_suggest_is_a_name_error_at_no_cost(self):
        env = _environment(_bowl, np.zeros(3), analysis_helpers=False)
        env.call_tool("run_trust_region", {"max_evaluations": 10})
        env.call_tool("run_poll_sweep", {"max_evaluations": 6})
        before = env._state.budget.nfev
        out = env.call_tool("run_analysis", {"code": "candidates = suggest(3)", "max_evaluations": 3})
        self.assertFalse(out["ok"])
        self.assertEqual(out["rejection_category"], "precondition")
        self.assertIn("NameError", out["error"])
        self.assertEqual(env._state.budget.nfev, before)
        own = env.call_tool("run_analysis", {"code": "candidates = [[1.0, -0.5, 2.0]]",
                                             "max_evaluations": 1})
        self.assertTrue(own["ok"], own)
        self.assertEqual(own["f_best_after"], 0.0)

    def test_an_analysis_only_call_is_not_the_sampling_action_of_a_turn(self):
        for helpers in (True, False):
            with self.subTest(analysis_helpers=helpers):
                self._analysis_only_is_not_a_sampling_action(helpers)

    def _analysis_only_is_not_a_sampling_action(self, helpers):
        env = _environment(_bowl, np.zeros(3), analysis_helpers=helpers)
        env.begin_model_turn()
        self.assertTrue(env.call_tool("run_trust_region", {"max_evaluations": 5})["ok"])
        only = env.call_tool("run_analysis", {"code": "print(len(F))", "max_evaluations": 0})
        self.assertTrue(only["ok"], only)
        self.assertEqual(only["summary"]["output"], f"{env._state.budget.nfev}\n")
        sampling = env.call_tool("run_analysis", {"code": "candidates = [x_best + 0.01]",
                                                  "max_evaluations": 1})
        self.assertTrue(sampling.get("deferred"), sampling)
        env.begin_model_turn()
        self.assertTrue(env.call_tool("run_analysis", {"code": "print(1)", "max_evaluations": 0})["ok"])
        self.assertTrue(env.call_tool("run_trust_region", {"max_evaluations": 3})["ok"])

class AnalysisInstructions(unittest.TestCase):

    def test_the_resolved_setting_is_recorded_in_the_manifest_and_summary(self):
        options = {"maxfev": 5, "trace": "debug", "objective_noise": "unknown"}
        for toolset, helpers, expected in (("nexteval.toolset/1", True, True), ("nexteval.toolset/1", False, False)):
            with self.subTest(toolset=toolset, analysis_helpers=helpers), \
                    tempfile.TemporaryDirectory() as directory:
                result = minimize(_bowl, np.array([2.2, -0.7, 0.4]), runner=_Finalizer(),
                                  toolset=toolset, options={**options, "run_dir": directory,
                                                            "analysis_helpers": helpers})
                trace = pathlib.Path(result.trace_path)
                manifest = json.loads((trace / "manifest.json").read_text())
                summary = json.loads((trace / "summary.json").read_text())
                self.assertIs(manifest["options"]["analysis_helpers"], helpers)
                self.assertIs(manifest.get("analysis_helpers"), expected)
                self.assertIs(summary.get("analysis_helpers"), expected)
                if expected is None:
                    self.assertNotIn("analysis_helpers", manifest)
                    self.assertNotIn("analysis_helpers", summary)
                else:
                    self.assertEqual(manifest["catalog_fingerprint"],
                                     toolset_catalog(helpers).fingerprint())
                    self.assertEqual(manifest["task_instructions_version"],
                                     task_instructions_version(helpers))


class AnalysisHelpersOption(unittest.TestCase):
    def test_it_defaults_to_on_and_accepts_only_booleans(self):
        self.assertIs(SolverOptions().analysis_helpers, True)
        self.assertIs(SolverOptions.from_mapping({"analysis_helpers": False}).analysis_helpers, False)
        for value in (1, 0, "true", "off", None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "analysis_helpers"):
                SolverOptions.from_mapping({"analysis_helpers": value})

    def test_minimize_refuses_a_non_boolean_before_any_evaluation(self):
        calls = []

        def fun(x):
            calls.append(x)
            return _bowl(x)

        with self.assertRaisesRegex(ValueError, "analysis_helpers"):
            minimize(fun, np.zeros(3), runner=_Finalizer(), toolset="nexteval.toolset/1",
                     options={"maxfev": 5, "analysis_helpers": "yes"})
        self.assertEqual(calls, [])

    def test_off_through_minimize_reaches_the_runner_and_the_analysis_process(self):
        class Probe(_Finalizer):
            def run(self, task, gateway):
                self.task = task
                gateway.begin_turn()
                self.reply = gateway.call("run_analysis", {"code": "print(fit_poly)",
                                                           "max_evaluations": 0})
                return super().run(task, gateway)

        for helpers in (True, False):
            with self.subTest(analysis_helpers=helpers):
                runner = Probe()
                minimize(_bowl, np.array([2.2, -0.7, 0.4]), runner=runner, toolset="nexteval.toolset/1",
                         options={"maxfev": 20, "trace": "off", "objective_noise": "unknown",
                                  "analysis_helpers": helpers})
                self.assertEqual(runner.reply["ok"], helpers, runner.reply)
                self.assertEqual("NameError" in str(runner.reply.get("error")), not helpers)
                self.assertEqual("fit_poly" in runner.task["instructions"], helpers)
                described = " ".join(tool["description"] for tool in runner.task["tools"]
                                     if tool["name"] == "run_analysis")
                self.assertEqual("suggest" in described, helpers)


class _Finalizer:
    uses_external_model = True

    def __init__(self):
        self.seen = None

    def describe(self):
        return {"class": "Finalizer"}

    def run(self, task, gateway):
        gateway.begin_turn()
        self.seen = gateway.call("get_situation", {})
        gateway.begin_turn()
        gateway.call("finalize", {"reason": "test"})
        return {"stop": "completed"}


if __name__ == "__main__":
    unittest.main()
