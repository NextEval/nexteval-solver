"""The 1.0 defaults are the paper configuration.

Toolset nexteval.toolset/1 (the shared decision space), prompt task-shared/1, and the
built-in runner wrapped in FallbackRunner, so the textbook-default autopilot
spends what a failed agent session leaves. ``analysis_block_scipy``
reproduces the experiments' scipy block in run_analysis. Offline and
deterministic.
"""
from __future__ import annotations

import unittest

import numpy as np

from nexteval import (
    FakeTextModel,
    FallbackRunner,
    ModelToolCall,
    NativeToolRunner,
    ProviderRequestError,
    minimize,
    solve,
)
from nexteval.agent.task_runner import _SYSTEM_PROMPTS
from nexteval.engine import analysis_sandbox
from nexteval.engine.analysis_sandbox import run_analysis_code
from nexteval.models.fake import tool_call_reply
from tests.test_run_analysis import DATA

OPTIONS = {"maxfev": 24, "trace": "off", "return_evaluation_history": True,
           "runner_options": {"retry": {"max_attempts": 1, "backoff_s": 0.0}}}


def _bowl(x):
    x = np.asarray(x, dtype=float)
    return float((x[0] - 1.0) ** 2 + 3.0 * (x[1] + 0.5) ** 2)


def _failing_model():
    return FakeTextModel([ProviderRequestError("HTTP 401 unauthorized", category="auth",
                                               status_code=401)])


def _history(result):
    return [(tuple(float(v) for v in rec["x"]), repr(rec.get("f")))
            for rec in result.history or []]


class Recorder:
    """A task runner that records the task it was handed, then finalizes."""

    def describe(self):
        return {"class": "Recorder"}

    def run(self, task, gateway):
        self.task = task
        gateway.call("finalize", {"reason": "recorded"})
        return {"stop": "finalized"}


class PaperDefaultTests(unittest.TestCase):

    def test_the_model_receives_the_paper_prompt_and_toolset(self):
        model = FakeTextModel([tool_call_reply(ModelToolCall(
            id="f", name="finalize", arguments={"reason": "done"}))])
        result = solve(_bowl, np.array([3.0, 2.0]), {**OPTIONS, "model": model})
        first = model.requests[0]
        system = [m for m in first.messages if m.get("role") == "system"]
        self.assertEqual(system[0]["content"], _SYSTEM_PROMPTS["task-shared/1"])
        self.assertIn('"toolset": "nexteval.toolset/1"', first.messages[1]["content"])
        self.assertEqual(result.runner_report["fallback"], {"used": False})

    def test_a_failed_session_falls_back_like_the_experiment_wiring(self):
        default = solve(_bowl, np.array([3.0, 2.0]), {**OPTIONS, "model": _failing_model()})
        wired = minimize(
            _bowl, np.array([3.0, 2.0]), model=_failing_model(), toolset="nexteval.toolset/1",
            runner=FallbackRunner(NativeToolRunner(prompt_version="task-shared/1",
                                                   retry={"max_attempts": 1, "backoff_s": 0.0})),
            options={key: value for key, value in OPTIONS.items() if key != "runner_options"})
        fallback = default.runner_report["fallback"]
        self.assertTrue(fallback["used"])
        self.assertEqual(fallback["policy"], "textbook")
        self.assertEqual(default.nfev, OPTIONS["maxfev"])
        self.assertEqual(_history(default), _history(wired))
        self.assertEqual(default.runner_report["fallback"], wired.runner_report["fallback"])

    def test_a_reply_without_a_tool_call_falls_back_and_keeps_the_agent_stop(self):
        model = FakeTextModel(["no tools here"] * 8)
        result = solve(_bowl, np.array([3.0, 2.0]), {**OPTIONS, "model": model})
        self.assertEqual(result.runner_report["stop"], "model-no-tool-progress")
        self.assertEqual(result.runner_report["fallback"]["reason"],
                         "agent-stop:model-no-tool-progress")
        self.assertEqual(result.nfev, OPTIONS["maxfev"])


class SuppliedRunnerTests(unittest.TestCase):

    def test_a_supplied_runner_is_used_as_given(self):
        recorder = Recorder()
        result = minimize(_bowl, np.array([3.0, 2.0]), runner=recorder,
                          options={"maxfev": 5, "trace": "off"})
        self.assertEqual(recorder.task["toolset"], "nexteval.toolset/1")
        self.assertNotIn("fallback", result.runner_report or {})



class AnalysisScipyBlockTests(unittest.TestCase):
    def test_the_blocked_runner_is_the_experiment_patch(self):
        # The experiments' harness patched the runner text exactly like this.
        runner = analysis_sandbox._RUNNER
        start = runner.index("try:\n    import scipy")
        end = runner.index("    scipy = None\n", start) + len("    scipy = None\n")
        runner = runner[:start] + "scipy = None\n" + runner[end:]
        patched = runner.replace('blocked_modules = {"socket",', 'blocked_modules = {"scipy", "socket",', 1)
        self.assertNotEqual(patched, analysis_sandbox._RUNNER)
        self.assertEqual(analysis_sandbox._RUNNER_NO_SCIPY, patched)

    def test_blocked_scipy_cannot_be_imported(self):
        out = run_analysis_code("print(scipy is None)\nimport scipy", DATA, seed=1, block_scipy=True)
        self.assertEqual(out.output.strip(), "True")
        self.assertIn("analysis sandbox: import scipy is not allowed", out.error)
        self.assertFalse(out.scipy)

    def test_the_option_reaches_run_analysis_and_is_validated(self):
        class Analyse:
            def describe(self):
                return {"class": "Analyse"}

            def run(self, task, gateway):
                gateway.begin_turn()
                self.result = gateway.call("run_analysis", {"code": "import scipy",
                                                            "max_evaluations": 0})
                gateway.call("finalize", {"reason": "done"})
                return {"stop": "finalized"}

        for block, expected in ((True, "import scipy is not allowed"), (False, None)):
            with self.subTest(block=block):
                runner = Analyse()
                minimize(_bowl, np.array([3.0, 2.0]), runner=runner,
                         options={"maxfev": 5, "trace": "off", "analysis_block_scipy": block})
                text = str(runner.result)
                if expected:
                    self.assertIn(expected, text)
                else:
                    self.assertNotIn("import scipy is not allowed", text)
        with self.assertRaisesRegex(ValueError, "analysis_block_scipy"):
            minimize(_bowl, np.array([3.0, 2.0]), runner=Analyse(),
                     options={"maxfev": 5, "analysis_block_scipy": "yes"})


if __name__ == "__main__":
    unittest.main()
