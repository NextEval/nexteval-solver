"""A runner capacity/protocol stop must not impersonate agent finalization."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from nexteval import ToolCallingTaskRunner, minimize
from nexteval.agent.contracts import ModelResponse, ModelToolCall
from nexteval.models.fake import FakeTextModel, tool_call_reply


class RunnerAuthoredStopTests(unittest.TestCase):
    def test_runner_failure_labels_with_and_without_progress(self):
        for truncated in (True, False):
            for progress in (True, False):
                with self.subTest(truncated=truncated, progress=progress):
                    self._assert_failure(truncated, progress)

    def _assert_failure(self, truncated, progress):
        outputs = []
        if progress:
            outputs.append(tool_call_reply(ModelToolCall(
                id="sample", name="run_trust_region", arguments={"max_evaluations": 3},
            )))
        outputs.append(ModelResponse(text="", truncated=truncated))
        model = FakeTextModel(outputs)
        points = []

        def fun(x):
            points.append(x.copy())
            return float(x @ x)

        with tempfile.TemporaryDirectory() as directory:
            result = minimize(
                fun, np.array([1.0, 2.0]), model=model,
                runner=ToolCallingTaskRunner(truncation_recovery={"max_retries": 0}),
                options={"maxfev": 30, "return_evaluation_history": True,
                         "trace": "debug", "run_dir": directory},
            )
            summary = json.loads((Path(result.trace_path) / "summary.json").read_text())
            events = [json.loads(line) for line in
                      (Path(result.trace_path) / "events.jsonl").read_text().splitlines()]
        expected = "model-truncation-exhausted" if truncated else "model-no-tool-progress"
        self.assertEqual(result.status, 9)
        self.assertFalse(result.success)
        self.assertFalse(result.comparable_under_budget)
        self.assertEqual(result.runner_report["stop"], expected)
        self.assertEqual(summary["runner_stop"]["kind"], "error")
        self.assertIsNone(summary["finalize_reason"])
        self.assertFalse(any(event["type"] == "tool_call" and
                             event["payload"].get("tool") == "finalize" for event in events))
        self.assertEqual(result.nfev, len(points))
        self.assertEqual(result.nfev, len(result.history))
        self.assertEqual(result.nfev, 4 if progress else 1)
        self.assertEqual(result.fun, min(float(x @ x) for x in points))
        self.assertEqual(result.fallback_count, 0)

    def test_truncation_after_progress_is_not_agent_success(self):
        model = FakeTextModel([
            tool_call_reply(ModelToolCall(
                id="sample", name="run_trust_region", arguments={"max_evaluations": 3},
            )),
            ModelResponse(text="", truncated=True),
        ])
        points = []

        def fun(x):
            points.append(x.copy())
            return float(x @ x)

        result = minimize(
            fun, np.array([1.0, 2.0]), model=model,
            runner=ToolCallingTaskRunner(truncation_recovery={"max_retries": 0}),
            options={"maxfev": 30, "return_evaluation_history": True},
        )
        self.assertGreater(result.nfev, 1)
        self.assertEqual(result.nfev, len(points))
        self.assertEqual(result.nfev, len(result.history))
        self.assertFalse(result.success)
        self.assertEqual(result.status, 9)
        self.assertEqual(result.fallback_count, 0)
        self.assertEqual(result.runner_report["stop"], "model-truncation-exhausted")
        self.assertEqual(result.runner_report["model_calls"], 2)
        self.assertEqual(result.fun, min(float(x @ x) for x in points))


if __name__ == "__main__":
    unittest.main()
