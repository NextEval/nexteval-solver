"""Custom runner diagnostics must not leak credentials into results or traces."""
import json
from pathlib import Path
import tempfile
import unittest
from uuid import uuid4

import numpy as np

from nexteval import minimize


class RunnerReportRedactionTests(unittest.TestCase):
    def test_exception_and_nested_report_are_sanitized_without_changing_history(self):
        token = "sk-ant-" + "notarealcredential" * 2
        prefixed_token = f"ark-{uuid4()}-abcde"
        for raises in (False, True):
            with self.subTest(raises=raises), tempfile.TemporaryDirectory() as directory:
                report = {"stop": "provider-error", "api_key": "opaque-private-value",
                          "diagnostics": [{"message": token, "detail": prefixed_token,
                                           "password": "nested-private-value"}],
                          "provider_retries": 0}

                class Runner:
                    def run(self, task, gateway):
                        if raises:
                            raise RuntimeError(f"failure {token} {prefixed_token}")
                        return report

                    def describe(self):
                        return {"name": "custom", "api_key": "description-private-value"}

                calls = []

                def objective(x):
                    calls.append(x.copy())
                    return float(x @ x)

                result = minimize(objective, np.array([1., 2.]), runner=Runner(),
                                  options={"maxfev": 10, "trace": "trajectory",
                                           "run_dir": directory,
                                           "return_evaluation_history": True})
                self.assertEqual(result.status, 9)
                self.assertEqual(result.nfev, 1)
                self.assertEqual(len(calls), 1)
                self.assertEqual(len(result.history), 1)
                self.assertEqual(result.fun, 5.)
                rendered = json.dumps(dict(result), default=str)
                rendered += "".join(p.read_text() for p in Path(directory).rglob("*.json*"))
                for secret in (token, prefixed_token, "opaque-private-value",
                               "nested-private-value", "description-private-value"):
                    self.assertNotIn(secret, rendered)
                if not raises:
                    self.assertEqual(result.runner_report["stop"], "provider-error")
                    self.assertEqual(result.runner_report["provider_retries"], 0)
                    self.assertEqual(report["api_key"], "opaque-private-value")


if __name__ == "__main__":
    unittest.main()
