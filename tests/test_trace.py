import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nexteval import minimize
from nexteval.engine.autopilot import AutopilotRunner


def _read_events(trace_path: str) -> list[dict]:
    return [
        json.loads(line)
        for line in (Path(trace_path) / "events.jsonl").read_text(encoding="utf-8").splitlines()
    ]


class TraceTests(unittest.TestCase):

    def test_same_seed_same_config_traces_match(self) -> None:
        volatile = {"run_id", "wall_time", "latency_s"}

        def scrub(value):
            if isinstance(value, dict):
                return {key: scrub(item) for key, item in value.items()
                        if key not in volatile}
            if isinstance(value, list):
                return [scrub(item) for item in value]
            return value

        def normalized_events(trace_path: str) -> list:
            return [
                (event["seq"], event["type"], scrub(event["payload"]))
                for event in _read_events(trace_path)
            ]

        with tempfile.TemporaryDirectory() as directory:
            runs = []
            for _ in range(2):
                result = minimize(
                    lambda x: float(np.sum((x - 0.3) ** 2)),
                    np.array([1.5, -0.5]),
                    options={"maxfev": 20, "seed": 12, "run_dir": directory, "trace": "trajectory"},
                    runner=AutopilotRunner(), toolset="nexteval.toolset/1",
                )
                runs.append(normalized_events(result.trace_path))
            self.assertEqual(runs[0], runs[1])


if __name__ == "__main__":
    unittest.main()
