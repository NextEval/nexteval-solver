"""Offline check of the default (paper) configuration; no provider, no network.

`FakeTextModel` replays a reply without a tool call, so the agent session ends
at once and the textbook-default autopilot spends the budget through
`FallbackRunner`, exactly as after a failed session in a real run.
"""
import numpy as np

from nexteval import FakeTextModel, solve


def bowl(x: np.ndarray) -> float:
    return float((x[0] - 1.0) ** 2 + 3.0 * (x[1] + 0.5) ** 2)


result = solve(
    bowl,
    np.array([3.0, 2.0]),
    options={"model": FakeTextModel(["no tool call"]), "maxfev": 40, "trace": "off"},
)
fallback = result.runner_report["fallback"]
print(f"nfev = {result.nfev}")
print(f"f(best) = {result.fun:.3g}")
print(f"fallback used = {fallback['used']} ({fallback['reason']}, policy {fallback['policy']})")
