"""Model-driven task demo; configure the provider environment before running.

Uses ANTHROPIC_BASE_URL, ANTHROPIC_MODEL, and ANTHROPIC_AUTH_TOKEN (or
ANTHROPIC_API_KEY). This example makes real provider requests.
"""
import numpy as np

from nexteval import solve


def sphere(x: np.ndarray) -> float:
    return float(x @ x)


result = solve(
    sphere,
    np.array([2.0, -1.0, 0.5]),
    options={"model": "env", "maxfev": 80,
             "seed": 7, "trace": "trajectory"},
)

print(f"f(x0) = {sphere(np.array([2.0, -1.0, 0.5])):.6g}")
print(f"f(best) = {result.fun:.6g}")
print(f"nfev = {result.nfev}")
print(f"trace = {result.trace_path}")
