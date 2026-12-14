"""Deterministic numerical reference runs, never public agent defaults.

These helpers run the autopilot (the agent's fallback policy) for kernel and
ledger regression tests. Agent/provider tests must use their own runner or
fake model through the unmodified public entrypoints instead.
"""
from nexteval import minimize
from nexteval.engine.autopilot import AutopilotRunner


def reference_minimize(fun, x0, *, options=None):
    """A deterministic task episode driven by the autopilot under nexteval.toolset/1."""
    return minimize(
        fun, x0, runner=AutopilotRunner(), toolset="nexteval.toolset/1", options=options,
    )


def reference_solve(fun, x0, options=None):
    """The same reference run (kept as a separate name for call-site intent)."""
    return reference_minimize(fun, x0, options=options)
