"""Common startup transaction and bounded recovery from a failed evaluation.

There is no incumbent until a finite objective value exists. Startup probes
therefore precede policy/runner invocation and are not agent decisions. They
use the same raw ledger and budget as every later evaluation.
"""
from __future__ import annotations

from collections.abc import Callable
from time import monotonic
from types import MappingProxyType
from typing import Any

import numpy as np

from nexteval.options import SolverOptions

from .history import OptimizationHistory
from .state import OptimizationState
from .transaction import EvaluationTransaction


def run_preflight(
    controller: Any,
    *,
    options: SolverOptions,
    dimension: int,
) -> None:
    """Let a runner or policy refuse the configuration before ``f(x0)``.

    The optional hook is ``preflight(settings)``. ``settings`` is a read-only
    mapping of the solve's configuration that can matter to a harness or a
    transport: ``dimension``, ``maxfev``,
    ``wall_time_limit_s`` and ``user_instructions``. Keys may be added over
    time; the objective, ``x0`` and credentials are never included. A raised
    exception propagates unchanged: invalid configuration must cost zero
    objective calls and is never converted into an episode status. A
    controller without the method is simply not asked, the same convention
    as ``bind_model``.
    """
    preflight = getattr(controller, "preflight", None)
    if not callable(preflight):
        return
    settings = MappingProxyType(
        {
            "dimension": int(dimension),
            "maxfev": int(options.maxfev),
            "wall_time_limit_s": options.wall_time_limit_s,
            "user_instructions": options.user_instructions,
        }
    )
    preflight(settings)


def initialize_objective(
    x0: np.ndarray,
    *,
    state: OptimizationState,
    transaction: EvaluationTransaction,
    options: SolverOptions,
    emit: Callable[[str, dict[str, Any]], None],
    deadline: float | None = None,
) -> int | None:
    """Return a terminal status or a state with a finite incumbent.

    ``initial_recovery_evals`` counts additional real calls, not the original
    x0 evaluation. Coordinate probes use rhobeg, then alternate contracting
    and expanding sweeps. This is a bounded search, not a feasibility claim.
    """
    if deadline is None and options.wall_time_limit_s is not None:
        deadline = monotonic() + options.wall_time_limit_s
    first = transaction.commit(x0, decision_id=0, source_tool="initial_point").record
    if first.valid:
        return 0 if options.ftarget is not None and first.value <= options.ftarget else None

    state.invalid_evaluations += 1
    attempted = 0
    reason = "probe_limit"
    status: int | None = -1
    seen = {OptimizationHistory.key(x0)}
    limit = min(options.initial_recovery_evals, state.budget.remaining)
    # Limit candidate construction too: overflow or sub-ULP steps cannot
    # create an unbounded stream of free cache hits / unusable proposals.
    for index in range(4 * limit):
        if deadline is not None and monotonic() >= deadline:
            status, reason = 8, "wall_time_limit"
            break
        if attempted >= limit or state.budget.exhausted:
            reason = "evaluation_budget" if state.budget.exhausted else "probe_limit"
            break
        if state.invalid_evaluations >= options.invalid_limit():
            reason = "invalid_eval_limit"
            break
        sweep, offset = divmod(index, 2 * state.dimension)
        exponent = -(sweep + 1) // 2 if sweep % 2 else sweep // 2
        # Clamp only the geometric multiplier to finite floating-point range.
        scale = 4.0 ** max(-500, min(500, exponent))
        axis, sign_index = divmod(offset, 2)
        point = np.array(x0, dtype=float, copy=True)
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            point[axis] += (1.0 if sign_index == 0 else -1.0) * state.initial_radius * scale
        key = OptimizationHistory.key(point)
        if not np.all(np.isfinite(point)) or key in seen:
            continue
        seen.add(key)
        outcome = transaction.commit(point, decision_id=0, source_tool="initial_recovery")
        attempted += int(not outcome.cache_hit)
        if outcome.record.valid:
            status = (0 if options.ftarget is not None
                      and outcome.record.value <= options.ftarget else None)
            reason = "finite_incumbent"
            break
        state.invalid_evaluations += int(not outcome.cache_hit)
    else:
        if limit:
            reason = "candidate_limit"
    emit("initial_recovery", {
        "additional_evaluations": attempted,
        "invalid_evaluations": state.invalid_evaluations,
        "recovered": status is None or status == 0,
        "reason": reason,
        "nfev": state.budget.nfev,
    })
    return status
