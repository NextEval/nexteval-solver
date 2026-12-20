"""Workspace episode orchestrator for ``hybrid`` and ``full`` autonomy tiers (Solver 2.0)."""
from __future__ import annotations

import math
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Mapping
from uuid import uuid4

import numpy as np

from nexteval.autonomy import ResolvedAutonomy
from nexteval.bridge.fifo import FifoBridgeServer
from nexteval.bridge.server import BridgeServer
from nexteval.runtime.telemetry import aggregate_telemetry_dir
from nexteval.engine.budget import BudgetLedger
from nexteval.engine.evaluation_service import EvaluationService
from nexteval.engine.history import OptimizationHistory
from nexteval.engine.initialization import initialize_objective, run_preflight
from nexteval.engine.objective import ObjectiveInvoker
from nexteval.engine.solver import STATUS_MESSAGES, _best_or_none, _jsonable_history
from nexteval.engine.state import OptimizationState
from nexteval.engine.transaction import EvaluationTransaction
from nexteval.options import SolverOptions
from nexteval.result import DFOResult
from nexteval.trace import TraceWriter


def _observation_summary(options: SolverOptions) -> dict[str, Any]:
    policy = options.observation_policy()
    noise = policy["objective_noise"]
    cache = bool(policy["cache_evaluations"])
    if noise == "none":
        lead = "Observations are declared deterministic (evaluating the same point returns the same value)."
    elif noise == "present":
        lead = "Observations are declared noisy (evaluating the same point can vary)."
    else:
        lead = "Whether observations contain noise is unspecified; do not assume determinism or noise without evidence."
    cache_txt = (
        "Duplicate caching is on (exact repeats return cached values at 0 FE)."
        if cache
        else "Duplicate caching is off (every call consumes 1 FE and records a fresh observation)."
    )
    return {
        **policy,
        "statement": f"{lead} {cache_txt}",
    }


def run_workspace_episode(
    objective: Callable[..., float],
    x0: np.ndarray,
    args: tuple[Any, ...] = (),
    *,
    runner: Any,
    options: SolverOptions,
    resolved_autonomy: ResolvedAutonomy,
    toolset_source: str = "default",
) -> DFOResult:
    """Execute one workspace-mode solve (``hybrid`` or ``full``)."""
    run_preflight(runner, options=options, dimension=len(x0))

    started = time.monotonic()
    deadline = (
        None
        if options.wall_time_limit_s is None
        else started + float(options.wall_time_limit_s)
    )
    run_id = uuid4().hex[:12]
    dim = int(x0.shape[0])
    invoker = ObjectiveInvoker(objective, args, dim)
    budget = BudgetLedger(int(options.maxfev))
    history = OptimizationHistory()
    trace = TraceWriter(options.run_path(), run_id, config=options.resolved_trace())

    def emit(kind: str, payload: dict[str, Any]) -> None:
        trace.event(kind, payload)

    transaction = EvaluationTransaction(
        invoker,
        budget,
        history,
        emit,
        cache_evaluations=options.resolved_evaluation_cache(),
        cache_invalid_evaluations=options.cache_invalid_evaluations,
    )
    initial_radius = float(options.initial_radius(x0))
    state = OptimizationState(
        run_id=run_id,
        dimension=dim,
        history=history,
        budget=budget,
        radius=initial_radius,
        initial_radius=initial_radius,
    )
    rng = np.random.default_rng(int(options.seed))

    init_status = initialize_objective(
        x0,
        state=state,
        transaction=transaction,
        options=options,
        emit=emit,
        deadline=deadline,
    )

    obs_info = _observation_summary(options)
    allow_campaigns = resolved_autonomy.effective == "hybrid"
    service = EvaluationService(
        state=state,
        transaction=transaction,
        options=options,
        x0=x0,
        started_monotonic=started,
        observation_policy=obs_info,
        capabilities={
            "autonomy": resolved_autonomy.effective,
            "assistance": options.workspace_assistance,
            "allow_campaigns": allow_campaigns,
        },
        trace=trace,
        allow_campaigns=allow_campaigns,
        rng=rng,
        run_on_owner_thread=False,
    )
    if init_status is not None and init_status != -1:
        service.status = init_status
    elif budget.exhausted:
        service.status = 1
    elif deadline is not None and time.monotonic() >= deadline:
        service.status = 8

    runner_report: Mapping[str, Any] | None = None
    runner_error: str | None = None

    if service.status is None:
        use_fifo = getattr(runner, "bridge_transport", "unix") == "fifo"
        sock_dir = Path(tempfile.mkdtemp(prefix="nexteval-ipc-"))
        telemetry_counts: dict[str, int] = {}
        keep_ws = bool(getattr(runner, "keep_workspace", False))
        if use_fifo:
            ipc_dir = sock_dir / "work" / ".nexteval_ipc"
            server: Any = FifoBridgeServer(ipc_dir, service, cleanup_dir=not keep_ws)
            endpoint = server.endpoint
            extra_ws_root = str(sock_dir)
        else:
            sock_path = sock_dir / "eval.sock"
            server = BridgeServer(sock_path, service)
            endpoint = str(sock_path)
            extra_ws_root = None
        server.start()
        try:
            wall_rem = (
                None if deadline is None else max(0.0, deadline - time.monotonic())
            )
            workspace_spec = {
                "contract": "nexteval.workspace-agent/1",
                "dimension": dim,
                "x0": x0.tolist(),
                "f0": float(history.records[0].value) if history.records and history.records[0].valid else None,
                "maxfev": int(options.maxfev),
                "remaining": int(budget.remaining),
                "wall_time_remaining_s": wall_rem,
                "autonomy": resolved_autonomy.to_dict(),
                "workspace_assistance": options.workspace_assistance,
                "allow_campaigns": allow_campaigns,
                "observation_policy": obs_info,
                "user_instructions": options.user_instructions,
                "host_workspace_root": extra_ws_root,
            }
            try:
                returned = runner.run_workspace(workspace_spec, endpoint)
                if returned is not None and not isinstance(returned, Mapping):
                    raise TypeError("workspace runner report must be a mapping or None")
                runner_report = returned
            except Exception as exc:
                runner_error = f"{type(exc).__name__}: {exc}"
                if service.status is None:
                    service.status = 9
        finally:
            service.revoke()
            if use_fifo:
                telemetry_counts = aggregate_telemetry_dir(ipc_dir)
            else:
                telemetry_counts = aggregate_telemetry_dir(sock_dir)
            server.stop()
            if not keep_ws:
                try:
                    import shutil as _sh; _sh.rmtree(sock_dir, ignore_errors=True)
                except OSError:
                    pass

        if service.interrupted is not None:
            raise service.interrupted

        if service.status is None:
            stop_str = str((runner_report or {}).get("stop") or "")
            if stop_str == "wall-timeout" or (deadline is not None and time.monotonic() >= deadline):
                service.status = 8
            elif stop_str in ("harness-error", "provider-error"):
                service.status = 9
                if runner_error is None:
                    runner_error = f"workspace runner reported stop={stop_str!r}"
            elif service.raw_eval_calls > 0 or service.campaign_calls > 0:
                service.status = 7
            else:
                service.status = 12

        # Optional deterministic autopilot fallback (opt-in only, after socket revoked)
        if (
            options.workspace_fallback
            and not budget.exhausted
            and service.status in (8, 9, 12)
            and (deadline is None or time.monotonic() < deadline)
        ):
            fb_service = EvaluationService(
                state=state,
                transaction=transaction,
                options=options,
                x0=x0,
                started_monotonic=started,
                observation_policy=obs_info,
                capabilities={"fallback": True},
                trace=trace,
                allow_campaigns=True,
                rng=rng,
            )
            stalls = 0
            while not budget.exhausted and stalls < 6 and fb_service.status is None:
                if deadline is not None and time.monotonic() >= deadline:
                    break
                params: dict[str, Any] = {"max_evaluations": min(2 * dim + 1, budget.remaining)}
                if stalls > 0:
                    params.update({"continuation": "reset", "radius_reference": "initial_radius", "radius_factor": 1.0})
                else:
                    params["continuation"] = "auto"
                rep = fb_service.run_campaign("run_trust_region", params)
                spent = int(rep.get("evaluations_spent", 0))
                stalls = 0 if spent > 0 else stalls + 1
            if budget.exhausted:
                service.status = 1

    final_status = int(service.status if service.status is not None else 7)
    best = history.best_or_none()
    if best is not None:
        best_x = best.x.copy()
        best_f = float(best.value)
    else:
        best_x = np.array(x0, dtype=float, copy=True)
        best_f = math.nan

    success = final_status in (0, 1, 2, 7) and best is not None
    elapsed = time.monotonic() - started
    message = STATUS_MESSAGES.get(final_status, f"Workspace episode ended with status {final_status}")
    eval_hist = _jsonable_history(history) if options.return_evaluation_history else None

    result = DFOResult(
        x=best_x,
        fun=best_f,
        success=success,
        status=final_status,
        message=message,
        nfev=int(budget.nfev),
        nit=int(service.raw_eval_calls + service.campaign_calls),
        radius=float(state.radius),
        elapsed_seconds=float(elapsed),
        evaluation_history=eval_hist,
    )
    result.autonomy = resolved_autonomy.to_dict()
    result.workspace_assistance = options.workspace_assistance
    result.runner_report = dict(runner_report) if runner_report is not None else None
    result.runner_error = runner_error
    result.raw_eval_calls = int(service.raw_eval_calls)
    result.campaign_calls = int(service.campaign_calls)
    result.telemetry = dict(telemetry_counts) if "telemetry_counts" in locals() else {}
    return result
