"""Serialized trusted evaluation service for workspace & hybrid episodes (Solver 2.0)."""
from __future__ import annotations

import hashlib
import math
import queue
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping

import numpy as np

from nexteval.agent.policy import Action
from nexteval.bridge.protocol import (
    EvalReply,
    FLAG_BEST_VALID,
    FLAG_CACHE_HIT,
    FLAG_REPLAYED,
    FLAG_VALUE_VALID,
    RC_BUDGET_EXHAUSTED,
    RC_CACHE_HIT,
    RC_INVALID,
    RC_MALFORMED,
    RC_OK,
    RC_REPLAY_CONFLICT,
    RC_REVOKED,
    RC_TERMINATED,
)
from nexteval.catalog.spec import resolve_parameters_from_manual
from nexteval.engine.decisions import DecisionMemory
from nexteval.engine.method_book import MethodBook
from nexteval.engine.methods import (
    MethodContext,
    MethodError,
    MethodStop,
    build_method,
)
from nexteval.engine.radius import resolve_radius_policy
from nexteval.engine.solver import (
    DecisionCounters,
    ResolvedDecision,
    TrustRegionState,
    _build_snapshot,
    _validate_batch,
    apply_resolved_decision,
)
from nexteval.engine.state import OptimizationState
from nexteval.engine.transaction import EvaluationTransaction
from nexteval.options import SolverOptions
from nexteval.tools import DEFAULT_TOOLSET, resolve_toolset
from nexteval.trace import TraceWriter


@dataclass(frozen=True)
class _ReplayEntry:
    payload_digest: bytes
    reply: EvalReply


class EvaluationService:
    """Thread-safe serialized owner of evaluations, ledger reads, and hybrid campaigns."""

    def __init__(
        self,
        *,
        state: OptimizationState,
        transaction: EvaluationTransaction,
        options: SolverOptions,
        x0: np.ndarray,
        started_monotonic: float,
        observation_policy: Mapping[str, Any],
        capabilities: Mapping[str, Any],
        trace: TraceWriter | None = None,
        allow_campaigns: bool = False,
        rng: np.random.Generator | None = None,
        run_on_owner_thread: bool = False,
    ) -> None:
        self._state = state
        self._transaction = transaction
        self._options = options
        self._x0 = np.array(x0, dtype=float, copy=True)
        self._x0.flags.writeable = False
        self._started = float(started_monotonic)
        self._deadline = (
            None
            if options.wall_time_limit_s is None
            else self._started + float(options.wall_time_limit_s)
        )
        self._observation_policy = dict(observation_policy)
        self._capabilities = dict(capabilities)
        self._trace = trace
        self._allow_campaigns = bool(allow_campaigns)
        self._rng = rng if rng is not None else np.random.default_rng(int(options.seed))
        self._method_book = MethodBook() if allow_campaigns else None
        self._registry = (
            resolve_toolset(options.toolset or DEFAULT_TOOLSET).with_analysis_helpers(options.analysis_helpers)
            if allow_campaigns
            else None
        )
        self._counters = DecisionCounters()
        self._trust_region = TrustRegionState()
        self._radius_policy = resolve_radius_policy(options.radius_policy)
        self._decision_memory = DecisionMemory()
        self._lock = threading.RLock()
        self._replay: dict[bytes, _ReplayEntry] = {}
        self._status: int | None = None
        self._revoked: bool = False
        self._finalized_reason: str | None = None
        self._raw_eval_calls: int = 0
        self._campaign_calls: int = 0
        self._campaign_evals: int = 0
        self._interrupted: BaseException | None = None

        self._run_on_owner_thread = bool(run_on_owner_thread)
        self._work_queue: queue.Queue[tuple[Callable[[], Any], threading.Event, list[Any]]] = queue.Queue()
        self._owner_stop = threading.Event()

    @property
    def status(self) -> int | None:
        with self._lock:
            return self._status

    @status.setter
    def status(self, value: int | None) -> None:
        with self._lock:
            self._status = value

    @property
    def interrupted(self) -> BaseException | None:
        with self._lock:
            return self._interrupted

    @property
    def raw_eval_calls(self) -> int:
        with self._lock:
            return self._raw_eval_calls

    @property
    def campaign_calls(self) -> int:
        with self._lock:
            return self._campaign_calls

    @property
    def finalized_reason(self) -> str | None:
        with self._lock:
            return self._finalized_reason

    def revoke(self) -> None:
        with self._lock:
            self._revoked = True

    def _dispatch(self, fn: Callable[[], Any]) -> Any:
        if not self._run_on_owner_thread:
            with self._lock:
                return fn()
        done = threading.Event()
        box: list[Any] = []
        self._work_queue.put((lambda: self._locked_call(fn), done, box))
        done.wait()
        ok, val = box[0]
        if not ok:
            raise val
        return val

    def _locked_call(self, fn: Callable[[], Any]) -> Any:
        with self._lock:
            return fn()

    def _best_fields(self) -> tuple[int, float, int]:
        best = self._state.history.best_or_none()
        if best is None:
            return 0, math.nan, 0
        return int(best.eval_id), float(best.value), FLAG_BEST_VALID

    def _check_admission_locked(self) -> int | None:
        if self._revoked:
            return RC_REVOKED
        if self._state.budget.exhausted:
            if self._status is None:
                self._status = 1
            return RC_BUDGET_EXHAUSTED
        if self._status is not None:
            return RC_TERMINATED
        if self._deadline is not None and time.monotonic() >= self._deadline:
            self._status = 8
            return RC_TERMINATED
        if self._state.invalid_evaluations >= self._options.invalid_limit():
            self._status = 4
            return RC_TERMINATED
        return None

    def _update_terminal_locked(self, record: Any) -> None:
        if record.status == "interrupted":
            self._status = 9
            return
        if record.valid and self._options.ftarget is not None:
            if float(record.value) <= float(self._options.ftarget):
                self._status = 0
                return
        if self._state.invalid_evaluations >= self._options.invalid_limit():
            self._status = 4
            return
        if self._state.budget.exhausted:
            self._status = 1
            return
        if self._deadline is not None and time.monotonic() >= self._deadline:
            self._status = 8

    def hello(self) -> dict[str, Any]:
        with self._lock:
            return {
                "protocol": "nexteval.eval/1",
                "dimension": int(self._state.dimension),
                "x0": self._x0.tolist(),
                "maxfev": int(self._options.maxfev),
                "nfev": int(self._state.budget.nfev),
                "remaining": int(self._state.budget.remaining),
                "ledger_version": int(self._state.history.version),
                "observation_policy": dict(self._observation_policy),
                "capabilities": dict(self._capabilities),
                "allow_campaigns": self._allow_campaigns,
            }

    def state_dict(self) -> dict[str, Any]:
        with self._lock:
            best_id, best_val, best_flag = self._best_fields()
            return {
                "nfev": int(self._state.budget.nfev),
                "maxfev": int(self._options.maxfev),
                "remaining": int(self._state.budget.remaining),
                "best_eval_id": best_id,
                "best_value": best_val if best_flag else None,
                "status": self._status,
                "revoked": self._revoked,
                "ledger_version": int(self._state.history.version),
                "invalid_count": int(self._state.invalid_evaluations),
            }

    def history_page(self, *, after_eval_id: int = 0, limit: int = 2048) -> dict[str, Any]:
        with self._lock:
            cap = max(1, min(int(limit), 8192))
            recs = self._state.history.slice_after(after_eval_id, cap)
            items = [
                {
                    "eval_id": int(r.eval_id),
                    "x": r.x.tolist(),
                    "value": float(r.value) if r.valid else None,
                    "valid": bool(r.valid),
                    "status": str(r.status),
                    "source": str(r.source_tool),
                }
                for r in recs
            ]
            total = len(self._state.history)
            last_id = items[-1]["eval_id"] if items else int(after_eval_id)
            return {
                "records": items,
                "total": total,
                "has_more": last_id < total,
                "ledger_version": int(self._state.history.version),
                "nfev": int(self._state.budget.nfev),
                "remaining": int(self._state.budget.remaining),
            }

    def finalize(self, reason: str = "") -> dict[str, Any]:
        with self._lock:
            if self._status is None and not self._revoked:
                self._status = 7
                self._finalized_reason = str(reason)[:500]
            return self.state_dict()

    def evaluate_raw(self, payload: bytes, request_id: bytes) -> EvalReply:
        return self._dispatch(lambda: self._evaluate_raw_locked(payload, request_id))

    def _evaluate_raw_locked(self, payload: bytes, request_id: bytes) -> EvalReply:
        digest = hashlib.blake2b(payload, digest_size=16).digest()
        prior = self._replay.get(request_id)
        if prior is not None:
            if prior.payload_digest != digest:
                best_id, best_val, best_flag = self._best_fields()
                return EvalReply(
                    result_code=RC_REPLAY_CONFLICT,
                    flags=best_flag,
                    terminal_status=int(self._status or 0),
                    eval_id=0,
                    nfev=int(self._state.budget.nfev),
                    remaining=int(self._state.budget.remaining),
                    best_eval_id=best_id,
                    value=math.nan,
                    best_value=best_val,
                )
            r = prior.reply
            return EvalReply(
                result_code=r.result_code,
                flags=r.flags | FLAG_REPLAYED,
                terminal_status=r.terminal_status,
                eval_id=r.eval_id,
                nfev=r.nfev,
                remaining=r.remaining,
                best_eval_id=r.best_eval_id,
                value=r.value,
                best_value=r.best_value,
            )

        n = int(self._state.dimension)
        if len(payload) != 8 * n:
            best_id, best_val, best_flag = self._best_fields()
            return EvalReply(
                result_code=RC_MALFORMED,
                flags=best_flag,
                terminal_status=int(self._status or 0),
                eval_id=0,
                nfev=int(self._state.budget.nfev),
                remaining=int(self._state.budget.remaining),
                best_eval_id=best_id,
                value=math.nan,
                best_value=best_val,
            )
        point = np.frombuffer(payload, dtype="<f8").copy()
        if not np.all(np.isfinite(point)):
            best_id, best_val, best_flag = self._best_fields()
            return EvalReply(
                result_code=RC_MALFORMED,
                flags=best_flag,
                terminal_status=int(self._status or 0),
                eval_id=0,
                nfev=int(self._state.budget.nfev),
                remaining=int(self._state.budget.remaining),
                best_eval_id=best_id,
                value=math.nan,
                best_value=best_val,
            )

        refused = self._check_admission_locked()
        if refused is not None:
            best_id, best_val, best_flag = self._best_fields()
            return EvalReply(
                result_code=refused,
                flags=best_flag,
                terminal_status=int(self._status or 0),
                eval_id=0,
                nfev=int(self._state.budget.nfev),
                remaining=int(self._state.budget.remaining),
                best_eval_id=best_id,
                value=math.nan,
                best_value=best_val,
            )

        self._state.decision_id += 1
        decision_id = int(self._state.decision_id)
        try:
            outcome = self._transaction.commit(
                point, decision_id=decision_id, source_tool="workspace_eval"
            )
        except BaseException as exc:
            self._interrupted = exc
            self._status = 9
            best_id, best_val, best_flag = self._best_fields()
            return EvalReply(
                result_code=RC_TERMINATED,
                flags=best_flag,
                terminal_status=9,
                eval_id=len(self._state.history),
                nfev=int(self._state.budget.nfev),
                remaining=int(self._state.budget.remaining),
                best_eval_id=best_id,
                value=math.nan,
                best_value=best_val,
            )

        record = outcome.record
        if not outcome.cache_hit:
            self._raw_eval_calls += 1
            if not record.valid:
                self._state.invalid_evaluations += 1
            self._update_terminal_locked(record)

        best_id, best_val, best_flag = self._best_fields()
        flags = best_flag
        if record.valid:
            flags |= FLAG_VALUE_VALID
        if outcome.cache_hit:
            flags |= FLAG_CACHE_HIT
            rc = RC_CACHE_HIT
        elif record.valid:
            rc = RC_OK
        else:
            rc = RC_INVALID

        reply = EvalReply(
            result_code=rc,
            flags=flags,
            terminal_status=int(self._status or 0),
            eval_id=int(record.eval_id),
            nfev=int(self._state.budget.nfev),
            remaining=int(self._state.budget.remaining),
            best_eval_id=best_id,
            value=float(record.value) if record.valid else math.nan,
            best_value=best_val,
        )
        self._replay[request_id] = _ReplayEntry(payload_digest=digest, reply=reply)
        return reply

    def _make_snapshot_locked(self) -> Any:
        assert self._registry is not None and self._method_book is not None
        return _build_snapshot(
            self._state,
            self._registry,
            self._trust_region.to_dict(self._radius_policy),
            self._decision_memory.view(),
            self._method_book.view(),
            evaluation_cache=bool(self._options.resolved_evaluation_cache()),
        )

    def run_campaign(self, name: str, parameters: Mapping[str, Any]) -> dict[str, Any]:
        return self._dispatch(lambda: self._run_campaign_locked(name, parameters))

    def _run_campaign_locked(self, name: str, parameters: Mapping[str, Any]) -> dict[str, Any]:
        if not self._allow_campaigns or self._method_book is None or self._registry is None:
            return {"ok": False, "error": "campaigns are only available in hybrid autonomy mode"}
        refused = self._check_admission_locked()
        if refused is not None:
            return {
                "ok": False,
                "error": f"evaluation refused (code={refused}, status={self._status})",
                "nfev": int(self._state.budget.nfev),
                "remaining": int(self._state.budget.remaining),
            }
        from nexteval.agent.action_schema import validate_parameters

        allowed_campaigns = {
            "run_trust_region", "run_line_search", "run_poll_sweep",
            "run_coordinate_search", "run_geometry_rebuild", "newton_jump",
        }
        manuals = self._registry.campaign_manuals()
        if name not in allowed_campaigns or name not in manuals:
            return {"ok": False, "error": f"Unknown or disallowed campaign {name!r}; known: {sorted(allowed_campaigns & set(manuals))}"}
        params = dict(parameters or {})
        raw_req = params.get("max_evaluations", min(2 * self._state.dimension + 1, self._state.budget.remaining))
        if isinstance(raw_req, bool) or not isinstance(raw_req, int) or raw_req < 1:
            return {"ok": False, "error": "max_evaluations must be an integer >= 1"}
        schema = manuals[name].json_schema()
        val_err = validate_parameters(params, schema)
        if val_err is not None:
            return {"ok": False, "error": f"Invalid parameters for {name}: {val_err}"}
        cap = min(int(raw_req), int(self._state.budget.remaining))
        if self._options.max_evals_per_method_call is not None:
            cap = min(cap, int(self._options.max_evals_per_method_call))
        resolved_params = resolve_parameters_from_manual(manuals[name], params)
        campaign_id = self._method_book.campaigns + 1
        ctx = MethodContext(
            dimension=int(self._state.dimension),
            rhoend=float(self._options.rhoend),
            initial_radius=float(self._state.initial_radius),
            max_step_multiplier=float(self._options.max_step_multiplier),
            rng=np.random.default_rng(
                np.random.SeedSequence(entropy=self._options.seed, spawn_key=(campaign_id, 6))
            ),
            analysis_helpers=bool(self._options.analysis_helpers),
            analysis_block_scipy=bool(self._options.analysis_block_scipy),
        )
        snapshot = self._make_snapshot_locked()
        try:
            method = build_method(name, resolved_params, ctx)
            method.start(snapshot, self._method_book)
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

        self._method_book.next_campaign_id()
        best_before = self._state.history.best_or_none()
        f_before = float(best_before.value) if best_before is not None else math.inf
        nfev_before = int(self._state.budget.nfev)
        spent = 0
        idle = 0
        stop: MethodStop | None = None
        step_idx = 0
        trace = self._trace or TraceWriter(self._options.run_path(), self._state.run_id, config=self._options.resolved_trace())

        while spent < cap and self._check_admission_locked() is None:
            if idle >= 3:
                stop = MethodStop("no_progress", {"idle_steps": idle})
                break
            snap = self._make_snapshot_locked()
            try:
                step = method.next(snap)
            except Exception as exc:
                stop = MethodStop("method_error", {"error": f"{type(exc).__name__}: {exc}"})
                break
            if isinstance(step, MethodStop):
                stop = step
                break
            try:
                points = _validate_batch(tuple(step.points), self._state, self._options, 1)
            except Exception as exc:
                stop = MethodStop("kernel_rejected_point", {"error": f"{type(exc).__name__}: {exc}"})
                break
            step_idx += 1
            self._state.decision_id += 1
            action = Action(
                tool=name,
                parameters={**resolved_params, "step": step.label},
                rationale="hybrid-campaign",
                purpose="exploit",
            )
            resolved = ResolvedDecision(
                decided_by="workspace-hybrid",
                fallback_kind=None,
                action=action,
                points=points,
                annotations=dict(step.note),
                errors=(),
                resolved_parameters=dict(resolved_params),
                kernel_prediction=step.predicted_reduction,
                kernel_model_certified=bool(step.model_certified),
                radius_rule=step.radius_rule,
                campaign={"id": campaign_id, "kind": name, "step": step_idx, "label": step.label},
            )
            applied = apply_resolved_decision(
                state=self._state,
                snapshot=snap,
                resolved=resolved,
                transaction=self._transaction,
                budget=self._state.budget,
                counters=self._counters,
                trust_region=self._trust_region,
                radius_policy=self._radius_policy,
                decision_memory=self._decision_memory,
                trace=trace,
                options=self._options,
                deadline=self._deadline,
                remeasure_nonfinite=False,
            )
            fresh = len(applied.produced_eval_ids)
            spent += fresh
            idle = idle + 1 if fresh == 0 else 0
            self._campaign_evals += fresh
            method.observe(step, applied, self._make_snapshot_locked())
            if applied.ftarget_hit:
                self._status = 0
                break
            if self._state.invalid_evaluations >= self._options.invalid_limit():
                self._status = 4
                break
            if self._state.budget.exhausted:
                self._status = 1
                break

        if stop is None:
            stop = MethodStop("evaluation_cap" if spent >= cap else "episode_terminated", {"cap": cap})
        method.ended_by = stop.reason
        method.finish(self._method_book, self._make_snapshot_locked())

        self._campaign_calls += 1
        best_after = self._state.history.best_or_none()
        f_after = float(best_after.value) if best_after is not None else math.inf
        return {
            "ok": True,
            "campaign": name,
            "evaluations_spent": int(self._state.budget.nfev) - nfev_before,
            "f_before": f_before if math.isfinite(f_before) else None,
            "f_after": f_after if math.isfinite(f_after) else None,
            "improved": bool(f_after < f_before),
            "stop_reason": stop.reason,
            "nfev": int(self._state.budget.nfev),
            "remaining": int(self._state.budget.remaining),
            "status": self._status,
        }
