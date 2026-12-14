"""The deterministic autopilot: a kernel-owned strategist with no model.

``AutopilotRunner`` runs over the same task environment, gateway and method
tools the language-model agent uses, so an agent run and an autopilot run
differ only in who decides the strategy. Its policy is the textbook default
(labelled ``textbook`` in run reports): trust-region slices of 2n+1
evaluations with the textbook kernel defaults (initial radius 1.0, 2n+1
interpolation points, stall limit 2n+1); a reset at the initial radius after
a floor, a stall, or two method calls in a row that spent nothing; and
``finalize`` after six such calls in a row. It uses no other method tool, no
catalog action and no ``run_analysis``. :class:`FallbackRunner` makes it the
agent's fallback.

It reads only what the gateway serves and spends only through the method
tools, so every step it takes is recorded exactly like an agent's. Once the
read allowance is spent it keeps acting on what the acting calls report.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

RUNNER_CONTRACT = "nexteval.task-agent/2"
#: The policy label written into run reports.
POLICY_LABEL = "textbook"


def fresh_evaluations(result: Mapping[str, Any]) -> int:
    """Fresh objective calls a gateway result reports.

    Campaign results carry ``evaluations`` as a COUNT of fresh calls;
    ``execute_action`` results carry the LIST of per-point evaluation
    records, where cache hits spent nothing. ``int(list)`` would crash the
    run when a run with invalid evaluations escalates to a scale_restart,
    and counting cached points as progress would let the end-game loop spin
    on cache hits instead of escalating.
    """

    if not result.get("ok"):
        return 0
    raw = result.get("evaluations")
    if isinstance(raw, (list, tuple)):
        return sum(1 for item in raw
                   if isinstance(item, Mapping) and not item.get("cache_hit"))
    return int(raw or 0)


@dataclass
class AutopilotState:
    """What the autopilot remembers between its decisions. Kernel-owned and
    never served to an agent."""

    restarts: int = 0
    campaigns: int = 0
    zero_progress: int = 0
    #: Always 0 under the textbook policy; kept as the ``escalations`` report field.
    escalation: int = 0
    stop_history: list[str] = field(default_factory=list)
    #: What the last acting call reported about the budget and the
    #: incumbent: enough to keep acting once reads are refused.
    acted: dict[str, Any] = field(default_factory=dict)
    reads_refused: bool = False


class AutopilotRunner:
    def __init__(self, *, slice_evaluations: int | None = None) -> None:
        self._slice = slice_evaluations

    @staticmethod
    def policy() -> str:
        """The policy label of this autopilot's run reports: ``textbook``."""

        return POLICY_LABEL

    def describe(self) -> dict[str, Any]:
        return {
            "class": type(self).__name__,
            "harness_id": "nexteval-autopilot",
            "harness_version": "2",
            "contract": RUNNER_CONTRACT,
            "deterministic": True,
            "slice_evaluations": self._slice,
            "turn_boundaries": "declared",
        }

    def new_state(self, task: Mapping[str, Any]) -> AutopilotState:
        """A fresh state for ``task``."""

        return AutopilotState()

    def run(self, task: Mapping[str, Any], gateway: Any) -> dict[str, Any]:
        state = self.new_state(task)
        self.drive(task, gateway, state)
        return self.report(task, state)

    def report(self, task: Mapping[str, Any], state: AutopilotState) -> dict[str, Any]:
        return {"contract": RUNNER_CONTRACT, "campaigns": state.campaigns,
                "restarts": state.restarts, "escalations": state.escalation,
                "stops": state.stop_history[-24:], "policy": POLICY_LABEL}

    @staticmethod
    def _record(state: AutopilotState, result: Mapping[str, Any]) -> None:
        if result.get("ok") and result.get("remaining_objective_evaluations") is not None:
            state.acted["remaining"] = int(result["remaining_objective_evaluations"])
            best = result.get("f_best_after", result.get("f_best"))
            if best is not None:
                state.acted["f_best"] = float(best)

    def _spend(self, state: AutopilotState, gateway: Any, name: str,
               arguments: dict[str, Any]) -> dict[str, Any]:
        gateway.begin_turn()
        result = gateway.call(name, arguments)
        state.campaigns += 1
        spent = fresh_evaluations(result)
        state.zero_progress = 0 if spent > 0 else state.zero_progress + 1
        state.stop_history.append(
            str(result.get("stop_reason")) if result.get("ok") else f"{name}:error"
        )
        self._record(state, result)
        return result

    def drive(self, task: Mapping[str, Any], gateway: Any, state: AutopilotState) -> None:
        """Decide and act until the gateway is done or nothing can spend.

        Ends by calling ``finalize`` only when six method calls in a row spent
        nothing.
        """

        dimension = int(task["dimension"])
        slice_size = self._slice or (2 * dimension + 1)
        s = state

        def spend(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
            return self._spend(s, gateway, name, arguments)

        while not gateway.done:
            if not s.reads_refused:
                situation = gateway.call("get_situation", {})
                if situation.get("terminated"):
                    break
                # The read budget is a task-environment limit on what may be
                # READ; acting stays available. A runner that made many short
                # method calls exhausted it and returned with budget left.
                s.reads_refused = not situation.get("ok")
                if s.reads_refused and "remaining" not in s.acted:
                    break
            if s.reads_refused:
                data = {"budget": {"remaining": s.acted["remaining"]},
                        "incumbent": {"f_best": s.acted.get("f_best", float("inf"))}}
            else:
                data = situation["data"]
            remaining = int(data["budget"]["remaining"])
            if remaining <= 0:
                break
            data["incumbent"]["f_best"]  # read like every situation report
            last_stop = s.stop_history[-1] if s.stop_history else None
            if s.zero_progress >= 6:
                gateway.call("finalize", {"reason": "autopilot: no campaign can spend "
                                                    "the remaining budget"})
                break
            if s.zero_progress >= 2:
                s.restarts += 1
                result = spend("run_trust_region", {
                    "max_evaluations": min(slice_size, remaining), "continuation": "reset",
                    "radius_factor": 1.0, "radius_reference": "initial_radius",
                    "rationale": "autopilot (textbook): rebuild the region at the initial radius"})
                if result.get("terminated"):
                    break
                continue
            # A floor is method-local: the trust region's own rho floor
            # (resolution_floor) or the kernel radius reaching rhoend
            # (radius_floor). Neither ends the task; the autopilot resets the
            # region at the initial radius instead of the episode stopping
            # under it with budget unspent.
            if last_stop in ("resolution_floor", "stalled", "radius_floor") and remaining > 2:
                s.restarts += 1
                result = spend("run_trust_region", {
                    "max_evaluations": min(slice_size, remaining), "continuation": "reset",
                    "radius_factor": 1.0,
                    "radius_reference": "initial_radius",
                    "rationale": "autopilot: rebuild the region at the initial scale after a stall"})
                if result.get("terminated"):
                    break
                continue
            result = spend("run_trust_region", {
                "max_evaluations": min(slice_size, remaining), "continuation": "auto",
                "rationale": "autopilot: trust-region slice"})
            if result.get("terminated"):
                break
            if not result.get("ok"):
                # A precondition failure here means nothing can run: stop.
                break


#: Every gateway call the autopilot policy makes, with the arguments
#: it may pass. The agent's task surface must offer each of these tools with
#: these arguments (``tests/test_toolset.py`` checks the declared schemas and
#: the calls an actual run makes).
TEXTBOOK_ACTIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("get_situation", ()),
    ("run_trust_region", ("max_evaluations", "continuation", "rationale")),
    ("run_trust_region", ("max_evaluations", "continuation", "radius_factor", "radius_reference",
                          "rationale")),
    ("finalize", ("reason",)),
)

#: Seconds of the run's wall-clock limit kept back from an agent session so
#: the fallback autopilot can spend what the agent left. The
#: environment checks the wall limit at every gateway call; a session that
#: used all of it would leave the fallback nothing.
FALLBACK_RESERVE_S = 90.0


class FallbackRunner:
    """An agent runner whose run the autopilot completes when the agent fails.

    The autopilot is the fallback of the agent mode. When the agent session raises,
    reports an error or a timeout, or returns without the task having ended
    (no finalize and budget left), the remaining budget goes to
    ``AutopilotRunner.drive`` from the current shared ledger state, in the
    same episode. A finalize the agent chose, or a hard limit the environment
    enforced, ends the task and the fallback does not run. The report keeps
    the agent's own report and adds ``fallback``: whether it ran, why, the
    number of evaluations recorded when it started (the index of its first
    evaluation is that number plus one) and what it spent.

    The agent session's deadline is shortened by ``reserve_s`` (when the
    agent runner has a ``timeout_s`` attribute and the task states a wall
    budget) so the fallback has wall time left; nothing the model sees
    changes.
    """

    def __init__(self, agent: Any, *, autopilot: AutopilotRunner | None = None,
                 reserve_s: float = FALLBACK_RESERVE_S) -> None:
        self.wrapped_runner = agent
        self.autopilot = autopilot or AutopilotRunner()
        self.reserve_s = float(reserve_s)

    def __getattr__(self, name: str) -> Any:
        if name == "wrapped_runner":
            raise AttributeError(name)
        return getattr(self.wrapped_runner, name)

    def describe(self) -> dict[str, Any]:
        return {**self.wrapped_runner.describe(),
                "fallback": {"runner": self.autopilot.describe(), "reserve_s": self.reserve_s}}

    def _shorten_session(self, task: Mapping[str, Any]) -> None:
        budgets = task.get("budgets") or {}
        remaining = budgets.get("wall_time_remaining_s", budgets.get("wall_time_limit_s"))
        if remaining is None or not hasattr(self.wrapped_runner, "timeout_s"):
            return
        limit = max(1.0, float(remaining) - self.reserve_s)
        current = self.wrapped_runner.timeout_s
        self.wrapped_runner.timeout_s = limit if current is None else min(float(current), limit)

    @staticmethod
    def _reason(report: Any, error: str | None) -> str:
        if error is not None:
            return "agent-exception"
        if not isinstance(report, Mapping):
            return "agent-no-report"
        stop = str(report.get("stop", report.get("stopped")) or "none")
        return f"agent-stop:{stop}"

    def run(self, task: Mapping[str, Any], gateway: Any) -> dict[str, Any]:
        self._shorten_session(task)
        report: Any = None
        error: str | None = None
        try:
            report = self.wrapped_runner.run(task, gateway)
        except Exception as exc:  # the solver keeps running on the autopilot
            error = f"{type(exc).__name__}: {exc}"
        merged: dict[str, Any] = dict(report) if isinstance(report, Mapping) else {}
        if error is not None:
            merged.setdefault("stop", "harness-error")
            merged["runtime_error"] = merged.get("runtime_error") or error
        fallback: dict[str, Any] = {"used": False}
        if not gateway.done:
            from .episode import evaluations_used

            used = evaluations_used(gateway)
            maxfev = int((task.get("budgets") or {}).get("maxfev") or 0)
            # A fresh state, as AutopilotRunner.run starts with; the remaining
            # count only matters when the agent already spent the read allowance.
            state = self.autopilot.new_state(task)
            state.acted["remaining"] = max(0, maxfev - used)
            fallback = {"used": True, "reason": self._reason(report, error),
                        "evaluations_before": used, "policy": self.autopilot.policy()}
            self.autopilot.drive(task, gateway, state)
            fallback.update(campaigns=state.campaigns, restarts=state.restarts,
                            evaluations=evaluations_used(gateway) - used,
                            stops=state.stop_history[-12:])
        merged["fallback"] = fallback
        return merged
