"""Shared task-session lifecycle contract for whole-task harnesses.

``nexteval.task-session/1`` names the behaviour every task harness that keeps
a model conversation open for a whole solve must share, so that results from
different vendors are comparable at the lifecycle level even though their
SDK mechanics differ:

- one logical session per solve; a bounded corrective follow-up stays on it;
- a turn that ends without a tool call while the task is still open is an
  *idle reply*, corrected with :data:`IDLE_CORRECTION_TEXT` on the same
  session up to a bounded number of times per idle streak, then reported as
  :data:`IDLE_STOP` (a harness error, never a synthesized ``finalize``);
- every model reply declares its turn boundary exactly once, keyed by the
  runtime's reply id, so the environment can hold sampling to one action
  per turn regardless of event scheduling;
- a redelivered tool call (same runtime call id, for example after a lost
  response) is served from the recorded result and never re-executed; equal
  parameters under a new id are a new call;
- one solve-wide wall deadline, derived from the task's remaining budget.

The helpers are pure bookkeeping. Nothing here imports the engine, a
provider SDK or a tool; the harness keeps its own transport and the kernel
keeps the ledger, the incumbent and the method state.
"""
from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from typing import Any

TASK_SESSION_CONTRACT = "nexteval.task-session/1"
IDLE_REPLY_POLICY = "same-session-correction/1"
#: Sent, on the same session, after a reply that ended the turn without a
#: tool call while the task was still open. It names the options, not a
#: method, and is identical for every harness that speaks the contract.
IDLE_CORRECTION_TEXT = (
    "Continue by calling a tool: read what you need, a sampling-action tool "
    "to spend evaluations, or finalize."
)
#: The runner stop label once the correction bound is exhausted. The kernel
#: classifies it as an error (status 9), never as an agent finalize.
IDLE_STOP = "model-no-tool-progress"


class IdleCorrectionPolicy:
    """Bounded correction of turn ends without a tool call while the task is open.

    Call :meth:`turn_ended` when the model ended a turn (or a reply arrived)
    without finalizing. ``progressed`` says whether that turn made at least
    one gateway call; a progressed turn starts a new idle streak. The answer
    is ``"correct"`` (send :data:`IDLE_CORRECTION_TEXT` on the same session
    and then call :meth:`corrected`) or ``"stop"`` (report :data:`IDLE_STOP`).
    ``corrections`` bounds corrections per streak; ``0`` is the strict policy
    that stops on the first idle reply. :meth:`reset` clears the streak when a
    reply carried tool calls.
    """

    def __init__(self, corrections: int = 1) -> None:
        if isinstance(corrections, bool) or not isinstance(corrections, int) or corrections < 0:
            raise ValueError("corrections must be a non-negative integer")
        self.corrections = corrections
        self.idle_replies = 0
        self.corrections_sent = 0
        self.streak = 0

    def reset(self) -> None:
        self.streak = 0

    def turn_ended(self, *, progressed: bool) -> str:
        self.streak = 1 if progressed else self.streak + 1
        self.idle_replies += 1
        return "stop" if self.streak > self.corrections else "correct"

    def corrected(self) -> None:
        self.corrections_sent += 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "idle_reply_policy": IDLE_REPLY_POLICY,
            "idle_corrections": self.corrections,
            "idle_replies": self.idle_replies,
            "corrections_sent": self.corrections_sent,
        }


def session_deadline_s(task: Mapping[str, Any], timeout_s: float | None) -> float | None:
    """The harness session deadline: ``min(timeout_s, remaining global budget)``.

    The remaining budget is ``task["budgets"]["wall_time_remaining_s"]``,
    what was left of ``wall_time_limit_s`` when the task was handed over;
    the initial evaluation has already consumed part of it. ``None`` means
    unbounded. A value of zero means nothing is left: open no session.
    """
    budgets = task.get("budgets") or {}
    remaining = budgets.get("wall_time_remaining_s", budgets.get("wall_time_limit_s"))
    limits = [float(value) for value in (timeout_s, remaining) if value is not None]
    return min(limits) if limits else None


class TurnBoundaries:
    """Declare each model reply's boundary exactly once, keyed by reply id.

    ``declare`` calls ``gateway.begin_turn()`` the first time an id is seen
    and returns whether it did. The same id seen again (a second tool call
    of the same reply, a redelivered event) declares nothing.
    """

    def __init__(self, gateway: Any) -> None:
        self._gateway = gateway
        self._seen: set[str] = set()
        self._current: str | None = None
        self.declared = 0

    def declare(self, turn_id: Any) -> bool:
        key = str(turn_id)
        if key in self._seen:
            if key != self._current:
                raise ValueError("Tool call arrived from an earlier model reply")
            return False
        self._gateway.begin_turn()
        self._seen.add(key)
        self._current = key
        self.declared += 1
        return True


class ExecutedCalls:
    """Gateway results by the runtime's call id, so a redelivery is never re-run.

    A lost response does not un-execute a sampling call: the evaluations were
    spent and are in the ledger. When the runtime asks again under the same
    id, :meth:`result` returns the recorded reply and :attr:`replays_served`
    counts it. Equal parameters under a different id are a distinct call and
    are not deduplicated. A missing id carries no replay identity and is
    never cached.
    """

    def __init__(self) -> None:
        self._results: dict[str, Any] = {}
        self._payloads: dict[str, str | None] = {}
        self.replays_served = 0

    @staticmethod
    def payload_key(name: str, arguments: Any) -> str:
        """Internal identity key, not validation or a provider wire payload.

        Preserve non-finite tokens so the gateway can reject them per call
        instead of aborting a solve while constructing the replay key.
        """
        return json.dumps([name, arguments], sort_keys=True, allow_nan=True)

    def check(self, call_id: Any, payload_key: str | None = None) -> None:
        if call_id is None or call_id == "":
            return
        key = str(call_id)
        if key in self._payloads and self._payloads[key] != payload_key:
            raise ValueError("A repeated tool call id changed its arguments or tool name")

    def executed(self, call_id: Any) -> bool:
        if call_id is None or call_id == "":
            return False
        return str(call_id) in self._results

    def record(self, call_id: Any, result: Any, *, payload_key: str | None = None) -> None:
        if call_id is None or call_id == "":
            return
        self.check(call_id, payload_key)
        key = str(call_id)
        if key in self._results:
            raise ValueError("A completed tool call cannot be recorded twice")
        self._payloads[key] = payload_key
        self._results[key] = copy.deepcopy(result)

    def result(self, call_id: Any, *, payload_key: str | None = None) -> Any:
        if call_id is None or call_id == "":
            raise KeyError("A tool call without an id has no replay record")
        self.check(call_id, payload_key)
        self.replays_served += 1
        return copy.deepcopy(self._results[str(call_id)])


def session_report(
    *,
    harness_id: str,
    harness_version: str,
    contract: str,
    task: Mapping[str, Any],
    tool_schema_sha256: str | None,
    session_timeout_s: float | None,
) -> dict[str, Any]:
    """The evidence fields every task-session harness reports, pre-filled.

    ``stop`` starts as ``harness-error`` so that an exception before any
    result is never read as a clean end. Harness-specific receipts (SDK and
    CLI versions, session ids, registration receipts, usage) are added by
    the harness; the shared keys keep the same names across vendors.
    """
    return {
        "stop": "harness-error",
        "lifecycle_contract": TASK_SESSION_CONTRACT,
        "harness_id": harness_id,
        "harness_version": harness_version,
        "contract": contract,
        "task_contract": task.get("contract"),
        "tool_schema_version": task.get("tool_schema_version"),
        "tool_schema_sha256": tool_schema_sha256,
        "session_timeout_s": session_timeout_s,
        "idle_reply_policy": IDLE_REPLY_POLICY,
        "actual_models": [],
        "queries": 0,
        "idle_replies": 0,
        "corrections_sent": 0,
        "turns_declared": 0,
        "gateway_calls": 0,
        "replays_served": 0,
        "gate_errors": 0,
    }
