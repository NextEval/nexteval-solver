"""Kernel-owned read server: bounded zero-evaluation reads for a task episode.

The task environment constructs a :class:`DecisionSession` and dispatches
every read itself; runners never touch the stores directly. Reads and
analyses consume **zero objective evaluations** -- they are served from the
frozen snapshot, the bounded manual/knowledge stores, and the read-only
ledger view -- and are limited by a separate read-count and character
budget.

Budget classes (never pooled): objective evaluations (transaction-owned),
session reads (this module), model calls/tokens (``MeteredTextModel``).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

from .contracts import unknown_id_message

READ_KINDS = ("diagnostic", "manual", "knowledge", "history", "memory")


@dataclass(frozen=True)
class ReadOrAnalyze:
    """One zero-objective-cost session request: a diagnostic, a manual, a
    knowledge query, a ledger-history view (``recent`` / ``best`` /
    ``by_tool``), or an agent-memory op (``list`` / ``write`` / ``delete`` —
    the only kind that mutates, and only the agent's own bounded notebook)."""

    kind: str
    name: str = ""
    params: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "name": self.name, "params": dict(self.params)}


@dataclass(frozen=True)
class SessionReadRecord:
    """One read ATTEMPT — successful or not. Every attempt is metered and
    traced; nothing an agent tries can disappear or be free."""

    read_id: int
    session_turn_id: int
    source: str
    kind: str
    name: str
    ok: bool
    chars: int
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "read_id": self.read_id,
            "session_turn_id": self.session_turn_id,
            "source": self.source,
            "kind": self.kind,
            "name": self.name,
            "ok": self.ok,
            "chars": self.chars,
            "error": self.error,
        }


@dataclass(frozen=True)
class SessionBudget:
    max_reads: int = 8
    max_chars: int = 16000

    def to_dict(self) -> dict[str, Any]:
        return {"max_reads": self.max_reads, "max_chars": self.max_chars}


class DecisionSession:
    """Kernel-owned read server.

    Every served read is charged (count + serialized chars), logged as
    ``(session_turn_id, kind, name)`` for the separate ``tool_read`` trace
    stream, and answered with a structured result::

        {"read_id": n, "ok": bool, "data": ... | "error": str}

    Budget exhaustion and bad requests are structured errors, never
    exceptions, so a model-driven runner can see and react to them.
    """

    def __init__(
        self,
        *,
        observe: Callable[[str], Mapping[str, Any]],
        observation_tools: tuple[str, ...],
        manuals: Any,
        knowledge: Any,
        history_view: Any,
        budget: SessionBudget,
        source: str = "policy",
        memory: Any = None,
        decision_id: int = 0,
    ) -> None:
        self._observe = observe
        self._observation_tools = observation_tools
        self._manuals = manuals
        self._knowledge = knowledge
        self._history = history_view
        self._budget = budget
        self._source = source
        self._memory = memory
        self._decision_id = int(decision_id)
        self._attempts = 0
        self._chars_used = 0
        self._turn = 1
        self._log: list[SessionReadRecord] = []
        #: (kind, name) charges actually made in the underlying kernel stores
        #: by SUCCESSFUL reads — used to deduplicate the read lists
        #: when emitting trace events (knowledge charges are per card id).
        self._store_charges: list[tuple[str, str]] = []

    # ------------------------------------------------------------ accounting
    @property
    def budget(self) -> SessionBudget:
        return self._budget

    @property
    def reads_used(self) -> int:
        """Read ATTEMPTS used (failed/rejected attempts count too)."""

        return self._attempts

    @property
    def chars_used(self) -> int:
        return self._chars_used

    @property
    def log(self) -> tuple[SessionReadRecord, ...]:
        return tuple(self._log)

    @property
    def store_charges(self) -> tuple[tuple[str, str], ...]:
        return tuple(self._store_charges)

    def begin_turn(self, turn: int) -> None:
        """Model-backed wrappers stamp their provider-call turn here."""

        self._turn = max(1, int(turn))

    def set_observation_tools(self, names: tuple[str, ...]) -> None:
        """Episode-scoped callers refresh the servable diagnostics after each
        action (a new snapshot may expose the same names, but the session is
        constructed once, before any snapshot exists)."""

        self._observation_tools = tuple(names)

    def begin_decision(self, decision_id: int) -> None:
        """Episode-scoped callers advance the decision stamp between actions.

        Per-decision sessions never need this (the id is fixed at
        construction); the task-agent episode keeps ONE session for the whole
        run and stamps memory writes with the action they preceded.
        """

        self._decision_id = int(decision_id)

    def read_menu(self) -> dict[str, Any]:
        """What may be read, for rendering into a compact prompt."""

        menu: dict[str, Any] = {
            "diagnostic": list(self._observation_tools),
            "manual": list(self._manuals.ids()) if self._manuals is not None else [],
            "knowledge": "search(query)",
            "history": ["recent(k)", "best(k)", "by_tool(name, k)"],
            "budget": self._budget.to_dict(),
        }
        if self._memory is not None:
            menu["memory"] = {
                "ops": ["list", "write(text)", "delete(note_id)"],
                "budget": self._memory.budget.to_dict(),
                "entries": len(self._memory),
                "chars_used": self._memory.chars_used,
            }
        return menu

    # ------------------------------------------------------------ dispatch
    def serve(self, request: ReadOrAnalyze | Mapping[str, Any]) -> dict[str, Any]:
        """Every call is one metered ATTEMPT: invalid kinds, malformed
        params, tool failures, and budget rejections all consume the
        per-decision attempt budget and are logged — spamming failed reads
        is exactly as bounded as successful ones."""

        self._attempts += 1
        read_id = self._attempts
        kind = name = ""
        try:
            if isinstance(request, ReadOrAnalyze):
                kind, name, params = request.kind, request.name, dict(request.params)
            elif isinstance(request, Mapping):
                kind = str(request.get("kind", ""))
                name = str(request.get("name", ""))
                raw_params = request.get("params", {})
                if raw_params is None:
                    raw_params = {}
                if not isinstance(raw_params, Mapping):
                    return self._record_error(read_id, kind, name,
                                              "read params must be a mapping")
                params = dict(raw_params)
            else:
                return self._record_error(read_id, "", "",
                                          "read request must be a mapping")
            if self._attempts > self._budget.max_reads:
                return self._record_error(
                    read_id, kind, name,
                    f"read budget exhausted ({self._budget.max_reads} attempts "
                    "per decision; failed attempts count)")
            if kind not in READ_KINDS:
                return self._record_error(
                    read_id, kind, name,
                    f"unknown read kind {kind!r}; known: {READ_KINDS}")
            request = ReadOrAnalyze(kind=kind, name=name, params=params)
            try:
                data, charges = self._dispatch(request)
            except Exception as exc:
                return self._record_error(read_id, kind, name,
                                          f"{type(exc).__name__}: {exc}")
            # Trusted output boundary: served payloads are plain JSON —
            # nested proxies/tuples/numpy become dicts/lists/scalars; an
            # unserializable object is a bug surfaced as a structured read
            # error, never a silent Python repr.
            from nexteval.serialization import jsonable

            try:
                data = jsonable(data, strict=True)
            except TypeError as exc:
                return self._record_error(read_id, kind, name, str(exc))
            chars = len(json.dumps(data, ensure_ascii=False))
            if self._chars_used + chars > self._budget.max_chars:
                return self._record_error(
                    read_id, kind, name,
                    f"result of {chars} chars would exceed the char budget "
                    f"({self._chars_used}/{self._budget.max_chars} used)")
            self._chars_used += chars
            self._store_charges.extend(charges)
            self._log.append(SessionReadRecord(
                read_id=read_id, session_turn_id=self._turn, source=self._source,
                kind=kind, name=name, ok=True, chars=chars))
            return {"read_id": read_id, "ok": True, "kind": kind,
                    "name": name, "data": data}
        except Exception as exc:  # absolute backstop: still metered + logged
            return self._record_error(read_id, kind, name,
                                      f"{type(exc).__name__}: {exc}")

    def _record_error(self, read_id: int, kind: str, name: str,
                      message: str) -> dict[str, Any]:
        self._log.append(SessionReadRecord(
            read_id=read_id, session_turn_id=self._turn, source=self._source,
            kind=kind, name=name, ok=False, chars=0, error=message))
        return {"read_id": read_id, "ok": False, "error": message}

    def _dispatch(self, request: ReadOrAnalyze) -> tuple[Any, list[tuple[str, str]]]:
        if request.kind == "diagnostic":
            if request.name not in self._observation_tools:
                raise KeyError(
                    unknown_id_message(
                        "diagnostic", request.name, self._observation_tools
                    )
                )
            return dict(self._observe(request.name)), [("diagnostic", request.name)]
        if request.kind == "manual":
            if self._manuals is None:
                raise RuntimeError("no manual store for this run")
            # Membership is checked HERE, against the ids this run actually
            # exposes, so an unknown id is a structured read error naming the
            # valid set -- not a bare KeyError from deep in the catalog. The
            # attempt is still charged: nothing an agent tries is free.
            known = self._manuals.ids()
            if request.name not in known:
                raise KeyError(unknown_id_message("tool id", request.name, known))
            text = self._manuals.read(request.name,
                                      str(request.params.get("detail", "brief")))
            return text, [("manual", request.name)]
        if request.kind == "knowledge":
            cards = self._knowledge.search(
                str(request.params.get("query", request.name)),
                limit=int(request.params.get("limit", 1)),
            )
            return ([{"card_id": card.card_id, "text": card.text} for card in cards],
                    [("knowledge", card.card_id) for card in cards])
        if request.kind == "memory":
            return self._dispatch_memory(request), []
        # history: read-only ledger views, JSON-safe, never the live ledger
        name = request.name or "recent"
        k = max(1, min(int(request.params.get("k", 5)), 50))
        if name == "recent":
            records = self._history.recent(k)
        elif name == "best":
            records = sorted(
                (view for view in self._history.recent(10 ** 6) if view.valid),
                key=lambda view: view.value,
            )[:k]
        elif name == "by_tool":
            tool = str(request.params.get("tool", ""))
            records = [view for view in self._history.recent(10 ** 6)
                       if view.source_tool == tool][-k:]
        else:
            raise KeyError(f"unknown history view {name!r}")
        return [view.to_dict() for view in records], []

    def _dispatch_memory(self, request: ReadOrAnalyze) -> Any:
        """Agent memory: the one session kind that may MUTATE — and only the
        agent's own bounded notebook (see :mod:`nexteval.agent.memory`), never
        the ledger, budgets, or any kernel state. Ops share the session's
        attempt metering, so a failed write costs what a failed read costs."""

        if self._memory is None:
            raise RuntimeError("no agent memory store for this run")
        name = request.name or "list"
        if name == "list":
            return {
                "entries": self._memory.entries(),
                "chars_used": self._memory.chars_used,
                "budget": self._memory.budget.to_dict(),
            }
        if name == "write":
            return self._memory.write(
                request.params.get("text", ""), decision_id=self._decision_id
            )
        if name == "delete":
            return self._memory.delete(request.params.get("note_id"))
        raise KeyError(f"unknown memory op {name!r}; known: list, write, delete")

    def _error(self, message: str) -> dict[str, Any]:
        return {"read_id": None, "ok": False, "error": message}
