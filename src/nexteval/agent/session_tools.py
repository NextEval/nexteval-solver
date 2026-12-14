"""Read and memory tools: one specification, every derived artifact.

This module is the single source of truth for the zero-evaluation read and
memory tools of a task episode (``read_diagnostic``, ``read_manual``,
``search_knowledge``, ``read_history``, ``read_memory``, ``memory_write``,
``memory_delete``). From each :class:`SessionToolManual` are derived, with no
second copy anywhere, the wire :class:`~nexteval.agent.contracts.ToolSpec`
and the mapping from an emitted tool call to the kernel-served read request
(``session_request_for``) -- the model never dispatches anything itself.

Budget classes are stated per tool and are machine-readable
(``budget_class``): a ``session-read`` tool consumes one read attempt
(success or failure) plus result characters; a ``session-memory`` tool
consumes the same attempt budget and mutates only the agent's bounded
notebook. No read or memory tool ever consumes objective evaluations.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from .contracts import ModelToolCall, ToolSpec

BUDGET_CLASSES = ("session-read", "session-memory")


@dataclass(frozen=True)
class SessionToolManual:
    tool_id: str
    category: str  # "observation-read" | "reference-read" | "memory"
    budget_class: str  # one of BUDGET_CLASSES
    summary: str
    input_schema: Mapping[str, Any]
    output: str
    failure_modes: tuple[str, ...]
    example: Mapping[str, Any]

    def tool_spec(self) -> ToolSpec:
        return ToolSpec(
            name=self.tool_id,
            description=self.summary,
            input_schema=dict(self.input_schema),
        )


def _obj(properties: Mapping[str, Any], required: tuple[str, ...] = ()) -> dict[str, Any]:
    schema: dict[str, Any] = {
        "type": "object",
        "properties": dict(properties),
        "additionalProperties": False,
    }
    if required:
        schema["required"] = list(required)
    return schema


READ_DIAGNOSTIC = SessionToolManual(
    tool_id="read_diagnostic",
    category="observation-read",
    budget_class="session-read",
    summary=(
        "Read one named solver diagnostic (progress, local_model, geometry, "
        "trust_region, decision_log, ...) computed from the frozen snapshot. "
        "Costs zero objective evaluations; charged one session read attempt."
    ),
    input_schema=_obj(
        {"name": {"type": "string", "description": "diagnostic name; an unknown name is answered with the valid names"}},
        required=("name",),
    ),
    output="the diagnostic's JSON payload, as documented in the tool catalog",
    failure_modes=(
        "unknown diagnostic name — the attempt is still charged",
        "result would exceed the session character budget — charged, not served",
    ),
    example={"name": "local_model"},
)

READ_MANUAL = SessionToolManual(
    tool_id="read_manual",
    category="reference-read",
    budget_class="session-read",
    summary=(
        "Read the manual of one proposal tool at brief or full detail. Brief "
        "carries every parameter with bounds and defaults — enough to emit a "
        "valid action."
    ),
    input_schema=_obj(
        {
            "tool_id": {
                "type": "string",
                "description": (
                    "catalog id of the proposal tool, e.g. 'model_step' -- NOT "
                    "the prefixed action-tool name 'act_model_step'"
                ),
            },
            "detail": {
                "type": "string",
                "enum": ["brief", "full"],
                "default": "brief",
                "description": (
                    "'brief' carries every parameter with bounds and defaults "
                    "and is enough to emit a valid action; 'full' adds "
                    "rationale, caveats and citations"
                ),
            },
        },
        required=("tool_id",),
    ),
    output="the manual text at the requested detail",
    failure_modes=(
        "unknown tool id, or the run's bounded manual store is exhausted — charged",
    ),
    example={"tool_id": "model_step", "detail": "brief"},
)

SEARCH_KNOWLEDGE = SessionToolManual(
    tool_id="search_knowledge",
    category="reference-read",
    budget_class="session-read",
    summary=(
        "Search the bounded expert-knowledge cards. Returns up to `limit` "
        "cards with their ids and text."
    ),
    input_schema=_obj(
        {
            "query": {
                "type": "string",
                "description": (
                    "free-text search over the expert-knowledge cards; "
                    "matched against card text, not a card id"
                ),
            },
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": 3,
                "default": 1,
                "description": "maximum number of cards to return (1-3)",
            },
        },
        required=("query",),
    ),
    output="a list of {card_id, text}",
    failure_modes=("knowledge store exhausted for this decision — charged",),
    example={"query": "geometry repair rank deficient", "limit": 1},
)

READ_HISTORY = SessionToolManual(
    tool_id="read_history",
    category="observation-read",
    budget_class="session-read",
    summary=(
        "Read a bounded, read-only view of the evaluation ledger: the k most "
        "recent records, the k best valid records, or the records a named "
        "tool produced. Never the live ledger; records cannot be altered."
    ),
    input_schema=_obj(
        {
            "view": {
                "type": "string",
                "enum": ["recent", "best", "by_tool"],
                "description": (
                    "'recent' = last k records in ledger order; 'best' = k "
                    "lowest-valued VALID records; 'by_tool' = records the "
                    "named source tool produced"
                ),
            },
            "k": {
                "type": "integer",
                "minimum": 1,
                "maximum": 50,
                "default": 5,
                "description": "how many records to return (clamped to 1-50)",
            },
            "tool": {
                "type": "string",
                "description": "source tool name; required for view=by_tool",
            },
        },
        required=("view",),
    ),
    output="a list of evaluation records (eval_id, x, value, valid, source_tool)",
    failure_modes=("unknown view; missing tool for by_tool — charged",),
    example={"view": "best", "k": 3},
)

READ_MEMORY = SessionToolManual(
    tool_id="read_memory",
    category="memory",
    budget_class="session-read",
    summary=(
        "List your own memory notes (persisted across decisions of this run), "
        "with the memory budget and usage."
    ),
    input_schema=_obj({}),
    output="{entries: [{note_id, decision_id, text}], chars_used, budget}",
    failure_modes=("no memory store configured for this run — charged",),
    example={},
)

MEMORY_WRITE = SessionToolManual(
    tool_id="memory_write",
    category="memory",
    budget_class="session-memory",
    summary=(
        "Append one bounded planning note to your memory. Notes persist "
        "across decisions and are visible only to you and the audit trail — "
        "the solver never reads them. Rejected (never truncated) when a "
        "budget would be exceeded."
    ),
    input_schema=_obj(
        {"text": {"type": "string", "description": "the note; per-entry char cap applies"}},
        required=("text",),
    ),
    output="the stored note: {note_id, decision_id, text}",
    failure_modes=(
        "empty text; per-entry, total-char, or entry-count budget exceeded — "
        "charged, nothing stored",
    ),
    example={"text": "quadratic model over-promised twice near x_best; poll before trusting it again"},
)

MEMORY_DELETE = SessionToolManual(
    tool_id="memory_delete",
    category="memory",
    budget_class="session-memory",
    summary="Delete one of your memory notes by note_id, freeing its budget.",
    input_schema=_obj(
        {
            "note_id": {
                "type": "integer",
                "minimum": 1,
                "description": (
                    "id of a note returned by read_memory; deleting frees its "
                    "share of the memory budget"
                ),
            }
        },
        required=("note_id",),
    ),
    output="{deleted: note_id}",
    failure_modes=("unknown note_id — charged, nothing deleted",),
    example={"note_id": 2},
)

#: How a single-step action treats a non-finite value, stated once for every
#: surface that executes one (execute_action, act_<tool>).
NONFINITE_REMEASURE_RULE = (
    "A non-finite value (NaN, +/-Inf) or an objective error can belong to the "
    "call rather than to the point, so the kernel measures such a point once "
    "more, at one more evaluation, before it concludes anything from it, and "
    "settles the action on the second measurement. Only a point's first "
    "measurement is re-measured, and only while the run's re-measurements "
    "have not shown failures to be persistent more often than transient; "
    "both calls are recorded and every failed call counts toward the "
    "invalid-evaluation limit."
)

SESSION_TOOLS: tuple[SessionToolManual, ...] = (
    READ_DIAGNOSTIC,
    READ_MANUAL,
    SEARCH_KNOWLEDGE,
    READ_HISTORY,
    READ_MEMORY,
    MEMORY_WRITE,
    MEMORY_DELETE,
)


def session_request_for(call: ModelToolCall) -> dict[str, Any]:
    """The kernel-session request for a read or memory tool call.

    Unknown tool names map to a request with an unknown kind, so they flow
    through the standard structured error path rather than raising here.
    """

    name = call.name
    arguments = dict(call.arguments)
    if name == "read_diagnostic":
        return {"kind": "diagnostic", "name": str(arguments.get("name", ""))}
    if name == "read_manual":
        return {
            "kind": "manual",
            "name": str(arguments.get("tool_id", "")),
            "params": {"detail": str(arguments.get("detail", "brief"))},
        }
    if name == "search_knowledge":
        return {
            "kind": "knowledge",
            "name": "",
            "params": {
                "query": str(arguments.get("query", "")),
                "limit": arguments.get("limit", 1),
            },
        }
    if name == "read_history":
        params: dict[str, Any] = {"k": arguments.get("k", 5)}
        if "tool" in arguments:
            params["tool"] = arguments.get("tool")
        return {
            "kind": "history",
            "name": str(arguments.get("view", "recent")),
            "params": params,
        }
    if name == "read_memory":
        return {"kind": "memory", "name": "list"}
    if name == "memory_write":
        return {
            "kind": "memory",
            "name": "write",
            "params": {"text": arguments.get("text", "")},
        }
    if name == "memory_delete":
        return {
            "kind": "memory",
            "name": "delete",
            "params": {"note_id": arguments.get("note_id")},
        }
    return {"kind": f"unknown_tool:{name}", "name": name, "params": arguments}

