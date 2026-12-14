"""What a persistent agent conversation keeps when it can no longer keep it all.

``session_scope="solve"`` continues one conversation across decisions, and the
conversation has to be bounded somehow. The existing bound is a sliding
window: ``del self._exchanges[: -window]`` drops the oldest exchanges
outright. That is cheap and it is lossy in a way that matters here -- a
dropped exchange takes its evaluated points with it, so the agent can propose
a point it already paid for and no longer remembers.

This module offers the other bound: replace the dropped exchanges with a
compact digest that preserves **every** ``(tool, x, value)`` the agent
actually observed, and drops only the prose around them. Same ceiling on
retained turns, far less lost information.

Scope, deliberately narrow
--------------------------
Only ``session_scope="solve"`` has a cross-decision conversation at all. In
the default ``"decision"`` scope each decision is its own session of two
messages, so there is nothing here to compact -- a variant that tried to
compact that prompt could not fire, which is exactly what was measured before
this module existed.

Nothing in here reads the ledger. It reads the turns already sent to the
provider, which is the only thing a memory policy is entitled to see.
"""
from __future__ import annotations

import json
import re
from typing import Any, Iterable, Mapping, Sequence

__all__ = [
    "MEMORY_MODES",
    "digest_turns",
    "evaluation_records",
    "proposed_tools",
    "retain_exchanges",
]

#: ``window`` is the default everywhere.
MEMORY_MODES = ("window", "digest")

#: Candidate JSON objects mentioning an evaluation. Deliberately loose: the
#: span is then parsed with a real JSON decoder rather than picked apart by
#: the pattern. The environment's feedback record is {"eval_id", "value",
#: "valid", "source_tool"} and carries no coordinates at all -- the agent is
#: never shown them on this channel.
_RECORD_SPAN = re.compile(r"\{[^{}]*?\"eval_id\"[^{}]*?\}")
_ACKNOWLEDGEMENT = "Understood."

#: Marks a digest turn. A digest is stored as an ordinary exchange, so a long
#: run will eventually digest a digest -- which is why everything it carries is
#: written back in the SAME machine-readable shape it was read from. Losing
#: values on the second compaction would be the exact failure this avoids.
DIGEST_MARKER = "[earlier turns compacted; every evaluated point is listed]"
_ACTIONS_PREFIX = "actions: "


def _text_of(turn: Mapping[str, Any]) -> str:
    content = turn.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            part.get("text", "") if isinstance(part, Mapping) else str(part)
            for part in content
        )
    return ""


def evaluation_records(turns: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Every evaluation mentioned anywhere in these turns.

    Keeps whichever of ``value``, ``source_tool`` and ``x`` are present rather
    than requiring a fixed shape: the live feedback record has no ``x``, and a
    parser that demanded one matched nothing while looking like it worked.

    Deduplicated on ``eval_id``, because the same evaluation is echoed in the
    feedback of the decision that produced it and can reappear later; a digest
    that repeated it would grow with the thing it exists to shrink.
    """

    found: dict[int, dict[str, Any]] = {}
    for turn in turns:
        for span in _RECORD_SPAN.findall(_text_of(turn)):
            try:
                record = json.loads(span)
            except ValueError:
                continue
            if not isinstance(record, Mapping) or "eval_id" not in record:
                continue
            try:
                key = int(record["eval_id"])
            except (TypeError, ValueError):
                continue
            kept = {"eval_id": key}
            for field in ("x", "value", "source_tool"):
                if record.get(field) is not None:
                    kept[field] = record[field]
            found.setdefault(key, kept)
    return [found[key] for key in sorted(found)]


def proposed_tools(turns: Iterable[Mapping[str, Any]]) -> list[str]:
    """Tools the agent actually submitted, in order, from its own tool calls."""

    tools: list[str] = []
    for turn in turns:
        for call in turn.get("tool_calls") or ():
            if not isinstance(call, Mapping):
                continue
            arguments = call.get("arguments")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except ValueError:
                    arguments = {}
            if isinstance(arguments, Mapping) and arguments.get("tool"):
                tools.append(str(arguments["tool"]))
        # A digest turn has no tool calls; it restates them in text so that
        # digesting a digest keeps them.
        for line in _text_of(turn).splitlines():
            if line.startswith(_ACTIONS_PREFIX):
                try:
                    restated = json.loads(line[len(_ACTIONS_PREFIX):])
                except ValueError:
                    continue
                if isinstance(restated, list):
                    tools = [str(name) for name in restated] + tools
    return tools


def digest_turns(dropped: Sequence[Sequence[Mapping[str, Any]]]) -> list[dict[str, Any]]:
    """One well-formed user/assistant pair standing in for dropped exchanges.

    A pair rather than a lone user turn: the retained history may itself begin
    with a user turn, and two user turns in a row is a malformed conversation
    for some providers. The assistant half is a fixed acknowledgement and
    carries no content of its own.

    Returns ``[]`` when there is nothing worth saying, so the caller falls back
    to plain dropping rather than sending an empty preamble.
    """

    turns = [turn for exchange in dropped for turn in exchange]
    records = evaluation_records(turns)
    tools = proposed_tools(turns)
    if not records and not tools:
        return []

    lines = [DIGEST_MARKER]
    if tools:
        lines.append(_ACTIONS_PREFIX + json.dumps(tools))
    if records:
        lines.append("evaluations observed:")
        # Re-emitted as JSON in the SAME shape it was read from, so digesting
        # a digest is lossless.
        lines += ["  " + json.dumps(record) for record in records]
    return [
        {"role": "user", "content": "\n".join(lines)},
        {"role": "assistant", "content": _ACKNOWLEDGEMENT},
    ]


def retain_exchanges(
    exchanges: list[list[Mapping[str, Any]]], window: int, mode: str = "window"
) -> list[list[Mapping[str, Any]]]:
    """Bound a persistent conversation to ``window`` real exchanges.

    ``window``
        Drop everything older.
    ``digest``
        Same ceiling on retained exchanges, but the dropped ones are replaced
        by a single digest exchange that keeps every observed value.

    The list is rebuilt rather than mutated in place so a caller holding the
    old list is unaffected; the caller rebinds.
    """

    if mode not in MEMORY_MODES:
        raise ValueError(f"Unknown session memory mode {mode!r}; known: "
                         f"{', '.join(MEMORY_MODES)}")
    window = max(1, int(window))
    if len(exchanges) <= window:
        return list(exchanges)

    kept = list(exchanges[-window:])
    if mode == "window":
        return kept
    digest = digest_turns(exchanges[:-window])
    return ([digest] if digest else []) + kept
