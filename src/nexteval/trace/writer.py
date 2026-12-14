"""Versioned NextEval Solver Trace: manifest.json, events.jsonl, summary.json.

Every event line is ``{"schema": "nexteval.trace/2", "seq": n, "type": ...,
"payload": ...}`` with a monotonic per-run sequence number, flushed per line so
a truncated run still yields a valid prefix. Evaluation events are emitted in
ledger order by the kernel transaction, so the file preserves the exact
chronological evaluated ledger.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .config import TraceConfig

TRACE_SCHEMA = "nexteval.trace/2"
TRACE_ARTIFACT_KIND = "solver_trace"
TRACE_FILES = ("manifest.json", "events.jsonl", "summary.json")


def _jsonable(value: Any) -> Any:
    from nexteval.serialization import jsonable

    return jsonable(value)


class TraceWriter:
    def __init__(
        self,
        root: Path,
        run_id: str,
        *,
        enabled: bool | None = None,
        config: TraceConfig | None = None,
    ) -> None:
        if config is None:
            # Without a config, a bool selects the trajectory or off preset.
            config = TraceConfig.from_preset("trajectory" if enabled else "off")
        self.config = config
        self.enabled = config.persist
        self.path = root / run_id if self.enabled else None
        self._events_path = self.path / "events.jsonl" if self.path else None
        self._seq = 0
        if self.path:
            self.path.mkdir(parents=True, exist_ok=False)

    def write_manifest(self, manifest: dict[str, Any]) -> None:
        if not self.path:
            return
        payload = {
            **_jsonable(manifest),
            "schema": TRACE_SCHEMA,
            "artifact_kind": TRACE_ARTIFACT_KIND,
        }
        (self.path / "manifest.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    def event(self, event_type: str, payload: dict[str, Any]) -> None:
        if not self._events_path or not self.config.allows(event_type):
            return
        self._seq += 1
        item = {
            "schema": TRACE_SCHEMA,
            "artifact_kind": TRACE_ARTIFACT_KIND,
            "seq": self._seq,
            "type": event_type,
            "payload": _jsonable(payload),
        }
        with self._events_path.open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps(item, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                + "\n"
            )

    def finish(self, summary: dict[str, Any]) -> None:
        if not self.path:
            return
        payload = {
            **_jsonable(summary),
            "schema": TRACE_SCHEMA,
            "artifact_kind": TRACE_ARTIFACT_KIND,
        }
        (self.path / "summary.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
