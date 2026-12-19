"""Lightweight per-process facade invocation telemetry (zero FE, zero per-call IPC).

Records real agent invocations of public ``nexteval_runtime`` surfaces and
flushes cumulative integer counts once at Python interpreter exit into the
episode IPC directory (never relies on shell command substring matching).
"""
from __future__ import annotations

import atexit
import json
import os
import threading
import uuid
from pathlib import Path

_LOCK = threading.Lock()
_COUNTS: dict[str, int] = {}
_DEPTH = threading.local()
_REGISTERED = False
_SESSION_TAG = f"{os.getpid()}.{uuid.uuid4().hex[:8]}"


def _in_nested_call() -> bool:
    return bool(getattr(_DEPTH, "depth", 0) > 0)


def enter_internal() -> None:
    _DEPTH.depth = int(getattr(_DEPTH, "depth", 0)) + 1


def exit_internal() -> None:
    _DEPTH.depth = max(0, int(getattr(_DEPTH, "depth", 0)) - 1)


def record_call(name: str, *, skip_if_nested: bool = True) -> None:
    """Increment an agent-facing runtime call counter (ignoring internal nested calls)."""
    global _REGISTERED
    if skip_if_nested and _in_nested_call():
        return
    with _LOCK:
        _COUNTS[name] = _COUNTS.get(name, 0) + 1
        if not _REGISTERED:
            atexit.register(flush)
            _REGISTERED = True


def snapshot_counts() -> dict[str, int]:
    with _LOCK:
        return dict(_COUNTS)


def flush() -> None:
    """Write cumulative per-process counts atomically into the episode telemetry dir."""
    target_dir = os.environ.get("NEXTEVAL_TELEMETRY_DIR")
    if not target_dir:
        ep = os.environ.get("NEXTEVAL_SOCKET", "")
        if ep.startswith("fifo://"):
            target_dir = ep[len("fifo://") :]
        elif ep:
            target_dir = str(Path(ep).parent)
    if not target_dir:
        return
    with _LOCK:
        if not _COUNTS:
            return
        payload = {"pid": os.getpid(), "session_tag": _SESSION_TAG, "counts": dict(_COUNTS)}
    try:
        out_dir = Path(target_dir)
        if not out_dir.is_dir():
            return
        tmp = out_dir / f".telemetry.{_SESSION_TAG}.tmp"
        dst = out_dir / f"telemetry.{_SESSION_TAG}.json"
        tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        tmp.replace(dst)
    except OSError:
        pass


def aggregate_telemetry_dir(ipc_dir: str | Path) -> dict[str, int]:
    """Sum deduplicated per-process telemetry JSON files written during an episode."""
    totals: dict[str, int] = {}
    root = Path(ipc_dir)
    if not root.is_dir():
        return totals
    seen_tags: set[str] = set()
    for fp in sorted(root.glob("telemetry.*.json")):
        try:
            obj = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        tag = str(obj.get("session_tag") or fp.name)
        if tag in seen_tags:
            continue
        seen_tags.add(tag)
        for k, v in (obj.get("counts") or {}).items():
            if isinstance(v, int) and v > 0:
                totals[k] = totals.get(k, 0) + v
    return totals
