"""Persistent AF_UNIX & FIFO binary client for workspace agents (Solver 2.0).

Auto-detects ``fifo://<dir>`` (for strict seccomp sandboxes) vs AF_UNIX socket
paths, auto-reconnects across fork/PID changes, and retries with stable request
IDs for idempotent replay on the trusted host EvaluationService.
"""
from __future__ import annotations

import fcntl
import math
import os
import select
import socket
import struct
import threading
import uuid
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from nexteval.bridge.protocol import (
    EvalReply,
    FLAG_VALUE_VALID,
    HEADER_SIZE,
    HEADER_STRUCT,
    MAX_FRAME_BYTES,
    OP_CAMPAIGN,
    OP_ERROR,
    OP_EVAL,
    OP_FINALIZE,
    OP_HELLO,
    OP_HISTORY,
    OP_STATE,
    PROTOCOL_MAGIC,
    PROTOCOL_VERSION,
    RESPONSE_BIT,
    ProtocolError,
    RC_BUDGET_EXHAUSTED,
    RC_CACHE_HIT,
    RC_INVALID,
    RC_MALFORMED,
    RC_OK,
    RC_REPLAY_CONFLICT,
    RC_REVOKED,
    RC_TERMINATED,
    decode_json,
    encode_json,
    recv_frame,
    send_frame,
)


class BudgetExhausted(RuntimeError):
    """Raised when the workspace requests an evaluation after budget exhaustion."""


class EpisodeTerminated(RuntimeError):
    """Raised when the trusted host has ended or revoked the episode."""


def _read_exact_fd_timeout(fd: int, count: int, timeout_s: float) -> bytes:
    if count == 0:
        return b""
    buf = bytearray()
    while len(buf) < count:
        r, _, _ = select.select([fd], [], [], timeout_s)
        if not r:
            raise TimeoutError("Timed out waiting for host FIFO reply")
        chunk = os.read(fd, count - len(buf))
        if not chunk:
            raise EOFError("FIFO closed while reading reply")
        buf.extend(chunk)
    return bytes(buf)


def _write_all_fd(fd: int, data: bytes) -> None:
    view = memoryview(data)
    written = 0
    while written < len(data):
        n = os.write(fd, view[written:])
        if n <= 0:
            raise OSError("Short write to FIFO")
        written += n


class BridgeClient:
    """Thread-safe, fork-safe persistent AF_UNIX / FIFO client."""

    def __init__(self, endpoint: str, *, timeout_s: float = 120.0) -> None:
        self._endpoint = str(endpoint)
        self._is_fifo = self._endpoint.startswith("fifo://")
        self._fifo_dir = Path(self._endpoint[len("fifo://") :]) if self._is_fifo else None
        self._timeout_s = float(timeout_s)
        self._sock: socket.socket | None = None
        self._req_fd: int | None = None
        self._resp_fd: int | None = None
        self._resp_name: str | None = None
        self._resp_path: Path | None = None
        self._lock_fd: int | None = None
        self._pid: int = os.getpid()
        self._lock = threading.Lock()
        self._hello_cache: dict[str, Any] | None = None
        self._last_receipt: EvalReply | None = None

    def _close_locked(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        for attr in ("_req_fd", "_resp_fd", "_lock_fd"):
            fd = getattr(self, attr)
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
                setattr(self, attr, None)
        if self._resp_path is not None:
            try:
                if self._resp_path.exists():
                    self._resp_path.unlink()
            except OSError:
                pass
            self._resp_path = None
            self._resp_name = None

    def _connect_sock_locked(self) -> socket.socket:
        pid = os.getpid()
        if self._sock is not None and self._pid == pid:
            return self._sock
        self._close_locked()
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self._timeout_s)
        sock.connect(self._endpoint)
        self._sock = sock
        self._pid = pid
        return sock

    def _connect_fifo_locked(self) -> tuple[int, int, str, int]:
        pid = os.getpid()
        if self._req_fd is not None and self._resp_fd is not None and self._lock_fd is not None and self._pid == pid:
            assert self._resp_name is not None
            return self._req_fd, self._resp_fd, self._resp_name, self._lock_fd
        self._close_locked()
        assert self._fifo_dir is not None
        resp_name = f"resp.{pid}.{uuid.uuid4().hex[:8]}.fifo"
        resp_path = self._fifo_dir / resp_name
        os.mkfifo(resp_path, 0o600)
        resp_fd = os.open(str(resp_path), os.O_RDWR)
        req_fd = os.open(str(self._fifo_dir / "req.fifo"), os.O_WRONLY)
        lock_fd = os.open(str(self._fifo_dir / "ipc.lock"), os.O_RDWR | os.O_CREAT, 0o600)
        self._resp_name = resp_name
        self._resp_path = resp_path
        self._resp_fd = resp_fd
        self._req_fd = req_fd
        self._lock_fd = lock_fd
        self._pid = pid
        return req_fd, resp_fd, resp_name, lock_fd

    def close(self) -> None:
        with self._lock:
            self._close_locked()

    def _rpc(self, opcode: int, payload: bytes, *, retries: int = 1) -> tuple[int, bytes]:
        req_id = uuid.uuid4().bytes
        last_exc: Exception | None = None
        with self._lock:
            for attempt in range(retries + 1):
                try:
                    if self._is_fifo:
                        req_fd, resp_fd, resp_name, lock_fd = self._connect_fifo_locked()
                        name_bytes = resp_name.encode("utf-8")
                        header = HEADER_STRUCT.pack(
                            PROTOCOL_MAGIC, PROTOCOL_VERSION, opcode, 0, len(payload), req_id
                        )
                        packet = struct.pack("!H", len(name_bytes)) + name_bytes + header + payload
                        fcntl.flock(lock_fd, fcntl.LOCK_EX)
                        try:
                            _write_all_fd(req_fd, packet)
                        finally:
                            fcntl.flock(lock_fd, fcntl.LOCK_UN)
                        r_hdr = _read_exact_fd_timeout(resp_fd, HEADER_SIZE, self._timeout_s)
                        magic, ver, r_op, _fl, r_len, r_id = HEADER_STRUCT.unpack(r_hdr)
                        if magic != PROTOCOL_MAGIC or ver != PROTOCOL_VERSION or r_len > MAX_FRAME_BYTES:
                            raise ProtocolError("Malformed FIFO reply header")
                        r_pay = _read_exact_fd_timeout(resp_fd, r_len, self._timeout_s)
                        if r_op == (OP_ERROR | RESPONSE_BIT):
                            err = decode_json(r_pay).get("error", "bridge error")
                            raise ProtocolError(str(err))
                        if r_op != (opcode | RESPONSE_BIT) or r_id != req_id:
                            raise ProtocolError("Mismatched FIFO response header")
                        return r_op, r_pay
                    else:
                        sock = self._connect_sock_locked()
                        send_frame(sock, opcode, req_id, payload)
                        frame = recv_frame(sock)
                        if frame.opcode == (OP_ERROR | RESPONSE_BIT):
                            err = decode_json(frame.payload).get("error", "bridge error")
                            raise ProtocolError(str(err))
                        if frame.opcode != (opcode | RESPONSE_BIT) or frame.request_id != req_id:
                            raise ProtocolError("Mismatched bridge response header")
                        return frame.opcode, frame.payload
                except (EOFError, OSError, TimeoutError) as exc:
                    last_exc = exc
                    self._close_locked()
                    if attempt >= retries:
                        raise EpisodeTerminated(
                            f"Bridge connection closed: {type(exc).__name__}: {exc}"
                        ) from exc
        raise EpisodeTerminated(f"Bridge RPC failed: {last_exc}")

    def hello(self) -> dict[str, Any]:
        if self._hello_cache is None:
            _, raw = self._rpc(OP_HELLO, b"")
            self._hello_cache = decode_json(raw)
        return dict(self._hello_cache)

    @property
    def dimension(self) -> int:
        return int(self.hello()["dimension"])

    @property
    def x0(self) -> np.ndarray:
        arr = np.array(self.hello()["x0"], dtype=float)
        arr.flags.writeable = False
        return arr

    @property
    def maxfun(self) -> int:
        return int(self.hello()["maxfev"])

    @property
    def last_receipt(self) -> EvalReply | None:
        return self._last_receipt

    def state(self) -> dict[str, Any]:
        _, raw = self._rpc(OP_STATE, b"")
        return decode_json(raw)

    def history_page(self, *, after_eval_id: int = 0, limit: int = 2048) -> dict[str, Any]:
        _, raw = self._rpc(
            OP_HISTORY,
            encode_json({"after_eval_id": int(after_eval_id), "limit": int(limit)}),
        )
        return decode_json(raw)

    def evaluate_point(self, x: Any) -> float:
        arr = np.asarray(x, dtype="<f8")
        n = self.dimension
        if arr.ndim != 1 or arr.shape[0] != n:
            raise ValueError(f"Expected 1-D vector of length {n}, got shape {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Candidate point must contain only finite numbers")
        payload = np.ascontiguousarray(arr, dtype="<f8").tobytes()
        _, raw = self._rpc(OP_EVAL, payload, retries=1)
        reply = EvalReply.unpack(raw)
        self._last_receipt = reply
        if reply.result_code in (RC_OK, RC_CACHE_HIT):
            return float(reply.value) if (reply.flags & FLAG_VALUE_VALID) else math.nan
        if reply.result_code == RC_INVALID:
            return math.nan
        if reply.result_code == RC_BUDGET_EXHAUSTED:
            raise BudgetExhausted(
                f"Objective evaluation budget exhausted ({reply.nfev}/{self.maxfun})"
            )
        if reply.result_code in (RC_TERMINATED, RC_REVOKED):
            raise EpisodeTerminated(
                f"Episode ended (code={reply.result_code}, status={reply.terminal_status})"
            )
        if reply.result_code == RC_MALFORMED:
            raise ValueError("Malformed evaluation point rejected by kernel")
        if reply.result_code == RC_REPLAY_CONFLICT:
            raise ProtocolError("Conflicting replay request ID")
        raise ProtocolError(f"Unknown bridge result code {reply.result_code}")

    def run_campaign(self, name: str, parameters: Mapping[str, Any] | None = None) -> dict[str, Any]:
        _, raw = self._rpc(
            OP_CAMPAIGN,
            encode_json({"name": str(name), "parameters": dict(parameters or {})}),
            retries=0,
        )
        return decode_json(raw)

    def finalize(self, reason: str = "") -> dict[str, Any]:
        _, raw = self._rpc(OP_FINALIZE, encode_json({"reason": str(reason)}), retries=0)
        return decode_json(raw)
