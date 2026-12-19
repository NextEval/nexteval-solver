"""Filesystem FIFO transport for ``nexteval.eval/1`` (works inside strict seccomp sandboxes).

Linux ``workspace-write`` seccomp blocks ``socket.connect(AF_UNIX)`` while
allowing ordinary filesystem I/O inside the workspace. This transport speaks
the exact same binary ``nexteval.eval/1`` wire protocol over named pipes inside
a per-episode IPC directory:

- Host holds ``req.fifo`` open with ``O_RDWR`` (never blocks on open / never SIGPIPEs).
- Each client creates a private ``resp.<pid>.<tid>.fifo`` once per process
  (reused across thousands of calls) and sends ``[u16 name_len][name_utf8][HEADER][PAYLOAD]``
  under an advisory ``fcntl.flock`` on ``ipc.lock``.
- Host dispatches to the exact same ``EvaluationService`` and writes
  ``[HEADER][PAYLOAD]`` to the client's response FIFO.
"""
from __future__ import annotations

import os
import shutil
import struct
import threading
import time
from pathlib import Path

from nexteval.bridge.protocol import (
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
    decode_json,
    encode_json,
)
from nexteval.engine.evaluation_service import EvaluationService


def _read_exact_fd(fd: int, count: int) -> bytes:
    if count == 0:
        return b""
    buf = bytearray()
    while len(buf) < count:
        chunk = os.read(fd, count - len(buf))
        if not chunk:
            raise EOFError("FIFO closed")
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


class FifoBridgeServer:
    """Binary FIFO RPC server backed by ``EvaluationService``."""

    def __init__(self, ipc_dir: str | Path, service: EvaluationService) -> None:
        self.ipc_dir = Path(ipc_dir)
        self._service = service
        self._req_path = self.ipc_dir / "req.fifo"
        self._lock_path = self.ipc_dir / "ipc.lock"
        self._req_fd: int | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._resp_fds: dict[str, int] = {}

    @property
    def endpoint(self) -> str:
        return f"fifo://{self.ipc_dir}"

    def start(self) -> None:
        self.ipc_dir.mkdir(parents=True, exist_ok=True)
        if self._req_path.exists():
            self._req_path.unlink()
        os.mkfifo(self._req_path, 0o600)
        self._lock_path.touch(exist_ok=True)
        self._req_fd = os.open(str(self._req_path), os.O_RDWR)
        self._thread = threading.Thread(
            target=self._serve_loop, name="nexteval-fifo-bridge", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._service.revoke()
        # Wake blocked read with a 2-byte zero sentinel
        if self._req_fd is not None:
            try:
                os.write(self._req_fd, b"\x00\x00")
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._req_fd is not None:
            try:
                os.close(self._req_fd)
            except OSError:
                pass
            self._req_fd = None
        for fd in list(self._resp_fds.values()):
            try:
                os.close(fd)
            except OSError:
                pass
        self._resp_fds.clear()
        shutil.rmtree(self.ipc_dir, ignore_errors=True)

    def _get_resp_fd(self, name: str) -> int:
        fd = self._resp_fds.get(name)
        if fd is not None:
            return fd
        # Strict path safety: only flat filenames inside ipc_dir
        if "/" in name or "\\" in name or ".." in name or not name.startswith("resp."):
            raise ProtocolError(f"Invalid FIFO response target: {name!r}")
        path = self.ipc_dir / name
        fd = os.open(str(path), os.O_RDWR)
        self._resp_fds[name] = fd
        return fd

    def _send_reply(self, resp_name: str, opcode: int, req_id: bytes, payload: bytes) -> None:
        header = HEADER_STRUCT.pack(
            PROTOCOL_MAGIC, PROTOCOL_VERSION, opcode, 0, len(payload), req_id
        )
        try:
            fd = self._get_resp_fd(resp_name)
            _write_all_fd(fd, header + payload)
        except OSError:
            old = self._resp_fds.pop(resp_name, None)
            if old is not None:
                try:
                    os.close(old)
                except OSError:
                    pass

    def _serve_loop(self) -> None:
        assert self._req_fd is not None
        fd = self._req_fd
        while not self._stop.is_set():
            try:
                raw_len = _read_exact_fd(fd, 2)
            except (EOFError, OSError):
                break
            name_len = struct.unpack("!H", raw_len)[0]
            if name_len == 0:
                if self._stop.is_set():
                    break
                continue
            try:
                resp_name = _read_exact_fd(fd, name_len).decode("utf-8")
                header = _read_exact_fd(fd, HEADER_SIZE)
                magic, version, op, _flags, length, req_id = HEADER_STRUCT.unpack(header)
                if magic != PROTOCOL_MAGIC or version != PROTOCOL_VERSION or length > MAX_FRAME_BYTES:
                    self._send_reply(
                        resp_name,
                        OP_ERROR | RESPONSE_BIT,
                        req_id,
                        encode_json({"error": "Malformed FIFO protocol header"}),
                    )
                    continue
                payload = _read_exact_fd(fd, length)
            except (EOFError, OSError, UnicodeDecodeError):
                break

            try:
                if op == OP_EVAL:
                    reply = self._service.evaluate_raw(payload, req_id)
                    self._send_reply(resp_name, OP_EVAL | RESPONSE_BIT, req_id, reply.pack())
                elif op == OP_HELLO:
                    self._send_reply(resp_name, OP_HELLO | RESPONSE_BIT, req_id, encode_json(self._service.hello()))
                elif op == OP_STATE:
                    self._send_reply(resp_name, OP_STATE | RESPONSE_BIT, req_id, encode_json(self._service.state_dict()))
                elif op == OP_HISTORY:
                    body = decode_json(payload)
                    page = self._service.history_page(
                        after_eval_id=int(body.get("after_eval_id", 0)),
                        limit=int(body.get("limit", 2048)),
                    )
                    self._send_reply(resp_name, OP_HISTORY | RESPONSE_BIT, req_id, encode_json(page))
                elif op == OP_CAMPAIGN:
                    body = decode_json(payload)
                    res = self._service.run_campaign(
                        str(body.get("name", "")),
                        body.get("parameters") or {},
                    )
                    self._send_reply(resp_name, OP_CAMPAIGN | RESPONSE_BIT, req_id, encode_json(res))
                elif op == OP_FINALIZE:
                    body = decode_json(payload)
                    res = self._service.finalize(str(body.get("reason", "")))
                    self._send_reply(resp_name, OP_FINALIZE | RESPONSE_BIT, req_id, encode_json(res))
                else:
                    self._send_reply(
                        resp_name,
                        OP_ERROR | RESPONSE_BIT,
                        req_id,
                        encode_json({"error": f"Unknown opcode {op}"}),
                    )
            except Exception as exc:
                self._send_reply(
                    resp_name,
                    OP_ERROR | RESPONSE_BIT,
                    req_id,
                    encode_json({"error": f"{type(exc).__name__}: {exc}"}),
                )
