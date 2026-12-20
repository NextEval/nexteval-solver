"""Hardened filesystem FIFO transport for ``nexteval.eval/1``.

Security & robustness guarantees (RC4):
- Pins ``ipc_dir`` with an open directory FD (``O_DIRECTORY``) and opens client
  response targets exclusively via ``dir_fd`` with ``O_NOFOLLOW | O_NONBLOCK``
  and ``stat.S_ISFIFO(os.fstat(fd).st_mode)`` verification (symlink / regular-
  file attacks rejected before dispatch).
- Bounded nonblocking writes (``select`` with 1.0s ceiling) so a dead/wedged
  client reader can NEVER hang the host FIFO server thread.
- Bounded LRU cache of at most 32 open response FDs to prevent FD leaks over
  long multi-process episodes.
"""
from __future__ import annotations

import collections
import errno
import os
import select
import shutil
import stat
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

MAX_OPEN_RESP_FDS = 32
REPLY_WRITE_TIMEOUT_S = 1.0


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


def _write_all_nonblocking(fd: int, data: bytes, *, timeout_s: float = REPLY_WRITE_TIMEOUT_S) -> bool:
    """Write ``data`` to a nonblocking FIFO FD with a hard deadline; False if reader wedged."""
    view = memoryview(data)
    written = 0
    deadline = time.monotonic() + timeout_s
    while written < len(data):
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            return False
        _, ready, _ = select.select([], [fd], [], min(rem, 0.2))
        if not ready:
            continue
        try:
            n = os.write(fd, view[written:])
        except BlockingIOError:
            continue
        except OSError as exc:
            if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                continue
            return False
        if n <= 0:
            return False
        written += n
    return True


class FifoBridgeServer:
    """Hardened binary FIFO RPC server backed by ``EvaluationService``."""

    def __init__(self, ipc_dir: str | Path, service: EvaluationService, *, cleanup_dir: bool = True) -> None:
        self.ipc_dir = Path(ipc_dir)
        self._service = service
        self._cleanup_dir = bool(cleanup_dir)
        self._req_path = self.ipc_dir / "req.fifo"
        self._lock_path = self.ipc_dir / "ipc.lock"
        self._dir_fd: int | None = None
        self._req_fd: int | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._resp_fds: collections.OrderedDict[str, int] = collections.OrderedDict()

    @property
    def endpoint(self) -> str:
        return f"fifo://{self.ipc_dir}"

    def start(self) -> None:
        self.ipc_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.ipc_dir, 0o700)
        if self._req_path.exists():
            self._req_path.unlink()
        os.mkfifo(self._req_path, 0o600)
        self._lock_path.touch(exist_ok=True)
        self._dir_fd = os.open(str(self.ipc_dir), os.O_RDONLY | os.O_DIRECTORY)
        self._req_fd = os.open("req.fifo", os.O_RDWR | os.O_NOFOLLOW, dir_fd=self._dir_fd)
        self._thread = threading.Thread(
            target=self._serve_loop, name="nexteval-fifo-bridge", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._service.revoke()
        if self._req_fd is not None:
            try:
                os.write(self._req_fd, b"\x00\x00")
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        for fd in list(self._resp_fds.values()):
            try:
                os.close(fd)
            except OSError:
                pass
        self._resp_fds.clear()
        if self._req_fd is not None:
            try:
                os.close(self._req_fd)
            except OSError:
                pass
            self._req_fd = None
        if self._dir_fd is not None:
            try:
                os.close(self._dir_fd)
            except OSError:
                pass
            self._dir_fd = None
        if self._cleanup_dir:
            shutil.rmtree(self.ipc_dir, ignore_errors=True)

    def _evict_resp_fd(self, name: str) -> None:
        fd = self._resp_fds.pop(name, None)
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass

    def _validate_and_open_resp_fd(self, name: str) -> int:
        if name in self._resp_fds:
            self._resp_fds.move_to_end(name)
            return self._resp_fds[name]
        if (
            not name
            or "/" in name
            or "\\" in name
            or ".." in name
            or not name.startswith("resp.")
            or len(name) > 128
        ):
            raise ProtocolError(f"Invalid FIFO response target: {name!r}")
        assert self._dir_fd is not None
        # Open exclusively inside pinned dir_fd with O_NOFOLLOW | O_NONBLOCK; verify FIFO via fstat!
        flags = os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK
        fd = os.open(name, flags, dir_fd=self._dir_fd)
        try:
            st = os.fstat(fd)
            if not stat.S_ISFIFO(st.st_mode):
                raise ProtocolError(f"Target {name!r} is not a FIFO")
        except BaseException:
            os.close(fd)
            raise
        while len(self._resp_fds) >= MAX_OPEN_RESP_FDS:
            _, old_fd = self._resp_fds.popitem(last=False)
            try:
                os.close(old_fd)
            except OSError:
                pass
        self._resp_fds[name] = fd
        return fd

    def _send_reply(self, resp_name: str, opcode: int, req_id: bytes, payload: bytes) -> None:
        header = HEADER_STRUCT.pack(
            PROTOCOL_MAGIC, PROTOCOL_VERSION, opcode, 0, len(payload), req_id
        )
        try:
            fd = self._validate_and_open_resp_fd(resp_name)
        except (OSError, ProtocolError):
            self._evict_resp_fd(resp_name)
            return
        ok = _write_all_nonblocking(fd, header + payload)
        if not ok:
            self._evict_resp_fd(resp_name)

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
            if name_len > 256:
                break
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

            # Validate target FIFO BEFORE spending any evaluation!
            try:
                self._validate_and_open_resp_fd(resp_name)
            except (OSError, ProtocolError):
                continue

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
