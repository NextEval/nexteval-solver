"""Binary wire protocol ``nexteval.eval/1`` over AF_UNIX stream sockets.

Hot-path ``EVAL`` uses fixed-size binary structs with zero JSON overhead.
Control/metadata calls (HELLO, STATE, HISTORY, CAMPAIGN, FINALIZE) use compact
UTF-8 JSON payloads framed by the identical header.
"""
from __future__ import annotations

import json
import socket
import struct
from dataclasses import dataclass
from typing import Any

PROTOCOL_MAGIC = b"NXEV"
PROTOCOL_VERSION = 1
MAX_FRAME_BYTES = 4 * 1024 * 1024  # 4 MiB hard ceiling

# !4sBBHI16s => magic(4), version(1), opcode(1), flags(2), length(4), req_id(16) = 28 bytes
HEADER_STRUCT = struct.Struct("!4sBBHI16s")
HEADER_SIZE = HEADER_STRUCT.size

# Opcodes (responses set high bit 0x80)
OP_HELLO = 0x01
OP_EVAL = 0x02
OP_STATE = 0x03
OP_HISTORY = 0x04
OP_CAMPAIGN = 0x05
OP_FINALIZE = 0x06
OP_ERROR = 0x7F
RESPONSE_BIT = 0x80

# Binary EVAL_REPLY:
# <BBHQQQQdd => result_code(1), flags(1), terminal_status(2),
#               eval_id(8), nfev(8), remaining(8), best_eval_id(8),
#               value(8), best_value(8) = 52 bytes
EVAL_REPLY_STRUCT = struct.Struct("<BBHQQQQdd")
EVAL_REPLY_SIZE = EVAL_REPLY_STRUCT.size

# EVAL result codes
RC_OK = 0
RC_INVALID = 1
RC_CACHE_HIT = 2
RC_BUDGET_EXHAUSTED = 3
RC_TERMINATED = 4
RC_MALFORMED = 5
RC_REPLAY_CONFLICT = 6
RC_REVOKED = 7

# EVAL flags
FLAG_VALUE_VALID = 0x01
FLAG_BEST_VALID = 0x02
FLAG_CACHE_HIT = 0x04
FLAG_REPLAYED = 0x08


class ProtocolError(RuntimeError):
    """Malformed frame or wire-contract violation."""


@dataclass(frozen=True)
class Frame:
    opcode: int
    flags: int
    request_id: bytes
    payload: bytes


@dataclass(frozen=True)
class EvalReply:
    result_code: int
    flags: int
    terminal_status: int
    eval_id: int
    nfev: int
    remaining: int
    best_eval_id: int
    value: float
    best_value: float

    def pack(self) -> bytes:
        return EVAL_REPLY_STRUCT.pack(
            self.result_code,
            self.flags,
            self.terminal_status,
            self.eval_id,
            self.nfev,
            self.remaining,
            self.best_eval_id,
            self.value,
            self.best_value,
        )

    @classmethod
    def unpack(cls, data: bytes) -> "EvalReply":
        if len(data) != EVAL_REPLY_SIZE:
            raise ProtocolError(f"Invalid EVAL_REPLY size: {len(data)}")
        return cls(*EVAL_REPLY_STRUCT.unpack(data))


def recv_exact(sock: socket.socket, count: int) -> bytes:
    """Read exactly ``count`` bytes or raise EOFError."""
    if count == 0:
        return b""
    buf = bytearray(count)
    view = memoryview(buf)
    read = 0
    while read < count:
        chunk = sock.recv_into(view[read:])
        if chunk == 0:
            raise EOFError("Socket closed while reading frame")
        read += chunk
    return bytes(buf)


def send_frame(
    sock: socket.socket,
    opcode: int,
    request_id: bytes,
    payload: bytes = b"",
    *,
    flags: int = 0,
) -> None:
    if len(request_id) != 16:
        raise ProtocolError("request_id must be exactly 16 bytes")
    if len(payload) > MAX_FRAME_BYTES:
        raise ProtocolError(f"Payload exceeds {MAX_FRAME_BYTES} bytes")
    header = HEADER_STRUCT.pack(
        PROTOCOL_MAGIC, PROTOCOL_VERSION, opcode, flags, len(payload), request_id
    )
    sock.sendall(header + payload)


def recv_frame(sock: socket.socket) -> Frame:
    header = recv_exact(sock, HEADER_SIZE)
    magic, version, opcode, flags, length, request_id = HEADER_STRUCT.unpack(header)
    if magic != PROTOCOL_MAGIC:
        raise ProtocolError(f"Bad protocol magic: {magic!r}")
    if version != PROTOCOL_VERSION:
        raise ProtocolError(f"Unsupported protocol version: {version}")
    if length > MAX_FRAME_BYTES:
        raise ProtocolError(f"Frame length {length} exceeds maximum {MAX_FRAME_BYTES}")
    payload = recv_exact(sock, length)
    return Frame(opcode=opcode, flags=flags, request_id=request_id, payload=payload)


def encode_json(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def decode_json(data: bytes) -> Any:
    if not data:
        return {}
    return json.loads(data.decode("utf-8"))
