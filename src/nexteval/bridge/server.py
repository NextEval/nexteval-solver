"""Persistent AF_UNIX stream server exposing EvaluationService to an isolated workspace."""
from __future__ import annotations

import os
import socket
import threading
from pathlib import Path

from nexteval.bridge.protocol import (
    OP_CAMPAIGN,
    OP_ERROR,
    OP_EVAL,
    OP_FINALIZE,
    OP_HELLO,
    OP_HISTORY,
    OP_STATE,
    RESPONSE_BIT,
    ProtocolError,
    decode_json,
    encode_json,
    recv_frame,
    send_frame,
)
from nexteval.engine.evaluation_service import EvaluationService


class BridgeServer:
    """Multi-client AF_UNIX binary RPC server bound to one EvaluationService."""

    def __init__(
        self,
        socket_path: str | Path,
        service: EvaluationService,
        *,
        max_clients: int = 32,
        socket_mode: int = 0o600,
    ) -> None:
        self.socket_path = Path(socket_path)
        self._service = service
        self._max_clients = int(max_clients)
        self._socket_mode = int(socket_mode)
        self._sock: socket.socket | None = None
        self._stop = threading.Event()
        self._accept_thread: threading.Thread | None = None
        self._clients: set[socket.socket] = set()
        self._client_threads: list[threading.Thread] = []
        self._lock = threading.Lock()

    def start(self) -> None:
        self.socket_path.parent.mkdir(parents=True, exist_ok=True)
        if self.socket_path.exists():
            self.socket_path.unlink()
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.bind(str(self.socket_path))
        os.chmod(self.socket_path, self._socket_mode)
        sock.listen(self._max_clients)
        sock.settimeout(0.1)
        self._sock = sock
        self._accept_thread = threading.Thread(
            target=self._accept_loop, name="nexteval-bridge-accept", daemon=True
        )
        self._accept_thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._service.revoke()
        sock = self._sock
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
            self._sock = None
        with self._lock:
            clients = list(self._clients)
        for conn in clients:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                conn.close()
            except OSError:
                pass
        if self._accept_thread is not None:
            self._accept_thread.join(timeout=2.0)
        for t in list(self._client_threads):
            t.join(timeout=2.0)
        try:
            if self.socket_path.exists():
                self.socket_path.unlink()
        except OSError:
            pass

    def _accept_loop(self) -> None:
        assert self._sock is not None
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with self._lock:
                if len(self._clients) >= self._max_clients:
                    conn.close()
                    continue
                self._clients.add(conn)
            t = threading.Thread(
                target=self._handle_client,
                args=(conn,),
                name="nexteval-bridge-client",
                daemon=True,
            )
            self._client_threads.append(t)
            t.start()

    def _handle_client(self, conn: socket.socket) -> None:
        try:
            while not self._stop.is_set():
                try:
                    frame = recv_frame(conn)
                except (EOFError, OSError):
                    break
                except ProtocolError as exc:
                    try:
                        send_frame(
                            conn,
                            OP_ERROR | RESPONSE_BIT,
                            b"\x00" * 16,
                            encode_json({"error": str(exc)}),
                        )
                    except OSError:
                        pass
                    break

                op = frame.opcode
                req_id = frame.request_id
                try:
                    if op == OP_EVAL:
                        reply = self._service.evaluate_raw(frame.payload, req_id)
                        send_frame(conn, OP_EVAL | RESPONSE_BIT, req_id, reply.pack())
                    elif op == OP_HELLO:
                        send_frame(conn, OP_HELLO | RESPONSE_BIT, req_id, encode_json(self._service.hello()))
                    elif op == OP_STATE:
                        send_frame(conn, OP_STATE | RESPONSE_BIT, req_id, encode_json(self._service.state_dict()))
                    elif op == OP_HISTORY:
                        body = decode_json(frame.payload)
                        page = self._service.history_page(
                            after_eval_id=int(body.get("after_eval_id", 0)),
                            limit=int(body.get("limit", 2048)),
                        )
                        send_frame(conn, OP_HISTORY | RESPONSE_BIT, req_id, encode_json(page))
                    elif op == OP_CAMPAIGN:
                        body = decode_json(frame.payload)
                        res = self._service.run_campaign(
                            str(body.get("name", "")),
                            body.get("parameters") or {},
                        )
                        send_frame(conn, OP_CAMPAIGN | RESPONSE_BIT, req_id, encode_json(res))
                    elif op == OP_FINALIZE:
                        body = decode_json(frame.payload)
                        res = self._service.finalize(str(body.get("reason", "")))
                        send_frame(conn, OP_FINALIZE | RESPONSE_BIT, req_id, encode_json(res))
                    else:
                        send_frame(
                            conn,
                            OP_ERROR | RESPONSE_BIT,
                            req_id,
                            encode_json({"error": f"Unknown opcode {op}"}),
                        )
                except OSError:
                    break
                except Exception as exc:
                    try:
                        send_frame(
                            conn,
                            OP_ERROR | RESPONSE_BIT,
                            req_id,
                            encode_json({"error": f"{type(exc).__name__}: {exc}"}),
                        )
                    except OSError:
                        break
        finally:
            with self._lock:
                self._clients.discard(conn)
            try:
                conn.close()
            except OSError:
                pass
