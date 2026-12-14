"""Codex app-server task runner; one thread owns a complete solve.

Only catalog-generated dynamic tools reach the model. The app-server is a
trusted same-UID subprocess, not an OS sandbox. Its existing authentication is
used in place; no credential file is copied or included in a task or receipt.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import re
import selectors
import shutil
import signal
import subprocess
import tempfile
import time
from collections import deque
from collections.abc import Mapping
from contextlib import ExitStack
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10, also supported by the core package.
    import tomli as tomllib

from nexteval.agent.task_runner import (
    DEFAULT_PROMPT_VERSION,
    RUNNER_CONTRACT,
    build_task_messages,
)
from nexteval.agent.task_session import (
    IDLE_CORRECTION_TEXT,
    IDLE_REPLY_POLICY,
    IDLE_STOP,
    TASK_SESSION_CONTRACT,
    ExecutedCalls,
    IdleCorrectionPolicy,
    TurnBoundaries,
    session_deadline_s,
    session_report,
)
from nexteval.agent.tool_export import (
    PORTABLE_TOOLS_VERSION,
    portable_tool_specs,
    tool_projection_receipt,
    tool_schema_fingerprint,
)
from nexteval.interop.codex_protocol import CodexToolProtocol
from nexteval.interop.runtime_compat import runtime_receipt, validate_runtime_pins
from nexteval.serialization import jsonable_copy
from nexteval.trace.sanitize import is_credential_env_name, redact_credentials

HARNESS_ID = "codex-app-server-dynamic-tools"
HARNESS_VERSION = "nexteval/3"
MIN_CLI_VERSION = (0, 154, 0)
# A dispatched tool already exists in an upstream response. This bounds only
# delayed attribution events, not model reasoning or objective evaluation.
ATTRIBUTION_WAIT_S = 5.0
_DISABLED_FEATURES = (
    "apps", "plugins", "remote_plugin", "shell_tool", "unified_exec", "browser_use",
    "browser_use_external", "computer_use", "image_generation", "multi_agent",
    "multi_agent_v2", "memories", "hooks", "view_image", "workspace_dependencies",
    "skill_search", "sleep_tool", "goals", "tool_suggest", "code_mode",
)
_NON_TASK_ITEMS = {
    "commandExecution", "fileChange", "mcpToolCall", "collabAgentToolCall",
    "webSearch", "imageView", "imageGeneration", "sleep", "subAgentActivity",
}


class CodexProtocolError(RuntimeError):
    """The runtime did not honor the task-only protocol."""


class _DeadlineExpired(TimeoutError):
    """The adapter's outer wall deadline expired, not a provider stream error."""


def _toml(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, Mapping):
        return "{" + ", ".join(json.dumps(k) + "=" + _toml(v) for k, v in value.items()) + "}"
    return json.dumps(value, allow_nan=False)


class _Connection:
    """Bounded nonblocking stdio, including writes and stderr draining (POSIX)."""

    def __init__(self, binary, working, *, env, config, deadline, max_output_bytes):
        self.deadline = deadline
        self.attribution_deadline = None
        self.max_output_bytes = max_output_bytes
        self.output_bytes = 0
        self.stderr_bytes = 0
        self.sequence = 0
        self.pending = deque()
        self.messages = deque()
        self.buffer = bytearray()
        self.eof = False
        self.selector = selectors.DefaultSelector()
        argv = [binary, "app-server", "--stdio"]
        for key, value in config.items():
            argv.extend(("-c", key + "=" + _toml(value)))
        try:
            self.process = subprocess.Popen(
                argv, cwd=working, env=env, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0,
                start_new_session=True,
            )
            for pipe in (self.process.stdin, self.process.stdout, self.process.stderr):
                os.set_blocking(pipe.fileno(), False)
            self.selector.register(self.process.stdout, selectors.EVENT_READ, "stdout")
            self.selector.register(self.process.stderr, selectors.EVENT_READ, "stderr")
        except BaseException:
            self.close()
            raise

    def check_deadline(self):
        limits = [(self.deadline, _DeadlineExpired("Codex task wall deadline expired")),
                  (self.attribution_deadline, CodexProtocolError(
                      "Tool call never attributed to an upstream response"))]
        active = [(deadline, error) for deadline, error in limits if deadline is not None]
        if not active:
            return None
        deadline, error = min(active, key=lambda item: item[0])
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise error
        return remaining

    def _pump(self):
        for key, event in self.selector.select(self.check_deadline()):
            if key.data == "stdin":
                continue
            chunk = os.read(key.fd, 65536)
            if not chunk:
                self.selector.unregister(key.fileobj)
                if key.data == "stdout":
                    self.eof = True
                continue
            self.output_bytes += len(chunk)
            if self.output_bytes > self.max_output_bytes:
                raise CodexProtocolError("Codex output byte limit exceeded")
            if key.data == "stderr":
                self.stderr_bytes += len(chunk)
                continue  # Never persist raw CLI diagnostics or inherited configuration.
            self.buffer.extend(chunk)
            while b"\n" in self.buffer:
                line, _, tail = self.buffer.partition(b"\n")
                self.buffer = bytearray(tail)
                if not line.strip():
                    continue
                try:
                    message = json.loads(line)
                except (ValueError, UnicodeError) as exc:
                    raise CodexProtocolError("Non-JSON Codex stdout") from exc
                if not isinstance(message, dict):
                    raise CodexProtocolError("Codex event must be an object")
                self.messages.append(message)

    def send(self, message):
        data = memoryview((json.dumps(jsonable_copy(message), ensure_ascii=False) + "\n").encode())
        self.selector.register(self.process.stdin, selectors.EVENT_WRITE, "stdin")
        try:
            while data:
                self.check_deadline()
                try:
                    count = os.write(self.process.stdin.fileno(), data)
                    if not count:
                        raise CodexProtocolError("Codex stdin closed")
                    data = data[count:]
                except BlockingIOError:
                    self._pump()
        finally:
            self.selector.unregister(self.process.stdin)

    def next_message(self):
        self.check_deadline()
        if self.pending:
            return self.pending.popleft()
        while not self.messages:
            if self.eof:
                raise CodexProtocolError("Codex exited before the task finished")
            self._pump()
        return self.messages.popleft()

    def notify(self, method, params=None):
        self.send({"method": method, "params": params or {}})

    def request(self, method, params):
        self.sequence += 1
        request_id = self.sequence
        self.send({"id": request_id, "method": method, "params": params})
        deferred = deque()
        try:
            while True:
                message = self.next_message()
                if message.get("id") == request_id and "method" not in message:
                    if "error" in message:
                        # Upstream text is sanitized by the runner before persistence.
                        raise CodexProtocolError(str(message["error"]))
                    result = message.get("result")
                    if not isinstance(result, dict):
                        raise CodexProtocolError("Codex RPC result must be an object")
                    return result
                deferred.append(message)
        finally:
            self.pending.extendleft(reversed(deferred))

    def interrupt(self, thread_id, turn_id):
        self.sequence += 1
        self.send({"id": self.sequence, "method": "turn/interrupt",
                   "params": {"threadId": thread_id, "turnId": turn_id}})

    def close(self):
        if getattr(self, "_closed", False):
            return
        self._closed = True
        process = getattr(self, "process", None)
        if process is not None:
            def signal_group(signum):
                process.poll()  # Reap an exited leader before signalling its group.
                try:
                    os.killpg(process.pid, signum)
                except ProcessLookupError:
                    pass
                except PermissionError:
                    # macOS can return EPERM for a group whose leader just
                    # became a zombie. Reap and retry; real denials propagate.
                    if process.poll() is None:
                        raise
                    try:
                        os.killpg(process.pid, signum)
                    except ProcessLookupError:
                        pass

            # This process group was created by this connection only.
            # Descendants may outlive the app-server leader.
            signal_group(signal.SIGTERM)
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
            # A descendant can ignore SIGTERM even after the leader exits.
            signal_group(signal.SIGKILL)
            process.wait(timeout=2)
            for pipe in (process.stdin, process.stdout, process.stderr):
                if pipe is not None:
                    pipe.close()
        self.selector.close()


class CodexTaskRunner:
    """Run a complete task in one Codex app-server thread (macOS/Linux).

    ``model`` and ``effort`` are requested runtime settings; resolved settings
    are checked and recorded without claiming upstream model verification.
    Existing CLI authentication is inherited. ``env_from`` maps child variable
    names to source variable names, not literal secrets. ``base_url`` configures
    a Responses-compatible provider using the child's ``OPENAI_API_KEY``;
    alternatively use an existing named ``model_provider`` in Codex configuration.

    Text-only completion is corrected on the SAME thread, at most
    ``idle_corrections`` times per idle streak. This is not process-crash recovery:
    a crashed process ends with a partial result, and executed evaluations are
    never blindly replayed. ``max_turns`` bounds upstream responses across all
    corrections. ``timeout_s`` is capped by the remaining solve-wide deadline.
    A blocking Python objective cannot be preempted by this adapter.

    The runtime does not expose a full dynamic-tool registration receipt. The
    report distinguishes acknowledged requests from independently verified wire
    visibility. Only the catalog's tool calls are accepted. This is a trusted
    tool-restricted subprocess, not isolation against a hostile CLI binary.
    ``runtime_versions={"cli": "0.156.1"}`` enforces an exact installation
    pin before the first evaluation. Without pins, versions >= 0.154.0 are
    accepted but only the profiles in runtime_versions.json are regression-tested.
    """

    uses_external_model = True

    def __init__(self, *, model: str, effort: str | None = None,
                 model_provider: str = "openai", base_url: str | None = None,
                 env_from: Mapping[str, str] | None = None, cli_path: str = "codex",
                 max_turns: int | None = 408, idle_corrections: int = 1,
                 timeout_s: float | None = None, max_output_bytes: int = 64 * 1024 * 1024,
                 prompt_version: str | None = None,
                 runtime_versions: Mapping[str, str] | None = None):
        for name, value in (("model", model), ("model_provider", model_provider),
                            ("cli_path", cli_path)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
        if effort is not None and (not isinstance(effort, str) or not effort.strip()):
            raise ValueError("effort must be a nonempty runtime effort string or None")
        if base_url is not None:
            url = urlsplit(base_url)
            if (url.scheme not in ("http", "https") or not url.netloc or url.username
                    or url.password or url.query or url.fragment):
                raise ValueError("base_url must be HTTP(S) without credentials/query/fragment")
            if model_provider != "openai":
                raise ValueError("Use base_url or a named model_provider, not both")
        for name, value, lower in (("max_turns", max_turns, 1),
                                   ("idle_corrections", idle_corrections, 0),
                                   ("max_output_bytes", max_output_bytes, 1)):
            if name == "max_turns" and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < lower:
                raise ValueError(f"{name} must be an integer >= {lower}")
        if timeout_s is not None and (isinstance(timeout_s, bool)
                or not isinstance(timeout_s, (int, float)) or not math.isfinite(timeout_s)
                or timeout_s <= 0):
            raise ValueError("timeout_s must be finite and positive or None")
        if env_from is not None and not isinstance(env_from, Mapping):
            raise ValueError("env_from must map environment variable names")
        for target, source in (env_from or {}).items():
            if not all(isinstance(v, str) and v.isascii() and v.isidentifier()
                       for v in (target, source)):
                raise ValueError("env_from takes variable names, never literal secrets")
        if prompt_version is None:
            prompt_version = DEFAULT_PROMPT_VERSION
        build_task_messages({}, prompt_version=prompt_version)
        self.model, self.effort = model, effort
        self.model_provider, self.base_url = model_provider, base_url
        self.env_from, self.cli_path = dict(env_from or {}), cli_path
        self.max_turns, self.idle_corrections = max_turns, idle_corrections
        self.timeout_s, self.max_output_bytes = timeout_s, max_output_bytes
        self.prompt_version = prompt_version
        self.runtime_versions = validate_runtime_pins(runtime_versions, components=("cli",))
        self._runtime_compatibility = None
        self._resolved_binary = None
        self._cli_version = None

    def describe(self):
        system = build_task_messages({}, prompt_version=self.prompt_version)[0]["content"]
        return {
            "class": type(self).__name__, "harness_id": HARNESS_ID,
            "harness_version": HARNESS_VERSION, "contract": RUNNER_CONTRACT,
            "lifecycle_contract": TASK_SESSION_CONTRACT,
            "model_requested": self.model, "effort_requested": self.effort,
            "model_provider": self.model_provider, "provider_base_url": self.base_url,
            "env_from": dict(self.env_from), "cli_path": self.cli_path,
            "cli_version": self._cli_version, "prompt_version": self.prompt_version,
            "runtime_versions": dict(self.runtime_versions),
            "runtime_compatibility": self._runtime_compatibility,
            "prompt_sha256": hashlib.sha256(system.encode()).hexdigest(),
            "tool_schema_version": PORTABLE_TOOLS_VERSION,
            "max_turns": self.max_turns, "idle_corrections": self.idle_corrections,
            "idle_reply_policy": IDLE_REPLY_POLICY, "timeout_s": self.timeout_s,
            "max_output_bytes": self.max_output_bytes,
            "attribution_wait_s": ATTRIBUTION_WAIT_S,
            "metering_class": "external-codex-reported", "turn_boundaries": "declared",
            "turn_boundary_gate": "raw-response/direct-id-or-code-window",
            "isolation_class": "trusted-external-harness", "os_sandbox": False,
            "child_environment": "inherits-parent-environment-plus-env_from",
            "crash_recovery": "unsupported-no-evaluation-replay",
            "session_persistence": "ephemeral-live-thread",
            "session_deadline": "min(timeout_s, task budgets.wall_time_remaining_s)",
        }

    def _child_env(self):
        missing = sorted(s for s in self.env_from.values() if s not in os.environ)
        if missing:
            raise ValueError(f"env_from source variable(s) not set: {missing}")
        env = dict(os.environ)
        env.update({target: os.environ[source] for target, source in self.env_from.items()})
        if self.base_url and not env.get("OPENAI_API_KEY"):
            raise ValueError("base_url requires OPENAI_API_KEY in the child environment")
        return env

    def _binary(self):
        binary = shutil.which(self.cli_path)
        if not binary:
            raise ValueError("cli_path does not name an executable Codex binary")
        return binary

    def preflight(self, settings: Mapping[str, Any] | None = None):
        """Validate local configuration before f(x0); never log into an account."""
        if os.name != "posix":
            raise ValueError("CodexTaskRunner currently supports macOS/Linux only")
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError("Use await asyncio.to_thread(minimize, ...) in async applications")
        env = self._child_env()
        binary = self._binary()
        result = subprocess.run([binary, "--version"], capture_output=True,
                                text=True, env=env, timeout=10, check=False)
        version = result.stdout.strip()
        match = re.fullmatch(r"codex-cli (\d+)\.(\d+)\.(\d+)([-+].*)?", version)
        if result.returncode or match is None:
            raise ValueError("cli_path did not provide a Codex CLI version receipt")
        if tuple(map(int, match.groups()[:3])) < MIN_CLI_VERSION:
            raise ValueError("CodexTaskRunner requires codex-cli >= 0.154.0 for task dynamic tools")
        self._cli_version = version
        self._runtime_compatibility = runtime_receipt(
            "codex", {"cli": ".".join(match.groups()[:3]) + (match[4] or "")},
            self.runtime_versions)
        self._resolved_binary = binary
        self._configuration(env)

    def _configuration(self, env):
        # Only MCP table NAMES are read, never credential files or config values.
        home = Path(env.get("CODEX_HOME") or Path(env.get("HOME", str(Path.home()))) / ".codex")
        path = home / "config.toml"
        mcp = {}
        if path.is_file():
            with path.open("rb") as stream:
                ordinary = tomllib.load(stream)
            mcp = {name: {"enabled": False} for name in ordinary.get("mcp_servers", {})}
        config = {
            "model_reasoning_summary": "none", "web_search": "disabled",
            "project_doc_max_bytes": 0, "mcp_servers": mcp,
            "apps": {"_default": {"enabled": False}}, "analytics": {"enabled": False},
            "tools": {"experimental_request_user_input": {"enabled": False},
                      "update_plan": {"enabled": False}},
            "skills": {"bundled": {"enabled": False}, "include_instructions": False},
            "orchestrator": {"skills": {"enabled": False}, "mcp": {"enabled": False}},
            "notify": [],
            "features": {**{name: False for name in _DISABLED_FEATURES},
                         "skip_host_skill_discovery": True, "code_mode_host": True},
        }
        if self.effort is not None:
            config["model_reasoning_effort"] = self.effort
        if self.base_url:
            config["model_providers"] = {"nexteval": {
                "name": "NextEval Responses endpoint", "base_url": self.base_url,
                "env_key": "OPENAI_API_KEY", "wire_api": "responses",
                "request_max_retries": 0, "stream_max_retries": 0,
            }}
        return config

    def _sanitizer(self, env):
        values = set()
        for key, value in env.items():
            if value and is_credential_env_name(key) and len(value) >= 8:
                values.add(value)
        for target, source in self.env_from.items():
            if env.get(target) and (is_credential_env_name(target) or is_credential_env_name(source)):
                values.add(env[target])

        def sanitize(detail):
            text = str(detail)
            for value in sorted(values, key=len, reverse=True):
                text = text.replace(value, "[REDACTED]")
            return redact_credentials(text)[:1000]
        return sanitize

    def run(self, task, gateway):
        remaining = session_deadline_s(task, self.timeout_s)
        if self._runtime_compatibility is None and (remaining is None or remaining > 0):
            self.preflight()
        env = self._child_env()
        sanitize = self._sanitizer(env)
        specs = portable_tool_specs(task["tools"])
        messages = build_task_messages(task, prompt_version=self.prompt_version)
        timeout = session_deadline_s(task, self.timeout_s)
        report = session_report(
            harness_id=HARNESS_ID, harness_version=HARNESS_VERSION, contract=RUNNER_CONTRACT,
            task=task, tool_schema_sha256=tool_schema_fingerprint([s.to_dict() for s in specs]),
            session_timeout_s=timeout,
        )
        dynamic_tools = [
            {"type": "function", "name": s.name, "description": s.description,
             "inputSchema": dict(s.input_schema), "deferLoading": False} for s in specs]
        report.update({
            # What the app server is handed; upstream transmission by the CLI
            # is not observed here.
            "tool_projection": tool_projection_receipt("codex-dynamic-tools", dynamic_tools),
            "cli_version": self._cli_version,
            "runtime_compatibility": self._runtime_compatibility,
            "session_id": None, "turn_ids": [], "queries": 0, "assistant_messages": 0,
            "gateway_calls": 0, "turns_declared": 0, "idle_replies": 0,
            "corrections_sent": 0, "duplicate_deliveries": 0,
            "idle_reply_policy": IDLE_REPLY_POLICY, "session_timeout_s": timeout,
            "tool_schema_version": PORTABLE_TOOLS_VERSION,
            "tool_registration": None, "actual_models": [], "settings_receipts": [],
            "upstream_model_verified": False, "usage": None,
        })
        if timeout is not None and timeout <= 0:
            report["stop"] = "wall-timeout"
            return report
        deadline = None if timeout is None else time.monotonic() + timeout
        connection = None
        try:
            with ExitStack() as stack:
                working = stack.enter_context(tempfile.TemporaryDirectory(prefix="nexteval-codex-"))
                config = self._configuration(env)
                connection = _Connection(self._resolved_binary or self._binary(), working,
                                         env=env, config=config,
                                         deadline=deadline, max_output_bytes=self.max_output_bytes)
                stack.callback(connection.close)
                initialized = connection.request("initialize", {
                    "clientInfo": {"name": "nexteval", "version": HARNESS_VERSION},
                    "capabilities": {"experimentalApi": True},
                })
                connection.notify("initialized")
                report["runtime_user_agent"] = sanitize(initialized.get("userAgent", ""))
                provider = "nexteval" if self.base_url else self.model_provider
                thread = connection.request("thread/start", {
                    "model": self.model, "modelProvider": provider,
                    "allowProviderModelFallback": False, "baseInstructions": messages[0]["content"],
                    "developerInstructions": "", "config": config, "cwd": working,
                    "environments": [], "approvalPolicy": "never", "sandbox": "read-only",
                    "ephemeral": True, "experimentalRawEvents": True, "personality": "none",
                    "selectedCapabilityRoots": [], "dynamicTools": dynamic_tools,
                })
                self._settings(thread, report)
                if thread.get("instructionSources"):
                    raise CodexProtocolError("Codex loaded unexpected ambient instruction files")
                thread_id = thread["thread"]["id"]
                report["session_id"] = thread_id
                report["tool_registration"] = {
                    "stage": "thread-start-acknowledged", "expected": [s.name for s in specs],
                    "actual": None, "matched": None, "upstream_transmission": "not_observed",
                    "limitation": "app-server does not expose its complete tool registry",
                }
                self._session(connection, task, gateway, report, messages[1]["content"], specs)
        except _DeadlineExpired:
            report["stop"] = "wall-timeout"
        except Exception as exc:
            report["stop"] = "harness-error"
            report["runtime_error"] = sanitize(f"{type(exc).__name__}: {exc}")
        finally:
            if connection is not None:
                try:
                    connection.close()
                except Exception as exc:
                    report["stop"] = "harness-error"
                    report["cleanup_error"] = sanitize(f"{type(exc).__name__}: {exc}")
                report["transport_output_bytes"] = connection.output_bytes
                report["stderr_bytes"] = connection.stderr_bytes
        return report

    def _settings(self, settings, report):
        model, effort = settings.get("model"), settings.get("reasoningEffort")
        provider = "nexteval" if self.base_url else self.model_provider
        if (model != self.model or settings.get("modelProvider") != provider
                or (self.effort is not None and effort != self.effort)):
            raise CodexProtocolError("Codex resolved model/provider/effort differs from the request")
        if model not in report["actual_models"]:
            report["actual_models"].append(model)
        report["settings_receipts"].append({"model": model, "effort": effort,
                                            "model_provider": settings.get("modelProvider")})

    def _session(self, connection, task, gateway, report, prompt, specs):
        thread_id = report["session_id"]
        allowed = {s.name for s in specs}
        protocol = CodexToolProtocol()
        call_responses = protocol.responses
        executed = ExecutedCalls()
        boundaries = TurnBoundaries(gateway)
        idle = IdleCorrectionPolicy(self.idle_corrections)
        pending_calls = deque()
        seen_responses = set()
        current_turn = None
        calls_before = 0

        def start_turn(text):
            nonlocal current_turn, calls_before
            protocol.start_turn()
            calls_before = report["gateway_calls"]
            params = {"threadId": thread_id, "input": [{"type": "text", "text": text}],
                      "model": self.model, "summary": "none", "environments": []}
            if self.effort is not None:
                params["effort"] = self.effort
            value = connection.request("turn/start", params)
            current_turn = value["turn"]["id"]
            report["turn_ids"].append(current_turn)
            report["queries"] += 1

        def execute(message):
            params = message["params"]
            call_id = params["callId"]
            name, arguments = params["tool"], params["arguments"]
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            payload_key = executed.payload_key(name, arguments)
            if executed.executed(call_id):
                response = executed.result(call_id, payload_key=payload_key)
                report["replays_served"] = executed.replays_served
                report["duplicate_deliveries"] += 1
            else:
                response_id = call_responses[call_id]
                boundaries.declare(response_id)
                report["turns_declared"] = boundaries.declared
                result = gateway.call(name, arguments)
                report["gateway_calls"] += 1
                response = {"contentItems": [{"type": "inputText", "text": json.dumps(
                    jsonable_copy(result), ensure_ascii=False)}], "success": True}
                executed.record(call_id, response, payload_key=payload_key)
            connection.send({"id": message["id"], "result": response})

        start_turn(prompt)
        while True:
            connection.attribution_deadline = (
                pending_calls[0][1] + ATTRIBUTION_WAIT_S if pending_calls else None)
            connection.check_deadline()
            message = connection.next_message()
            connection.attribution_deadline = None
            method, params = message.get("method"), message.get("params") or {}
            if params.get("threadId", thread_id) != thread_id:
                raise CodexProtocolError("Codex event belongs to another thread")
            if params.get("turnId", current_turn) != current_turn:
                raise CodexProtocolError("Codex event belongs to another turn")
            legacy = params.get("msg", {}) if (method or "").startswith("codex/event/") else {}
            kind = legacy.get("type")
            if method == "rawResponseItem/completed" or kind == "raw_response_item":
                item = legacy.get("item", {}) if legacy else params.get("item", {})
                protocol.raw_item(item)
                report["tool_protocol"] = protocol.receipt()
            elif method == "rawResponse/completed" or kind == "raw_response_completed":
                raw = legacy or params
                response_id = raw.get("responseId", raw.get("response_id"))
                if not response_id:
                    raise CodexProtocolError("Missing upstream response id")
                if response_id not in seen_responses:
                    seen_responses.add(response_id)
                    report["assistant_messages"] += 1
                    if self.max_turns is not None and report["assistant_messages"] > self.max_turns:
                        report["stop"] = "turn-limit"
                        return
                    protocol.completed_response(response_id)
            elif method == "item/tool/call" and "id" in message:
                if (params.get("turnId") != current_turn
                        or not isinstance(params.get("callId"), str) or not params["callId"]
                        or params.get("tool") not in allowed or params.get("namespace")):
                    raise CodexProtocolError("Unexpected Codex tool, call id, namespace or turn")
                pending_calls.append((message, time.monotonic()))
            elif method == "turn/completed":
                turn = params.get("turn") or {}
                if turn.get("id") != current_turn or pending_calls or protocol.pending:
                    raise CodexProtocolError("Turn completed with unresolved tool attribution")
                if turn.get("status") != "completed":
                    raise CodexProtocolError("Codex turn failed: " + str(turn.get("error")))
                if gateway.done:
                    report["stop"] = "completed"
                    return
                decision = idle.turn_ended(progressed=report["gateway_calls"] > calls_before)
                report["idle_replies"] = idle.idle_replies
                if decision == "stop":
                    report["stop"] = IDLE_STOP
                    return
                if self.max_turns is not None and report["assistant_messages"] >= self.max_turns:
                    report["stop"] = "turn-limit"
                    return
                idle.corrected()
                report["corrections_sent"] = idle.corrections_sent
                start_turn(IDLE_CORRECTION_TEXT)
            elif method == "thread/settings/updated":
                self._settings(params.get("threadSettings", {}), report)
            elif method == "model/rerouted":
                raise CodexProtocolError("Codex rerouted the requested model")
            elif method == "thread/tokenUsage/updated":
                usage = params.get("tokenUsage") or {}
                report["usage"] = {
                    label: {key: value for key, value in section.items()
                            if key in {"totalTokens", "inputTokens", "cachedInputTokens",
                                       "outputTokens", "reasoningOutputTokens"}
                            and type(value) is int and value >= 0}
                    for label, section in usage.items()
                    if label in {"total", "last"} and isinstance(section, dict)
                }
            elif method in {"item/started", "item/completed"}:
                if (params.get("item") or {}).get("type") in _NON_TASK_ITEMS:
                    raise CodexProtocolError("Codex used a non-task tool")
                if method == "item/started":
                    protocol.started_item(params.get("item") or {}, allowed)
            elif method == "error" and not params.get("willRetry", False):
                raise CodexProtocolError(str(params.get("error", "Codex runtime error")))
            elif method and "id" in message:
                connection.send({"id": message["id"], "error": {
                    "code": -32601, "message": "Only NextEval dynamic tools are permitted"}})
                raise CodexProtocolError("Unexpected Codex server request")
            while pending_calls and protocol.resolve(pending_calls[0][0]["params"]) is not None:
                report["tool_protocol"] = protocol.receipt()
                execute(pending_calls.popleft()[0])
                if gateway.done:
                    connection.interrupt(thread_id, current_turn)
                    report["stop"] = "completed"
                    return
                if (self.max_turns is not None and report["assistant_messages"] >= self.max_turns
                        and all(executed.executed(cid) for cid in call_responses)):
                    connection.interrupt(thread_id, current_turn)
                    report["stop"] = "turn-limit"
                    return
