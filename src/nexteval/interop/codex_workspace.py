"""Full/Hybrid Codex workspace runner (Solver 2.0).

Grants the Codex agent real shell, Python, scientific libraries, and a
persistent per-run workspace while keeping the user's objective callable
strictly inside the trusted host process behind the AF_UNIX bridge.

When resolved autonomy is ``"guided"``, cleanly delegates to the v1
:class:`~nexteval.interop.codex_task.CodexTaskRunner` without modification.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping

from nexteval.autonomy import RunnerCapabilities
from nexteval.interop.codex_task import CodexTaskRunner
from nexteval.runtime.bundle import write_workspace_runtime

WORKSPACE_PROMPT_VERSION = "workspace-neutral/2"


def build_workspace_prompt(
    spec: Mapping[str, Any],
    *,
    assistance: str,
    allow_campaigns: bool,
    native_compat: bool = False,
) -> str:
    """Build the concise, neutral, zero-hint prompt for workspace modes."""
    n = int(spec["dimension"])
    maxfev = int(spec["maxfev"])
    obs_stmt = str((spec.get("observation_policy") or {}).get("statement") or "")
    user_guidance = spec.get("user_instructions")

    if native_compat:
        # Exact neutral equivalent of NextEval Bench native interface for apples-to-apples A/B
        lines = [
            f"Minimize an unknown scalar function of {n} real variables.",
            f"The hard budget is {maxfev} evaluations, including the initial evaluation at x0.",
            "Solution quality throughout the run matters.",
            "",
            "You have Python, scientific libraries, bash, and a persistent workspace in the current directory.",
            "",
            "from oracle_client import fun, x0, maxfun",
            "",
            "fun(x) returns the observed value. Track your own calls and observations.",
            obs_stmt,
            "",
            "Choose your own algorithms. Use only observed evaluations to learn about the objective.",
            "The best valid observation is retained automatically. Finish when further evaluations are not worthwhile.",
        ]
    else:
        imports = ["fun", "x0", "maxfun", "ledger"]
        if assistance in ("monitor", "primitives"):
            imports.append("monitor")
        if assistance == "primitives":
            imports.append("primitives")
        if allow_campaigns:
            imports.append("campaigns")
        imp_str = ", ".join(imports)

        f0 = spec.get("f0")
        rem = int(spec.get("remaining", max(0, maxfev - 1)))
        f0_txt = f"{f0:.6g}" if isinstance(f0, (int, float)) else "non-finite"
        body = [
            f"x0 is already evaluated (eval #1, observed={f0_txt}; {rem} evaluations remaining) and stored in ledger.",
            "fun(x) evaluates a new point and records it automatically.",
            "ledger.snapshot() provides X, F, valid, best(), and remaining across scripts.",
            "Run multiple evaluation steps within a single Python script when practical. Scripts can adapt to each observation as they run.",
        ]
        if assistance in ("monitor", "primitives"):
            body.append(
                "monitor.report() is optional and consumes no evaluations. If used, consult it at phase boundaries rather than after individual evaluations."
            )
        if assistance == "primitives":
            body.append("primitives provides optional numerical utilities that never evaluate fun.")
        if allow_campaigns:
            body.append(
                "campaigns.trust_region(max_evaluations=k) (and line_search, poll_sweep, coordinate_search, "
                "geometry_rebuild, newton_jump) run stateful numerical methods against the same evaluation budget."
            )

        lines = [
            f"Minimize an unknown scalar function of {n} real variables.",
            f"The hard budget is {maxfev} evaluations, including the initial evaluation at x0.",
            "Solution quality throughout the run matters.",
            "",
            "You have Python, scientific libraries, bash, and a persistent workspace in the current directory.",
            "",
            f"from nexteval_runtime import {imp_str}",
            "",
            *body,
            "",
            obs_stmt,
            "",
            "Choose your own algorithms. Use only observed evaluations to learn about the objective.",
            "The best valid observation is retained automatically. Finish when further evaluations are not worthwhile.",
        ]

    if user_guidance:
        lines.extend(["", f"Additional guidance: {user_guidance}"])
    return "\n".join(lines)


class CodexWorkspaceRunner:
    """Autonomy-aware Codex runner supporting ``guided``, ``hybrid``, and ``full`` modes."""

    uses_external_model = True
    capabilities = RunnerCapabilities(
        supports_guided=True,
        supports_hybrid=True,
        supports_full=True,
        supports_shell=True,
    )

    def __init__(
        self,
        *,
        model: str,
        effort: str | None = "high",
        cli_path: str = "codex",
        python_executable: str | None = None,
        timeout_s: float | None = None,
        sandbox_mode: str = "workspace-write",
        native_compat: bool = False,
        keep_workspace: bool = False,
        workspace_root: str | Path | None = None,
        env_extra: Mapping[str, str] | None = None,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a nonempty string")
        self.model = model.strip()
        self.effort = effort.strip() if isinstance(effort, str) and effort.strip() else None
        self.cli_path = cli_path
        self.python_executable = python_executable
        self.timeout_s = timeout_s
        self.sandbox_mode = sandbox_mode
        self.bridge_transport = "fifo" if sandbox_mode == "workspace-write" else "unix"
        self.native_compat = bool(native_compat)
        self.keep_workspace = bool(keep_workspace)
        self.workspace_root = Path(workspace_root) if workspace_root is not None else None
        self.env_extra = dict(env_extra or {})

    def guided_delegate(self) -> CodexTaskRunner:
        """Return the v1 restricted CodexTaskRunner when autonomy resolves to ``guided``."""
        return CodexTaskRunner(
            model=self.model,
            effort=self.effort,
            cli_path=self.cli_path,
            timeout_s=self.timeout_s,
        )

    def describe(self) -> dict[str, Any]:
        return {
            "class": type(self).__name__,
            "harness_id": "codex-workspace",
            "harness_version": "nexteval/2.0",
            "model_requested": self.model,
            "effort_requested": self.effort,
            "cli_path": self.cli_path,
            "sandbox_mode": self.sandbox_mode,
            "native_compat": self.native_compat,
            "prompt_version": WORKSPACE_PROMPT_VERSION,
            "capabilities": self.capabilities.to_dict(),
        }

    def preflight(self, settings: Mapping[str, Any] | None = None) -> None:
        binary = shutil.which(self.cli_path)
        if not binary:
            raise ValueError(f"cli_path {self.cli_path!r} is not an executable Codex binary")

    def run_workspace(self, spec: Mapping[str, Any], socket_path: str) -> dict[str, Any]:
        binary = shutil.which(self.cli_path)
        if not binary:
            raise ValueError(f"cli_path {self.cli_path!r} is not executable")

        assistance = str(spec.get("workspace_assistance", "monitor"))
        allow_campaigns = bool(spec.get("allow_campaigns", False))
        prompt = build_workspace_prompt(
            spec,
            assistance=assistance,
            allow_campaigns=allow_campaigns,
            native_compat=self.native_compat,
        )

        # Effective wall timeout
        wall_rem = spec.get("wall_time_remaining_s")
        limits = [x for x in (self.timeout_s, wall_rem) if x is not None]
        eff_timeout = min(float(x) for x in limits) if limits else 600.0
        if eff_timeout <= 0.0:
            return {"stop": "wall-timeout", "returncode": -1, "elapsed_s": 0.0, "turns": 0, "tool_commands": 0, "events_count": 0, "usage": {}}

        host_root = spec.get("host_workspace_root")
        temp_created = self.workspace_root is None and not host_root
        root = (
            Path(self.workspace_root)
            if self.workspace_root is not None
            else (Path(host_root) if host_root else Path(tempfile.mkdtemp(prefix="nexteval-ws-")))
        )
        work_dir = root / "work"
        rt_dir = root / "runtime"
        work_dir.mkdir(parents=True, exist_ok=True)
        rt_dir.mkdir(parents=True, exist_ok=True)

        # Write strictly scoped runtime shim (true ablation enforcement)
        write_workspace_runtime(
            rt_dir,
            assistance=assistance,
            allow_campaigns=allow_campaigns,
            expose_oracle_compat=self.native_compat,
        )

        # Put nexteval package source on PYTHONPATH so nexteval.runtime imports cleanly
        pkg_src = str(Path(__file__).resolve().parents[2])
        # Minimal environment allowlist: never forward arbitrary host credentials to workspace subprocesses
        _ALLOW = ("PATH", "HOME", "USER", "LANG", "LC_ALL", "TERM", "TMPDIR", "CODEX_HOME",
                  "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy",
                  "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE")
        env = {k: os.environ[k] for k in _ALLOW if k in os.environ}
        env.update(self.env_extra)
        env["NEXTEVAL_SOCKET"] = str(socket_path)
        env["NEXTEVAL_TELEMETRY_DIR"] = (str(socket_path)[len("fifo://"):] if str(socket_path).startswith("fifo://") else str(Path(socket_path).parent))
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        old_pp = env.get("PYTHONPATH", "")
        pp_parts = [str(rt_dir), pkg_src] + ([old_pp] if old_pp else [])
        env["PYTHONPATH"] = os.pathsep.join(pp_parts)
        if self.python_executable:
            py_bin = str(Path(self.python_executable).resolve().parent)
            env["PATH"] = py_bin + os.pathsep + env.get("PATH", "")

        argv = [
            binary,
            "exec",
            "--skip-git-repo-check",
            "-m",
            self.model,
            "--json",
            "-C",
            str(work_dir),
        ]
        if self.sandbox_mode == "danger-full-access":
            argv.append("--dangerously-bypass-approvals-and-sandbox")
        else:
            argv.extend(["--sandbox", self.sandbox_mode])
        if self.effort:
            argv.extend(["-c", f'model_reasoning_effort="{self.effort}"'])
        argv.extend([
            "-c", 'web_search="disabled"',
            "-c", "project_doc_max_bytes=0",
            "-c", "skills.bundled.enabled=false",
            "-c", "skills.include_instructions=false",
            "-",
        ])

        started = time.monotonic()
        timed_out = False
        stdout_text = ""
        stderr_text = ""
        returncode = -1
        proc = subprocess.Popen(
            argv,
            cwd=str(work_dir),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout_text, stderr_text = proc.communicate(prompt, timeout=eff_timeout)
            returncode = int(proc.returncode)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                stdout_text, stderr_text = proc.communicate(timeout=3.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                stdout_text, stderr_text = proc.communicate()
            returncode = int(proc.returncode or -9)
        finally:
            if temp_created and not self.keep_workspace:
                shutil.rmtree(root, ignore_errors=True)

        elapsed = time.monotonic() - started
        usage = {
            "input_tokens": 0,
            "cached_input_tokens": 0,
            "output_tokens": 0,
            "reasoning_output_tokens": 0,
        }
        turns = 0
        tool_commands = 0
        adoption = {"ledger_cmds": 0, "monitor_cmds": 0, "primitives_cmds": 0, "campaigns_cmds": 0}
        final_msg = ""
        events_count = 0
        for line in (stdout_text or "").splitlines():
            line = line.strip()
            if not line or not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            events_count += 1
            etype = ev.get("type", "")
            if etype == "turn.completed":
                turns += 1
                u = ev.get("usage") or {}
                for k in usage:
                    if isinstance(u.get(k), int):
                        usage[k] += int(u[k])
            elif etype == "item.completed":
                item = ev.get("item") or {}
                itype = item.get("type", "")
                if itype == "command_execution":
                    tool_commands += 1
                    cmd_s = str(item.get("command", ""))
                    if "ledger" in cmd_s:
                        adoption["ledger_cmds"] += 1
                    if "monitor" in cmd_s:
                        adoption["monitor_cmds"] += 1
                    if "primitives" in cmd_s:
                        adoption["primitives_cmds"] += 1
                    if "campaigns" in cmd_s:
                        adoption["campaigns_cmds"] += 1
                elif itype == "agent_message" and isinstance(item.get("text"), str):
                    final_msg = item["text"][:800]

        stop = "wall-timeout" if timed_out else ("completed" if returncode == 0 else "harness-error")
        return {
            "stop": stop,
            "returncode": returncode,
            "elapsed_s": round(elapsed, 3),
            "turns": turns,
            "tool_commands": tool_commands,
            "adoption": adoption,
            "events_count": events_count,
            "usage": usage,
            "final_message": final_msg,
            "stderr_tail": (stderr_text or "")[-600:],
            "workspace_kept": str(root) if (self.keep_workspace or not temp_created) else None,
        }
