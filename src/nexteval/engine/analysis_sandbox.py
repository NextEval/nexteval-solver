"""Agent-written analysis code, run in a separate restricted Python process.

The code receives a read-only copy of the evaluation ledger and may return
candidate points; it never touches the objective or kernel state. Isolation is
best effort, not an OS sandbox: the child runs as the same user with a cleared
environment and a fresh working directory, ``-I`` (no PYTHONPATH, user site or
script directory), CPU, file-size and (on Linux) address-space limits, a wall
timeout, and an audit hook installed after numpy/scipy are imported that refuses
file writes, reads outside the interpreter's own installation, sockets,
subprocesses, threads, ctypes and process control. A determined attacker with a
native-code escape is out of scope; the trusted kernel validates every returned
candidate like any other point.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

#: Executed in the analysis process before the agent's code when helpers are
#: on; it defines ``fit_poly`` and ``suggest`` there
#: (``engine/analysis_helpers.py``).
HELPERS_SOURCE = Path(__file__).with_name("analysis_helpers.py").read_text(encoding="utf-8")
MAX_CODE_CHARS = 20_000
MAX_CANDIDATES = 20
MAX_OUTPUT_CHARS = 8_000
DEFAULT_TIMEOUT_S = 10.0
MEMORY_LIMIT_BYTES = 2 * 1024**3
#: Wall time allowed beyond ``timeout_s``: a cold import of numpy and scipy
#: took up to 8 s on macOS; the CPU limit starts after the imports.
IMPORT_HEADROOM_S = 20.0
#: The child's reply is the last line after this marker; anything the code
#: wrote to the real stdout comes before it.
_MARK = "\n@@nexteval-analysis-result@@"

_RUNNER = r'''
import io, json, math, sys, traceback
payload = json.loads(sys.stdin.buffer.read())
import numpy as np
try:
    import scipy, scipy.optimize, scipy.linalg, scipy.interpolate, scipy.spatial, scipy.stats
except Exception:
    scipy = None
import itertools, functools, collections, statistics, random, heapq, bisect, fractions, decimal
import resource
usage = resource.getrusage(resource.RUSAGE_SELF)
limit = int(usage.ru_utime + usage.ru_stime) + int(payload["cpu_s"])
resource.setrlimit(resource.RLIMIT_CPU, (limit, limit + 1))
resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
try:
    resource.setrlimit(resource.RLIMIT_AS, (payload["memory"], payload["memory"]))
except (ValueError, OSError):
    pass

def frozen(values, dtype=float):
    array = np.array(values, dtype=dtype)
    array.setflags(write=False)
    return array

data = payload["data"]
n = int(data["n"])
X = frozen(data["X"]).reshape(-1, n)
F = frozen([math.nan if v is None else v for v in data["F"]])
namespace = {
    "__name__": "__analysis__", "np": np, "numpy": np, "scipy": scipy, "math": math,
    "X": X, "F": F, "valid": frozen(data["valid"], bool), "tools": tuple(data["tools"]),
    "x0": frozen(data["x0"]), "x_best": frozen(data["x_best"]), "f_best": float(data["f_best"]),
    "n": n, "budget_total": int(data["budget_total"]), "budget_used": int(data["budget_used"]),
    "budget_remaining": int(data["budget_remaining"]), "search_scale": float(data["search_scale"]),
    "max_step": float(data["max_step"]), "rng": np.random.default_rng(int(payload["seed"])),
    "candidates": None,
}
if payload["helpers"]:
    helper_space = {"__name__": "__analysis_helpers__"}
    exec(compile(payload["helpers"], "<analysis helpers>", "exec"), helper_space)
    namespace.update(helper_space["bind"](X, F, namespace["valid"], namespace["x_best"],
                                          namespace["f_best"], namespace["max_step"]))
roots = tuple(sorted({sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix}))
blocked_modules = {"socket", "ssl", "subprocess", "multiprocessing", "ctypes", "threading",
                   "_thread", "concurrent", "asyncio", "http", "urllib", "ftplib", "smtplib",
                   "telnetlib", "webbrowser", "shutil", "tempfile", "pty", "signal", "mmap",
                   "_socket", "_ssl", "_posixsubprocess", "_ctypes", "_multiprocessing", "_signal",
                   "_posixshmem", "fcntl", "termios", "resource", "faulthandler"}
blocked_events = ("socket.", "subprocess.", "os.system", "os.exec", "os.posix_spawn", "os.spawn",
                  "os.fork", "os.forkpty", "os.kill", "os.killpg", "ctypes.", "os.remove",
                  "os.rename", "os.mkdir", "os.rmdir", "os.chmod", "os.chown", "os.chdir",
                  "os.symlink", "os.link", "os.truncate", "os.putenv", "os.unsetenv",
                  "os.startfile", "_thread.start_new_thread", "shutil.", "webbrowser.", "pty.",
                  "resource.setrlimit", "sys.addaudithook", "fcntl.", "mmap.")
import os as _os
write_flags = 0
for _name in ("O_WRONLY", "O_RDWR", "O_CREAT", "O_APPEND", "O_TRUNC"):
    write_flags |= getattr(_os, _name, 0)

def refuse(event):
    raise PermissionError(f"analysis sandbox: {event} is not allowed")

def inside(path):
    try:
        text = _os.path.abspath(_os.fsdecode(path))
    except Exception:
        return False
    return text.startswith(roots)

def hook(event, args):
    if event == "open":
        path, mode, flags = args
        if isinstance(path, int):
            return
        if (mode and any(c in str(mode) for c in "wax+")) or (flags or 0) & write_flags:
            refuse("writing a file")
        if not inside(path):
            refuse(f"reading {path}")
    elif event in ("os.listdir", "os.scandir"):
        if not inside(args[0] if args and args[0] is not None else "."):
            refuse("listing a directory")
    elif event == "import":
        if str(args[0]).split(".")[0] in blocked_modules:
            refuse(f"import {args[0]}")
    elif event.startswith(blocked_events):
        refuse(event)

code = compile(payload["code"], "<analysis>", "exec")
for name in list(sys.modules):
    if name.split(".")[0] in blocked_modules:
        del sys.modules[name]
sys.addaudithook(hook)
buffer = io.StringIO()
real = sys.stdout
sys.stdout = sys.stderr = buffer
error = None
try:
    exec(code, namespace)
except BaseException as exc:
    lines = traceback.format_exception(type(exc), exc, exc.__traceback__)
    error = "".join(line for line in lines if "File \"<string>\"" not in line)[-3000:]
finally:
    sys.stdout = real
reply = {"output": buffer.getvalue(), "error": error, "scipy": scipy is not None}
if error is None:
    raw = namespace.get("candidates")
    if raw is None:
        reply["candidates"] = []
    else:
        try:
            points = np.asarray(raw, dtype=float)
            if points.ndim == 1 and points.size == n:
                points = points.reshape(1, n)
            if points.size == 0:
                points = np.zeros((0, n))
            if points.ndim != 2 or points.shape[1] != n:
                raise ValueError(f"candidates must be points of length {n}; got shape {points.shape}")
            if not np.all(np.isfinite(points)):
                raise ValueError("candidates must be finite")
            reply["candidates"] = points.tolist()
        except Exception as exc:
            reply["error"] = f"candidates: {exc}"
real.write(MARK + json.dumps(reply) + "\n")
real.flush()
'''


def _scipy_blocked(runner: str) -> str:
    """``runner`` with scipy unavailable to the code: never imported, and refused
    by the audit hook like the other blocked modules."""

    start = runner.index("try:\n    import scipy")
    end = runner.index("    scipy = None\n", start) + len("    scipy = None\n")
    runner = runner[:start] + "scipy = None\n" + runner[end:]
    return runner.replace('blocked_modules = {"socket",', 'blocked_modules = {"scipy", "socket",', 1)


#: The runner of ``analysis_block_scipy=True``.
_RUNNER_NO_SCIPY = _scipy_blocked(_RUNNER)


@dataclass(frozen=True)
class AnalysisOutcome:
    output: str
    candidates: tuple[np.ndarray, ...] = ()
    error: str | None = None
    truncated: bool = False
    seconds: float = 0.0
    scipy: bool = False
    dropped_candidates: int = 0


def ledger_data(snapshot, max_step: float) -> dict[str, Any]:
    """A plain copy of the ledger and run state for the analysis process."""

    records = list(snapshot.history.records())
    n = int(snapshot.dimension)
    xs, values, valid, tools = [], [], [], []
    for record in records:
        xs.extend(float(v) for v in np.asarray(record.x, dtype=float))
        value = record.value
        ok = record.status == "ok" and value is not None and math.isfinite(float(value))
        values.append(float(value) if ok else None)
        valid.append(bool(ok))
        tools.append(str(record.source_tool))
    x0 = list(np.asarray(records[0].x, dtype=float)) if records else [0.0] * n
    return {
        "n": n, "X": xs, "F": values, "valid": valid, "tools": tools,
        "x0": [float(v) for v in x0],
        "x_best": [float(v) for v in np.asarray(snapshot.x_best, dtype=float)],
        "f_best": float(snapshot.f_best),
        "budget_total": int(snapshot.maxfev), "budget_used": int(snapshot.nfev),
        "budget_remaining": int(snapshot.remaining), "search_scale": float(snapshot.radius),
        "max_step": float(max_step),
    }


def _child_env() -> dict[str, str]:
    env = {"PATH": os.defpath, "LANG": "C.UTF-8", "PYTHONHASHSEED": "0"}
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = "1"
    return env


def run_analysis_code(code: str, data: dict[str, Any], *, seed: int,
                      timeout_s: float = DEFAULT_TIMEOUT_S,
                      max_candidates: int = MAX_CANDIDATES,
                      helpers: bool = True, block_scipy: bool = False) -> AnalysisOutcome:
    """Run ``code`` once on ``data``; never raises for a fault of the code.
    ``helpers`` predefines ``fit_poly`` and ``suggest`` for it; ``block_scipy``
    makes scipy unavailable to it even when it is installed."""

    if not isinstance(code, str) or not code.strip():
        return AnalysisOutcome(output="", error="code is empty")
    if len(code) > MAX_CODE_CHARS:
        return AnalysisOutcome(output="", error=f"code is longer than {MAX_CODE_CHARS} characters")
    payload = json.dumps({
        "code": code, "data": data, "seed": int(seed) % 2**63,
        "helpers": HELPERS_SOURCE if helpers else "",
        "cpu_s": int(math.ceil(timeout_s)) + 1, "memory": MEMORY_LIMIT_BYTES,
    }, allow_nan=False)
    runner = (_RUNNER_NO_SCIPY if block_scipy else _RUNNER).replace("MARK + ", repr(_MARK) + " + ", 1)
    work = tempfile.mkdtemp(prefix="nexteval-analysis-")
    started = time.monotonic()
    try:
        process = subprocess.Popen(
            [sys.executable, "-I", "-B", "-c", runner], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, cwd=work, env=_child_env(), start_new_session=True)
        try:
            stdout, stderr = process.communicate(payload.encode(), timeout=timeout_s + IMPORT_HEADROOM_S)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.communicate()
            return AnalysisOutcome(output="", error=f"the code did not finish within {timeout_s:g} s",
                                   seconds=time.monotonic() - started)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    seconds = time.monotonic() - started
    text = stdout.decode("utf-8", errors="replace")
    if _MARK not in text:
        tail = stderr.decode("utf-8", errors="replace")[-1500:]
        reason = ("the CPU-time limit was reached" if process.returncode in (-signal.SIGXCPU, -signal.SIGKILL)
                  else f"the analysis process ended without a reply (exit {process.returncode})")
        return AnalysisOutcome(output="", error=f"{reason}: {tail}".strip(), seconds=seconds)
    try:
        reply = json.loads(text.rsplit(_MARK, 1)[1].strip().splitlines()[0])
    except (ValueError, IndexError):
        return AnalysisOutcome(output="", error="the analysis process sent a malformed reply",
                               seconds=seconds)
    output = str(reply.get("output") or "")
    truncated = len(output) > MAX_OUTPUT_CHARS
    if truncated:
        output = output[:MAX_OUTPUT_CHARS // 2] + "\n...[output truncated]...\n" + output[-MAX_OUTPUT_CHARS // 2:]
    n = int(data["n"])
    error = reply.get("error")
    points: tuple[np.ndarray, ...] = ()
    if error is None:
        try:
            points = tuple(np.asarray(p, dtype=float).reshape(n) for p in reply.get("candidates") or ())
        except (TypeError, ValueError):
            error = f"candidates must be points of length {n}"
        if any(not np.all(np.isfinite(p)) for p in points):
            points, error = (), "candidates must be finite"
    dropped = max(0, len(points) - max_candidates)
    return AnalysisOutcome(output=output, candidates=points[:max_candidates],
                           error=error, truncated=truncated, seconds=seconds,
                           scipy=bool(reply.get("scipy")), dropped_candidates=dropped)
