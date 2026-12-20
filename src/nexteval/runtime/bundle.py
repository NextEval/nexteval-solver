"""Assemble the workspace-facing ``nexteval_runtime`` import shim.

True ablation enforcement: unavailable modules (e.g., ``monitor`` in ``ledger``
mode, ``primitives`` in ``monitor`` mode, ``campaigns`` in ``full`` mode) are
omitted completely from the generated module rather than merely unmentioned.
"""
from __future__ import annotations

from pathlib import Path


def write_workspace_runtime(
    target_dir: str | Path,
    *,
    assistance: str = "monitor",
    allow_campaigns: bool = False,
    expose_oracle_compat: bool = False,
) -> Path:
    """Write ``nexteval_runtime.py`` (and optional ``oracle_client.py`` shim) into ``target_dir``."""
    out_dir = Path(target_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    exports = ["fun", "x0", "maxfun", "ledger", "BudgetExhausted", "EpisodeTerminated"]
    lines = [
        '"""Workspace runtime bridge for NextEval Solver 2.0."""',
        "from __future__ import annotations",
        "import os",
        "from nexteval.runtime.client import BridgeClient, BudgetExhausted, EpisodeTerminated",
        "from nexteval.runtime.ledger import Ledger",
        "",
        '_SOCK = os.environ.get("NEXTEVAL_SOCKET")',
        "if not _SOCK:",
        '    raise RuntimeError("NEXTEVAL_SOCKET is not configured")',
        "_client = BridgeClient(_SOCK)",
        "fun = _client.evaluate_point",
        "x0 = _client.x0",
        "maxfun = _client.maxfun",
        "ledger = Ledger(_client)",
    ]
    if assistance in ("monitor", "primitives"):
        lines.extend([
            "from nexteval.runtime.monitor import Monitor",
            "monitor = Monitor(ledger)",
        ])
        exports.append("monitor")
    if assistance == "primitives":
        lines.extend([
            "from nexteval.runtime import primitives",
        ])
        exports.append("primitives")
    if allow_campaigns:
        lines.extend([
            "from nexteval.runtime.campaigns import Campaigns",
            "campaigns = Campaigns(_client)",
        ])
        exports.append("campaigns")
    lines.append(f"__all__ = {exports!r}")
    runtime_path = out_dir / "nexteval_runtime.py"
    runtime_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if expose_oracle_compat:
        compat_lines = [
            '"""Compatibility oracle_client shim backed by the same trusted AF_UNIX kernel."""',
            "from __future__ import annotations",
            "import os, sys",
            "from nexteval.runtime.client import BridgeClient, BudgetExhausted, EpisodeTerminated",
            '_SOCK = os.environ.get("NEXTEVAL_SOCKET")',
            "if not _SOCK:",
            '    raise RuntimeError("NEXTEVAL_SOCKET is not configured")',
            "_client = BridgeClient(_SOCK)",
            "x0 = _client.x0.tolist()",
            "maxfun = _client.maxfun",
            "_last_val = float('nan')",
            "_over = 0",
            "def fun(x):",
            "    global _last_val, _over",
            "    try:",
            "        val = _client.evaluate_point(x)",
            "        _last_val = val",
            "        return val",
            "    except BudgetExhausted:",
            "        _over += 1",
            "        if _over == 1:",
            '            print(f"Budget exhausted ({maxfun} evaluations). Returning last observation.", file=sys.stderr)',
            "        if _over > maxfun:",
            '            raise StopIteration("Objective-call limit exceeded (2 * maxfun).")',
            "        return _last_val",
            '__all__ = ["fun", "x0", "maxfun"]',
        ]
        (out_dir / "oracle_client.py").write_text("\n".join(compat_lines) + "\n", encoding="utf-8")

    return runtime_path
