"""Version pins and runtime receipts shared by external task adapters.

Keep vendor event handling in its protocol module. This module only validates
explicit version pins and reports which known installation profile matched.
An installed version match is not a live model/provider certification.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from collections.abc import Mapping
from importlib.resources import files
from pathlib import Path


def runtime_profiles():
    return json.loads(files("nexteval.interop").joinpath("runtime_versions.json").read_text())


def validate_runtime_pins(value, *, components):
    if value is None:
        return {}
    if not isinstance(value, Mapping) or set(value) - set(components):
        raise ValueError(f"runtime_versions must map only {', '.join(components)} to exact versions")
    for version in value.values():
        if not isinstance(version, str) or re.fullmatch(r"\d+\.\d+\.\d+", version) is None:
            raise ValueError("runtime_versions requires exact stable x.y.z versions")
    return dict(value)


def runtime_receipt(harness, observed, expected):
    for component, version in expected.items():
        if observed.get(component) != version:
            raise ValueError(
                f"{harness} {component} version mismatch: expected {version}, "
                f"observed {observed.get(component)!r}. Install the pinned runtime.")
    profiles = runtime_profiles()
    matches = [name for name, profile in profiles.items() if isinstance(profile, dict)
               and profile.get(harness) == observed]
    return {"schema": profiles["schema"], "observed": dict(observed),
            "expected": dict(expected), "matched_profiles": matches,
            "version_profile_matched": bool(matches), "live_provider_verified": False}


def claude_runtime(sdk, cli_path, env, sdk_version, expected):
    # Match the SDK's documented bundled-CLI preference, without importing its
    # private transport implementation. An explicit cli_path always wins.
    candidate = cli_path
    if candidate is None and getattr(sdk, "__file__", None):
        bundled = Path(sdk.__file__).parent / "_bundled" / "claude"
        if bundled.is_file():
            candidate = str(bundled)
    if candidate is None:
        candidate = shutil.which("claude", path=env.get("PATH"))
    if not candidate:
        raise ValueError("Claude Code CLI not found; install the pinned claude-code extra")
    result = subprocess.run([candidate, "--version"], capture_output=True,
                            text=True, env=env, timeout=10, check=False)
    match = re.fullmatch(r"(\d+\.\d+\.\d+)(?: \(Claude Code\))?", result.stdout.strip())
    if result.returncode or match is None:
        raise ValueError("cli_path did not provide a Claude Code version receipt")
    receipt = runtime_receipt("claude-code", {"sdk": sdk_version, "cli": match[1]}, expected)
    return str(Path(candidate).resolve()), receipt
