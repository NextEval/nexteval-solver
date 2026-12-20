#!/usr/bin/env python3
"""Generate the public SolverOptions reference from the dataclass definition."""

from __future__ import annotations

import argparse
from dataclasses import fields
from pathlib import Path
from typing import Any

from nexteval.options import SolverOptions


OPTION_DOCS: dict[str, tuple[str, str]] = {
    "user_instructions": ("Execution", "Optional user guidance, shared with task runners; does not replace system instructions or relax gateway limits. Do not put credentials here; enabled traces may retain it."),
    "maxfev": ("Core budget", "Maximum number of objective-function calls."),
    "ftarget": ("Core budget", "Stop successfully once the best finite value is at or below this target."),
    "rhobeg": ("Numerical and recovery", "Initial search radius; `\"auto\"` is 1.0 (the textbook default, as in SciPy COBYQA)."),
    "rhoend": ("Numerical and recovery", "Small-radius termination threshold used by numerical campaigns."),
    "seed": ("Numerical and recovery", "Seed for reproducible internal proposal randomness."),
    "objective_noise": ("Caching and failures", "What the user declares about observation noise: `\"unknown\"` (default; claims neither determinism nor noise), `\"none\"` (deterministic observations) or `\"present\"` (noisy observations). Selects the automatic evaluation cache and the observation statement every agent receives; adds no averaging, detection or extra evaluations."),
    "cache_evaluations": ("Caching and failures", "Answer a repeated point from the ledger instead of calling the objective. `None` (default) resolves automatically: on for `objective_noise=\"none\"`, off for `\"unknown\"` and `\"present\"`. Explicit `false` always holds; explicit `true` is refused with `\"present\"` and is a warned, recorded expert override with `\"unknown\"`."),
    "cache_invalid_evaluations": ("Caching and failures", "Also cache invalid or non-finite evaluation outcomes."),
    "invalid_eval_limit": ("Caching and failures", "Invalid objective calls (non-finite values, exceptions) that end the run; `None` (default) resolves to half of `maxfev`, at least 10."),
    "initial_recovery_evals": ("Numerical and recovery", "Extra recovery evaluations allowed when the initial point is invalid."),
    "trace": ("Tracing and output", "Persistent trace preset or trace configuration."),
    "log_level": ("Tracing and output", "Printed diagnostic level, such as `\"off\"`."),
    "run_dir": ("Tracing and output", "Directory used for trace and run artifacts."),
    "return_evaluation_history": ("Tracing and output", "Include the evaluated history in the returned result."),
    "max_step_multiplier": ("Numerical and recovery", "Upper multiplier limiting proposed step sizes relative to the current scale."),
    "model_call_limit": ("Model and runner", "Strict limit on provider/model requests."),
    "model_token_limit": ("Model and runner", "Strict token-meter limit when supported by the provider adapter."),
    "radius_policy": ("Numerical and recovery", "Radius update rules; `\"auto\"` is the ratio test with a hold for explicit hypothesis points (`trust-region-hypothesis-hold`, the only policy)."),
    "rhoend_restarts": ("Numerical and recovery", "Number of allowed radius-policy restarts after a campaign reaches `rhoend`."),
    "memory_max_entries": ("Session and memory", "Maximum persistent memory entries retained for one task."),
    "memory_max_chars": ("Session and memory", "Maximum total characters retained in task memory."),
    "memory_max_entry_chars": ("Session and memory", "Maximum characters retained in one memory entry."),
    "task_max_tool_calls": ("Task-agent episode", "Maximum tool calls in one whole-session task episode."),
    "max_read_result_chars": ("Task-agent episode", "Maximum cumulative serialized read-result characters accepted by one task episode; `None` (default) resolves to `max(200000, 2000 * maxfev)`, so the allowance grows with the number of decisions a budget supports. Exhaustion refuses reads, never actions."),
    "wall_time_limit_s": ("Task-agent episode", "Cooperative wall-clock limit for one task episode, in seconds."),
    "task_action_surface": ("Task-agent episode", "Action surface exposed to the task agent, such as `\"generic\"`."),
    "task_tool_surface": ("Task-agent episode", "Which tools a task runner is handed: `\"full\"`, every task tool (the only surface). Recorded as `tool_surface` in the summary."),
    "param_coercion": ("Task-agent episode", "Lossless tool-parameter coercion mode (`\"lossless\"` or `\"strict\"`)."),
    "max_evals_per_method_call": ("Campaigns and tools", "Per-campaign evaluation cap used by built-in campaign tools."),
    "model": ("Model and runner", "Model/provider specification used by the built-in task runner."),
    "runner_options": ("Model and runner", "Settings of the built-in task runner (passed to `NativeToolRunner`); refused together with a supplied runner."),
    "toolset": ("Campaigns and tools", "Catalog-backed numerical toolset exposed to the agent; `None` resolves to `nexteval.toolset/1`, the only toolset of NextEval Solver 1.0."),
    "analysis_helpers": ("Campaigns and tools", "Predefine `fit_poly` and `suggest` in the `run_analysis` process and name them in the ANALYSIS paragraph (instructions `nexteval.task-instructions/1+helpers`) and the `run_analysis` manual (catalog `1.0`). `false` defines neither name (calling one is a `NameError`) and delivers catalog `1.0-nohelpers`. Recorded in the manifest, task description and summary."),
    "analysis_block_scipy": ("Campaigns and tools", "Make scipy unavailable to `run_analysis` code even when it is installed (not imported, and importing it is refused). `false` (default): available when installed. The paper experiments ran with it blocked; the agent's instructions do not change."),
    "include_tool_readiness": ("Session and memory", "Include kernel-derived tool-readiness diagnostics in state observations."),
    "autonomy": ("Execution", "Autonomy tier for workspace-capable runners: `\"auto\"` (default; selects from runner capabilities and calibrated model tier), `\"guided\"` (structured campaign tools), `\"hybrid\"` (persistent workspace + shared campaigns), or `\"full\"` (unrestricted workspace + ledger/monitor assistance)."),
    "workspace_assistance": ("Execution", "Assistance surface mounted into workspace modes (`\"hybrid\"` / `\"full\"`): `\"ledger\"` (trusted accounting and synced history), `\"monitor\"` (+ silent scale-aware diagnostics), or `\"primitives\"` (default; + four optional rotation-equivariant numerical utilities)."),
    "workspace_fallback": ("Execution", "Opt-in deterministic autopilot fallback after a workspace session times out or errors with evaluation budget remaining (`false` by default for clean attribution)."),
}


def _format_default(value: Any) -> str:
    if value is None:
        return "`None`"
    if isinstance(value, bool):
        return f"`{str(value).lower()}`"
    if isinstance(value, str):
        return f"`{value}`"
    return f"`{value!r}`"


def render() -> str:
    option_fields = [field.name for field in fields(SolverOptions)]
    missing = sorted(set(option_fields) - set(OPTION_DOCS))
    extra = sorted(set(OPTION_DOCS) - set(option_fields))
    if missing or extra:
        raise SystemExit(f"option documentation mismatch: missing={missing}, extra={extra}")

    defaults = SolverOptions()
    groups: dict[str, list[str]] = {}
    for name in option_fields:
        group, _ = OPTION_DOCS[name]
        groups.setdefault(group, []).append(name)

    preferred_order = [
        "Execution",
        "Core budget",
        "Numerical and recovery",
        "Caching and failures",
        "Tracing and output",
        "Model and runner",
        "Task-agent episode",
        "Session and memory",
        "Campaigns and tools",
    ]
    lines = [
        "<!-- GENERATED FILE. DO NOT EDIT. Run `python tools/generate_options_reference.py --write`. -->",
        "# Solver options",
        "",
        "`SolverOptions` is the stable configuration object accepted by `nexteval.solve` and `nexteval.minimize`. The defaults below are generated from the public dataclass so this page cannot silently drift from the code.",
        "",
        "Unknown keyword arguments are rejected by the dataclass constructor. Values shown here are defaults, not hard limits imposed by the research benchmark.",
        "",
    ]
    for group in preferred_order:
        lines.extend([f"## {group}", "", "| Option | Default | Description |", "| --- | ---: | --- |"])
        for name in groups.get(group, []):
            _, description = OPTION_DOCS[name]
            lines.append(f"| `{name}` | {_format_default(getattr(defaults, name))} | {description} |")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="write docs/options.md")
    parser.add_argument("--check", action="store_true", help="fail if docs/options.md is stale")
    args = parser.parse_args()
    if args.write == args.check:
        parser.error("choose exactly one of --write or --check")
    expected = render()
    target = Path(__file__).resolve().parents[1] / "docs" / "options.md"
    if args.write:
        target.write_text(expected + "\n", encoding="utf-8")
        return 0
    actual = target.read_text(encoding="utf-8") if target.exists() else ""
    if actual != expected + "\n":
        raise SystemExit(f"{target} is stale; run tools/generate_options_reference.py --write")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
