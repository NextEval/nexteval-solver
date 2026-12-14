# Support matrix

What this release is known to run, what it is expected to run, and what it does
not support. A row is **verified** only when a test in this repository or a
recorded check establishes it; everything else is marked as what it is. An
unsupported configuration must fail with a named error rather than degrade
quietly — where that is enforced, the enforcing check is named.

The whole-task runtime profiles and real-CLI tests are maintained in
[pinned agent runtimes](runtime-compatibility.md). Re-run the wire gate for every
runtime upgrade, including patch releases; a version range is not evidence
of compatibility.

## Execution

One mode: a task episode under contract `nexteval.task-agent/2`, in which one
runner invocation spans the solve (`solve(...)`, or `minimize(runner=...)`).
Model and toolset settings can be supplied through the options mapping or the
corresponding keyword, but conflicting sources are rejected before objective
evaluation. See `tests/test_solve_api.py::ConfigurationTests`.

## Strategists

| Strategist | Status | Model calls | Notes |
|---|---|---|---|
| `NativeToolRunner` (the built-in runner, inside `FallbackRunner` by default) | **verified offline** against `FakeTextModel` | metered, hard-capped by `model_call_limit` | requires tool calling; also exported as `ToolCallingTaskRunner` |
| `AutopilotRunner` (the fallback policy) | **verified offline**; bit-identical to the recorded model-free reference runs | none | deterministic; not an agent |

**A model that never issues a tool call is not a measurement.** If the provider
cannot emit native tool calls, is misconfigured, or replies in prose, the
runner finalizes on its behalf and the episode is reported as **status 12,
`success=False`**, not as an early stop
(`tests/test_finalize_classification.py::EmptyEpisodeTests`). Check `status`
and `comparable_under_budget` before treating any episode as a result.

## Providers

Credentials are read from the environment only. A model spec may never carry
one: credential-named keys are refused at resolution at **every depth**, not
just the top level (`nexteval.models.spec.build_model`), and the run manifest removes them
again regardless of how the spec was built, recording
`model_spec_redacted_keys`.

Both shipped clients declare `native_tool_calls` in `describe()`. A client
that declares `False` is refused by `NativeToolRunner` **before the first
metered call**; a client that says nothing is treated as unknown and allowed,
so third-party `TextModel`s keep working.

| Provider | Status | Configuration |
|---|---|---|
| `anthropic-compat` | **verified offline**; the client is standard-library only, no SDK | `ANTHROPIC_BASE_URL`, `ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_MODEL` |
| `openai-compat` | **verified offline**, including native tool calls in both directions and multi-turn call/result ids | `base_url`, `model`, `extra_body`, … |
| `azure-openai` | **verified offline** against the Azure REST wire contract | `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT`, `AZURE_OPENAI_API_VERSION`, `AZURE_OPENAI_API_KEY` |
| `fake` | **verified** — the deterministic client CI runs on | `{"provider": "fake", "replies": [...]}` |
| anything else | **unsupported, fails explicitly**: `Unknown model provider` at resolution, before any spawn or paid call | — |

Live provider conformance is **not** covered by the suite: CI runs entirely
offline. Any claim about a specific deployment's behaviour needs its own
recorded run.

## External agent runtimes

### Whole-task Claude Code runner

| Runner | Harness | Isolation class | Status |
|---|---|---|---|
| `ClaudeCodeTaskRunner` (optional `claude-code` extra) | `claude-code-agent-sdk-mcp` `nexteval/4`, idle policy `same-session-correction/1` | `trusted-external-harness` — the CLI inherits the parent environment and runs unconfined; only the model's tools are restricted | **verified offline** against a fake SDK (`tests/test_claude_task_runner.py`); **verified on loopback** with the real SDK and its bundled CLI (`tests/test_claude_wire.py`, opt-in): claude-agent-sdk 0.2.158 / Claude Code 2.1.280 in this repository's run, 0.2.152 / 2.1.259 in the coordinator's earlier run. Live provider behaviour (auth, effort, thinking, model identity) remains **unverified** |

The runner refuses invalid configuration in `preflight` before the initial
evaluation (missing SDK, unsupported effort per the installed SDK, missing
`env_from` source, unusable `cli_path`, running event loop), checks the exact
registered tool set in both directions, corrects a text-only reply once per
idle streak in the same session, gates turn boundaries by tool-use id, and
derives its session deadline from the remaining global wall budget. See
[agent configuration](agent-configuration.md).

| Harness | Status |
|---|---|
| `CodexTaskRunner` | **verified offline and on loopback** with pinned codex-cli 0.154.0/0.156.1 (`tests/test_codex_task_runner.py`, `tests/test_codex_wire.py`). Direct calls and Code Mode exec/wait are covered; the full NextEval catalog is observed at the fake model endpoint. CI tests both profiles on Linux; local receipts cover macOS. Live provider access is unverified; Windows unsupported. Registration and exact nested parent IDs unavailable from app-server remain unknown, not assumed. See [Codex guide](codex-task-runner.md). |

## Toolsets

| Name | Status |
|---|---|
| `nexteval.toolset/1` | **verified offline** — the default and only toolset of NextEval Solver 1.0: the shared decision space, with `FallbackRunner` around the built-in task runner |
| anything else | **unsupported, fails explicitly** at `resolve_toolset` |

## Platform

| | |
|---|---|
| Python | `>=3.10`; CI runs 3.10 and 3.12. The offline suite has also been run on Python 3.13 (macOS) |
| Core runtime dependencies | NumPy; `tomli` on Python 3.10 |
| OS | **Linux and macOS**: the full offline suite passes on both (macOS checked on Python 3.13). **Windows: untested** — the external runtimes and the `run_analysis` process use POSIX process semantics and are the most likely place a difference shows. Passing offline tests on an OS is not CLI or provider conformance on it; those remain unverified everywhere |
| Filesystem | `solve()` writes nothing unless a trace tier is requested |

## Verification status

| Item | State |
|---|---|
| **License** | Apache-2.0 in `LICENSE`, with package metadata and wheel inclusion. |
| CLI protocol conformance | Whole-task pinned profiles have real-CLI fake-provider gates. |
| Live provider conformance | Unverified. CI is entirely offline. |
| Windows | Deferred and intentionally not part of the `1.0.0` support claim. |

## Intended scope

Shipped defaults and tool guidance are intended for roughly 1–50 variables and
budgets up to a few hundred evaluations. **That is guidance, not a capability
limit**: no code rejects a larger dimension or budget, and `n >= 1` with any
explicit `maxfev` is accepted. The paper reports problems with n <= 20.
