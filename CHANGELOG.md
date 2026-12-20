# Changelog

All notable changes to the public package are recorded here.

## 1.1.0

Unified trusted kernel with tiered operational autonomy (`guided`, `hybrid`,
`full`, and calibrated `auto`) while preserving full backward compatibility
with `1.0.0`.

### Tiered autonomy and workspace bridge

- Added `nexteval.autonomy` (`Autonomy`, `RunnerCapabilities`, `ResolvedAutonomy`,
  `resolve_autonomy`) and optional `autonomy=` parameter on `nexteval.minimize()`
  and `SolverOptions`.
- Added `CodexWorkspaceRunner` (`nexteval.interop.codex_workspace`) supporting
  `guided` (delegating cleanly to `CodexTaskRunner`), `hybrid` (shell/Python
  workspace + shared stateful `campaigns.*`), and `full` (unrestricted
  workspace + automatic `ledger`, silent `monitor`, and optional `primitives`).
- Added serialized `EvaluationService` and binary `nexteval.eval/1` bridge over
  both `AF_UNIX` and seccomp-safe filesystem FIFOs (~0.065 ms median latency),
  keeping the user's objective closure strictly in the trusted host process.
- Added silent, zero-FE, scale-aware `monitor.report()` (within-site relative
  noise `sigma_rel`, extreme dynamic-range detection, honest curvature and
  cross-term identifiability) and four optional rotation-equivariant numerical
  utilities (`primitives.fit`, `geometry`, `TrustRegion`, `replicates`), plus
  per-process runtime invocation telemetry (`result.telemetry`).

### Kernel hardening

- Fixed `EvaluationTransaction.commit()` to format unprintable objective
  exceptions safely before ledger append (`nfev == len(ledger)` invariant).
- Maintained O(1) incremental incumbent index and cursor slicing in
  `OptimizationHistory`.
- Enforced strict integer validation on `maxfev`, `invalid_eval_limit`, and
  `task_max_tool_calls`; guarded non-finite retries against wall deadlines and
  invalid limits; concluded `maxfev=1` initialization exhaustion cleanly with
  status `1`.

## 1.0.0

First public release. The distribution is `nexteval-solver`; the import name is
`nexteval`.

### Configuration

- One toolset, the shared decision space (toolset identifier
  `nexteval.toolset/1`), and one task prompt, `task-shared/1`; `solve()` and
  `minimize()` default to them.
- Execution: a task episode in which one runner owns the whole solve.
- The built-in task runner is wrapped in `FallbackRunner`: when the agent
  session raises, reports an error or a timeout, or returns without
  `finalize` while budget remains, the textbook-default autopilot spends the
  rest from the current ledger in the same run. A runner you supply is used as
  given.

### Shared decision space

- The autopilot and the agent act on the same tools with the same parameters;
  `TEXTBOOK_ACTIONS` lists every call the autopilot makes, and the tests check
  that each is an agent tool whose declared schema accepts it.
- Textbook kernel defaults: initial radius 1.0 for `rhobeg="auto"` (SciPy
  COBYQA's default), `npt="auto"` is 2n+1, trust-region stall limit 2n+1, NEWUOA's
  point-drop weighting `max(0.1 delta, rho)`, with the non-finite
  re-measurement and the extreme-value guard.
- `AutopilotRunner` runs the textbook-default policy (reported as `textbook`):
  trust-region slices of 2n+1 evaluations, a reset at the initial radius
  after a floor, a stall or two method calls that spent nothing, and
  `finalize` after six such calls in a row.
- `FallbackRunner(agent)`: the report's `fallback` records whether it ran, why,
  the evaluations recorded when it started and what it spent. The agent
  session keeps `FALLBACK_RESERVE_S` (90 s) of the wall limit for it. An
  immediate fallback is the autopilot bit for bit.
- Catalog `1.0` (`1.0-nohelpers` with `analysis_helpers=False`), whose
  trust-region and Newton-jump manuals state these defaults;
  [`docs/tool-catalog.md`](docs/tool-catalog.md).
- Task instructions `nexteval.task-instructions/1`: an ANALYSIS paragraph
  that says what `run_analysis` does, and the autopilot's policy as a
  reference strategy.

### Tools and options

- Kernel method campaigns (`run_trust_region`, `run_line_search`,
  `run_poll_sweep`, `run_coordinate_search`, `newton_jump`,
  `run_geometry_rebuild`, `run_global_surrogate`), single-step catalog actions
  including `explicit_points`, and zero-evaluation reads.
- `run_analysis`: the agent's own Python on a read-only copy of every
  evaluation, in a separate restricted process (best-effort isolation, POSIX),
  with the `fit_poly` and `suggest` helpers unless `analysis_helpers=False`.
- `analysis_block_scipy` (default `False`): make scipy unavailable to
  `run_analysis` code even when it is installed, as in the paper experiments;
  the agent's instructions do not change.
- `objective_noise` (`"unknown"` by default, `"none"` or `"present"`) selects
  the automatic evaluation cache and the observation statement every agent
  receives.

### Runners and providers

- Task runners: the built-in `NativeToolRunner` (alias `ToolCallingTaskRunner`),
  `ClaudeCodeTaskRunner` (optional `claude-code` extra) and `CodexTaskRunner`,
  sharing one prompt builder, the `nexteval.task-session/1` lifecycle, turn
  attribution, replay identity and exact runtime pins.
- Provider clients over the standard library: `AnthropicCompatClient`,
  `OpenAICompatClient` and `AzureOpenAICompatClient`; truncated or unparsed
  tool calls are never dispatched.

### Packaging

- Apache-2.0 license; copyright "The NextEval Authors". Citation metadata in
  `CITATION.cff`.
- The thinking settings of `AnthropicCompatClient` are read only from
  `NEXTEVAL_THINKING`, `NEXTEVAL_THINKING_BUDGET_TOKENS`,
  `NEXTEVAL_THINKING_PURPOSES` and `NEXTEVAL_OUTPUT_RESERVE_TOKENS`.
