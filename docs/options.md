<!-- GENERATED FILE. DO NOT EDIT. Run `python tools/generate_options_reference.py --write`. -->
# Solver options

`SolverOptions` is the stable configuration object accepted by `nexteval.solve` and `nexteval.minimize`. The defaults below are generated from the public dataclass so this page cannot silently drift from the code.

Unknown keyword arguments are rejected by the dataclass constructor. Values shown here are defaults, not hard limits imposed by the research benchmark.

## Execution

| Option | Default | Description |
| --- | ---: | --- |
| `user_instructions` | `None` | Optional user guidance, shared with task runners; does not replace system instructions or relax gateway limits. Do not put credentials here; enabled traces may retain it. |
| `autonomy` | `auto` | Autonomy tier for workspace-capable runners: `"auto"` (default; selects from runner capabilities and calibrated model tier), `"guided"` (structured campaign tools), `"hybrid"` (persistent workspace + shared campaigns), or `"full"` (unrestricted workspace + ledger/monitor assistance). |
| `workspace_assistance` | `primitives` | Assistance surface mounted into workspace modes (`"hybrid"` / `"full"`): `"ledger"` (trusted accounting and synced history), `"monitor"` (+ silent scale-aware diagnostics), or `"primitives"` (default; + four optional rotation-equivariant numerical utilities). |
| `workspace_fallback` | `false` | Opt-in deterministic autopilot fallback after a workspace session times out or errors with evaluation budget remaining (`false` by default for clean attribution). |

## Core budget

| Option | Default | Description |
| --- | ---: | --- |
| `maxfev` | `200` | Maximum number of objective-function calls. |
| `ftarget` | `None` | Stop successfully once the best finite value is at or below this target. |

## Numerical and recovery

| Option | Default | Description |
| --- | ---: | --- |
| `rhobeg` | `auto` | Initial search radius; `"auto"` is 1.0 (the textbook default, as in SciPy COBYQA). |
| `rhoend` | `1e-06` | Small-radius termination threshold used by numerical campaigns. |
| `seed` | `0` | Seed for reproducible internal proposal randomness. |
| `initial_recovery_evals` | `8` | Extra recovery evaluations allowed when the initial point is invalid. |
| `max_step_multiplier` | `100.0` | Upper multiplier limiting proposed step sizes relative to the current scale. |
| `radius_policy` | `auto` | Radius update rules; `"auto"` is the ratio test with a hold for explicit hypothesis points (`trust-region-hypothesis-hold`, the only policy). |
| `rhoend_restarts` | `0` | Number of allowed radius-policy restarts after a campaign reaches `rhoend`. |

## Caching and failures

| Option | Default | Description |
| --- | ---: | --- |
| `objective_noise` | `unknown` | What the user declares about observation noise: `"unknown"` (default; claims neither determinism nor noise), `"none"` (deterministic observations) or `"present"` (noisy observations). Selects the automatic evaluation cache and the observation statement every agent receives; adds no averaging, detection or extra evaluations. |
| `cache_evaluations` | `None` | Answer a repeated point from the ledger instead of calling the objective. `None` (default) resolves automatically: on for `objective_noise="none"`, off for `"unknown"` and `"present"`. Explicit `false` always holds; explicit `true` is refused with `"present"` and is a warned, recorded expert override with `"unknown"`. |
| `cache_invalid_evaluations` | `false` | Also cache invalid or non-finite evaluation outcomes. |
| `invalid_eval_limit` | `None` | Invalid objective calls (non-finite values, exceptions) that end the run; `None` (default) resolves to half of `maxfev`, at least 10. |

## Tracing and output

| Option | Default | Description |
| --- | ---: | --- |
| `trace` | `None` | Persistent trace preset or trace configuration. |
| `log_level` | `off` | Printed diagnostic level, such as `"off"`. |
| `run_dir` | `runs` | Directory used for trace and run artifacts. |
| `return_evaluation_history` | `false` | Include the evaluated history in the returned result. |

## Model and runner

| Option | Default | Description |
| --- | ---: | --- |
| `model_call_limit` | `None` | Strict limit on provider/model requests. |
| `model_token_limit` | `None` | Strict token-meter limit when supported by the provider adapter. |
| `model` | `None` | Model/provider specification used by the built-in task runner. |
| `runner_options` | `None` | Settings of the built-in task runner (passed to `NativeToolRunner`); refused together with a supplied runner. |

## Task-agent episode

| Option | Default | Description |
| --- | ---: | --- |
| `task_max_tool_calls` | `200` | Maximum tool calls in one whole-session task episode. |
| `max_read_result_chars` | `None` | Maximum cumulative serialized read-result characters accepted by one task episode; `None` (default) resolves to `max(200000, 2000 * maxfev)`, so the allowance grows with the number of decisions a budget supports. Exhaustion refuses reads, never actions. |
| `wall_time_limit_s` | `None` | Cooperative wall-clock limit for one task episode, in seconds. |
| `task_action_surface` | `generic` | Action surface exposed to the task agent, such as `"generic"`. |
| `task_tool_surface` | `full` | Which tools a task runner is handed: `"full"`, every task tool (the only surface). Recorded as `tool_surface` in the summary. |
| `param_coercion` | `lossless` | Lossless tool-parameter coercion mode (`"lossless"` or `"strict"`). |

## Session and memory

| Option | Default | Description |
| --- | ---: | --- |
| `memory_max_entries` | `16` | Maximum persistent memory entries retained for one task. |
| `memory_max_chars` | `4000` | Maximum total characters retained in task memory. |
| `memory_max_entry_chars` | `500` | Maximum characters retained in one memory entry. |
| `include_tool_readiness` | `false` | Include kernel-derived tool-readiness diagnostics in state observations. |

## Campaigns and tools

| Option | Default | Description |
| --- | ---: | --- |
| `max_evals_per_method_call` | `40` | Per-campaign evaluation cap used by built-in campaign tools. |
| `toolset` | `None` | Catalog-backed numerical toolset exposed to the agent; `None` resolves to `nexteval.toolset/1`, the only toolset of NextEval Solver 1.0. |
| `analysis_helpers` | `true` | Predefine `fit_poly` and `suggest` in the `run_analysis` process and name them in the ANALYSIS paragraph (instructions `nexteval.task-instructions/1+helpers`) and the `run_analysis` manual (catalog `1.0`). `false` defines neither name (calling one is a `NameError`) and delivers catalog `1.0-nohelpers`. Recorded in the manifest, task description and summary. |
| `analysis_block_scipy` | `false` | Make scipy unavailable to `run_analysis` code even when it is installed (not imported, and importing it is refused). `false` (default): available when installed. The paper experiments ran with it blocked; the agent's instructions do not change. |

