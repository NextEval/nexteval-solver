# Public API

## `solve`

```python
solve(fun, x0, options=None) -> DFOResult
```

Canonical entry point for an opaque scalar objective. `fun` must accept a
one-dimensional NumPy array and return a scalar. `x0` must be a finite
one-dimensional NumPy array. `options` is a mapping or `SolverOptions`.

`solve` runs one whole-session task with the paper configuration: the
built-in runner (prompt `task-shared/1`) wrapped in `FallbackRunner`, on the
solver's single toolset (toolset identifier `nexteval.toolset/1`). Supply a
model configuration for the built-in runner. Use `minimize(..., runner=...)`
to connect an external harness.

## `minimize`

```python
minimize(
    fun, x0, args=(), *, model=None, toolset=None, runner=None, options=None,
) -> DFOResult
```

Lower-level composition entry point. Without `runner`, it runs the same
default as `solve`. A supplied `runner` owns the whole task and is used
exactly as given (wrap it in `FallbackRunner` for the paper wiring).
`toolset` is `"nexteval.toolset/1"`, the default and only toolset. Conflicting
selections fail before the objective is evaluated.

## `DFOResult`

`DFOResult` is a dictionary with attribute access, similar to
`scipy.optimize.OptimizeResult`. Common fields include:

| field | meaning |
|---|---|
| `x` | best recorded point returned by the kernel |
| `fun` | objective value at `x` |
| `nfev` | actual objective calls recorded in the ledger |
| `success` | solver completion flag; inspect the quality fields as well |
| `status` | numeric termination status |
| `message` | human-readable termination message |
| `history` | optional history when `return_evaluation_history=True` |
| `runner_report` | task-agent completion and transport report, if applicable |
| `completion_quality` | complete, early-stop, or degraded-protocol classification |
| `comparable_under_budget` | whether the episode passed the protocol/budget gate |
| `trace_path` | trace location when persistent tracing is enabled |

The exact result keys are intentionally preserved as a mapping so new audit
fields can be added without breaking normal attribute access.

## Public provider clients

The root package exports `AnthropicCompatClient`, `OpenAICompatClient`,
`AzureOpenAICompatClient`, and `FakeTextModel`, plus `ProviderConfigurationError` and
`ProviderRequestError`. The fake client is intended for tests and examples;
live provider behaviour must be validated against the provider and model ID
being used. `OpenAICompatClient` is for Bearer-authenticated
`/chat/completions` gateways; `AzureOpenAICompatClient` is for Azure's
`api-key` plus deployment URL contract.

## Public interoperability surface

`ClaudeCodeTaskRunner` supplies the optional whole-task Claude Agent SDK/MCP
adapter; `CodexTaskRunner` supplies the whole-task Codex app-server adapter.
See the [Codex guide](codex-task-runner.md) for its constructor options.
`build_task_messages`, `portable_tool_specs`,
`check_tool_registration` and `tool_schema_fingerprint` expose the shared task
inputs, the registration check and the task's schema digest for other harness
adapters; all import without the optional SDK. A runner may define
`preflight(settings)`, which the kernel calls before the initial evaluation so
an invalid configuration costs no objective call. The shared task-session
lifecycle contract (`TASK_SESSION_CONTRACT`, `IdleCorrectionPolicy`,
`TurnBoundaries`, `ExecutedCalls`, `session_deadline_s`, `session_report`
and the idle-policy constants) is exported for other whole-task harnesses.
See [Agent configuration](agent-configuration.md) for model selection,
authentication, user guidance, isolation, the lifecycle contract and the
exact verified scope.

## Model-free reference runner

`AutopilotRunner` is the kernel's deterministic strategist: it drives the same
gateway, campaign tools, ledger and stopping rules as a model-backed task
runner, and calls no model. It is exported so a benchmark harness can run the
model-free reference condition through the public `minimize(..., runner=AutopilotRunner())`
hook. No option selects it alone. Report it as a reference condition, not as
an agent result.

`FallbackRunner(agent)` wraps a task runner so that the autopilot spends the
remaining budget, in the same run, when the agent session raises, reports an
error or a timeout, or returns without `finalize`. `solve` and `minimize` wrap
their built-in runner this way (the paper configuration); a runner you supply
is used as given. The runner report's
`fallback` field records whether it ran, why, the evaluations recorded when it
started and what it spent.

