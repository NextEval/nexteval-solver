<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/nexteval-on-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/brand/nexteval-on-light.svg">
    <img alt="NextEval logo" src="docs/assets/brand/nexteval-on-light.svg" width="48" height="48">
  </picture>
  NextEval Solver
</h1>

NextEval is an agent-based solver for budget-limited derivative-free
optimization: `solve(fun, x0, options=None)`. A language-model agent selects
numerical methods, reads evidence, continues or switches methods, and decides
when to finish. A trusted environment owns objective access, validation,
function-evaluation accounting, the immutable history, and method state.

The environment provides bounded method calls: trust-region optimization
with minimum-Frobenius-norm quadratic models, line search, positive-basis
polling, coordinate search, approximate Newton steps, geometry repair, a
global polynomial surrogate, explicit hypothesis points, and the agent's own
analysis code. Every actual objective call goes through one transaction and
one ledger. Observation tools perform **no function evaluations**.

The solver treats `fun` as an opaque oracle. It does not inspect source code,
problem names, benchmark identities, known optima, or verifiers. Runtime
dependency: NumPy. Dimensions and evaluation budgets are configurable.


## Tiered autonomy (1.1.0)

`nexteval` keeps one trusted evaluation kernel (single-source ledger, hard
budget enforcement, and zero-FE diagnostics) while letting you choose the
agent's operational autonomy via `autonomy="auto" | "guided" | "hybrid" | "full"`:

- **`guided`** — structured stateful numerical campaigns and deterministic
  autopilot fallback (default for smaller / low-cost models such as `gpt-6-luna`
  and all legacy task runners).
- **`hybrid`** — persistent Python/bash workspace with closed-loop `fun(x)` over
  a sub-millisecond `AF_UNIX`/FIFO kernel bridge, plus shared `campaigns.*` and
  `monitor.report()` on the exact same ledger (default for mid-tier models such
  as `gpt-6.1-terra` and `gpt-6.1-sol`).
- **`full`** — unrestricted shell/Python workspace with automatic ledger sync
  (`ledger.snapshot()`), silent scale-aware telemetry (`monitor.report()`), and
  optional rotation-equivariant numerical utilities (`primitives`), with zero
  tool-schema tax (default for frontier models such as `gpt-6.3-astra`).

```python
import numpy as np
import nexteval as ne

def rosenbrock(x):
    return float(100.0 * (x[1] - x[0] ** 2) ** 2 + (1.0 - x[0]) ** 2)

result = ne.minimize(
    rosenbrock,
    np.array([-1.2, 1.0]),
    runner=ne.CodexWorkspaceRunner(model="gpt-6.3-astra", effort="high"),
    autonomy="auto",  # resolves to "full" for gpt-6.3-astra, "hybrid" for gpt-6.1-terra, "guided" for gpt-6-luna
    options={"maxfev": 100},
)
print(result.fun, result.nfev, result.autonomy)
```

## Install

Install the [1.1.0 release](https://github.com/NextEval/nexteval-solver/releases/tag/v1.1.0) with Python 3.10 or later:

```bash
python -m pip install https://github.com/NextEval/nexteval-solver/releases/download/v1.1.0/nexteval_solver-1.1.0-py3-none-any.whl
```

The distribution is `nexteval-solver`; the import name is `nexteval`.
Optional extras: `nexteval-solver[claude-code]` (Claude Agent SDK runner) and
`nexteval-solver[docs]`.

## Quick start

Configure an Anthropic-compatible provider using `ANTHROPIC_BASE_URL`,
`ANTHROPIC_AUTH_TOKEN` (or `ANTHROPIC_API_KEY`), and `ANTHROPIC_MODEL`.
Do not put credentials in committed model specifications.

```python
import numpy as np
from nexteval import solve

result = solve(
    lambda x: float(x @ x),
    np.array([2.0, -1.0, 0.5]),
    options={"model": "env", "maxfev": 80, "seed": 7, "trace": "off"},
)
print(result.fun, result.nfev, result.status)
print(result.runner_report["fallback"])  # whether the autopilot completed the run
```

A model client or provider specification can replace `"env"`. Missing model
configuration is an error **before evaluating the objective**.

## Paper configuration (the default)

The defaults of `solve()` and `minimize()` are the configuration used in the
paper. NextEval Solver 1.0 has one toolset, the shared decision space (toolset
identifier `nexteval.toolset/1`), and one prompt, `task-shared/1`.

| Component | Default | Meaning |
|---|---|---|
| Toolset | `nexteval.toolset/1` | The shared decision space: the agent and the autopilot act on the same tools with the same parameters. Catalog `1.0`, [tool catalog](docs/tool-catalog.md). |
| Prompt | `task-shared/1` | Lists the tools and their costs, documents the autopilot as one reference strategy, and prescribes no plan. |
| Runner | `FallbackRunner(NativeToolRunner(prompt_version="task-shared/1"))` | When the agent session raises, reports an error or a timeout, or stops without `finalize` while budget remains, the autopilot spends the rest from the current ledger in the same run. |
| Fallback policy | textbook-default autopilot (reported as `textbook`) | Trust-region slices of 2n+1 evaluations with the textbook defaults (initial radius 1.0, as in SciPy's COBYQA; 2n+1 interpolation points, as recommended for NEWUOA; stall limit 2n+1); a reset at the initial radius after a floor, a stall, or two method calls that spent nothing; `finalize` after six such calls in a row. |
| Tool surface | `task_tool_surface="full"`, `analysis_helpers=True` | Every task tool; `run_analysis` predefines `fit_poly` and `suggest`. |
| scipy in `run_analysis` | available when installed (`analysis_block_scipy=False`) | The experiments ran with scipy blocked; set `analysis_block_scipy=True` to reproduce that. |

The agent session ends 90 seconds (`FALLBACK_RESERVE_S`) before the run's
wall-clock limit so the fallback has time left. A `finalize` the agent chose,
or a hard limit the environment enforced, ends the run without a fallback.
The runner report records `fallback.used`, its `reason`, the number of
evaluations recorded when it started, and what it spent.

The same wiring with an external agent runtime, as in the experiments:

```python
from nexteval import CodexTaskRunner, FallbackRunner, minimize

runner = FallbackRunner(CodexTaskRunner(model="your-model", effort="medium",
                                        prompt_version="task-shared/1"))
result = minimize(
    fun, x0, runner=runner, toolset="nexteval.toolset/1",
    options={"maxfev": budget, "invalid_eval_limit": budget,
             "objective_noise": "unknown", "analysis_helpers": True,
             "task_tool_surface": "full", "analysis_block_scipy": True,
             "return_evaluation_history": True, "trace": "off"},
)
```

`ClaudeCodeTaskRunner` takes the same `prompt_version`. The experiments ran with
scipy blocked inside `run_analysis`: the code could not import it, whether or
not it was installed. `analysis_block_scipy=True` reproduces exactly that; it
does not change what the agent is told.

### Supplying your own runner

A runner passed as `minimize(..., runner=...)` is used exactly as given: it is
**not** wrapped in `FallbackRunner` automatically. To get the paper wiring,
wrap it yourself:

```python
from nexteval import ClaudeCodeTaskRunner, FallbackRunner, minimize

result = minimize(fun, x0, runner=FallbackRunner(ClaudeCodeTaskRunner(model="your-model")),
                  options={"maxfev": 100})
```

Without the wrapper, a session that fails or stops without `finalize` ends the
run with the recorded incumbent. The prompt `task-shared/1` tells the agent that
the autopilot completes such a run, so use it together with `FallbackRunner`.
A runner built without `prompt_version` uses `task-shared/1`.

### Offline check without a model

`FakeTextModel` replays scripted replies, so the default wiring can be
exercised without a provider. A model that never calls a tool ends its session
at once and the autopilot spends the budget:

```python
import numpy as np
from nexteval import FakeTextModel, solve

result = solve(
    lambda x: float((x[0] - 1.0) ** 2 + 3.0 * (x[1] + 0.5) ** 2),
    np.array([3.0, 2.0]),
    options={"model": FakeTextModel(["no tool call"]), "maxfev": 40, "trace": "off"},
)
print(result.nfev, result.fun, result.runner_report["fallback"]["reason"])
```

## Settings

One agent task owns the solve: its runner manages the conversation and
chooses tools until it finalizes or a limit ends the run. A persistent task
still has model and tool turns inside its harness; it is not one inference
request. A tool call is not necessarily one function evaluation: reads
evaluate nothing, and a numerical action may evaluate several points.

| Setting | Meaning |
|---|---|
| `model` | Model client, provider specification, or environment-based client. |
| `runner_options` | Built-in task runner settings such as `max_tokens`, `temperature`, `compaction`, `retry`, and `prompt_version`. |
| `toolset` | `nexteval.toolset/1`, the default and only toolset. |
| `maxfev` | Actual objective-call budget, including failed calls and the initial point. |
| `max_evals_per_method_call` | Limit for one numerical method call; `None` removes this local cap. |
| `model_call_limit`, `model_token_limit` | Separate limits on metered model activity. |
| `task_max_tool_calls` | Task gateway call limit, including reads. |
| `wall_time_limit_s` | Cooperative deadline; does not forcibly interrupt a blocking user function. |
| `trace` | `off`, `summary`, `trajectory`, `debug`, or `develop`. |
| `return_evaluation_history` | Return the objective ledger, not the agent conversation. |

The in-memory evaluation ledger is always enabled. Persistent tracing is
opt-in and no files are written with `trace="off"`. The complete list is in
the [options reference](docs/options.md).

## Integrating an agent

The low-level signature retains the numerical convention
`minimize(fun, x0, args=(), *, ..., options=None)`:

```python
from nexteval import AnthropicCompatClient, FallbackRunner, NativeToolRunner, minimize

result = minimize(
    fun, x0,
    runner=FallbackRunner(NativeToolRunner(max_tokens=4096)),
    model=AnthropicCompatClient(),
    options={"maxfev": 100},
)
```

A custom `runner.run(task, gateway)` owns one complete task; it is the
extension point for agent harnesses. External harnesses can manage their own
authenticated transport; adding a vendor name alone does not establish
compatibility. See [support matrix](docs/support-matrix.md) and
[interop boundaries](docs/interop-threat-model.md).

Recovery inside an agent session is event-driven: an invalid action is refused
with a structured error and spends no evaluation, so the agent can correct
it, and transient provider failures may be retried. Without `FallbackRunner` (a supplied runner used as given),
authentication or usage-limit errors and hard limits return the recorded
incumbent without a numerical takeover. After an explicit `finalize` the
solver makes no further evaluation.

## Reading results

`nfev == ledger_length` counts real objective calls. Cache hits consume
nothing; exceptions and nonfinite values remain recorded. The returned point
is the best valid recorded observation.

Use `model_request_count`, `gateway_call_count`, `method_step_count` and the
other counters for their distinct scopes; `runner_report["fallback"]` says
whether the autopilot completed the run. `agent_calls` and `tool_calls`
are coarse counters, not counts of LLM requests.

A successful termination is not automatically a fair completed benchmark
trial. Inspect `status`, `runner_error`, `completion_quality`, and
`comparable_under_budget`; keep infrastructure failures separate from
optimization outcomes.

## Documentation

See [architecture](docs/architecture.md), [task contract](docs/task-agent.md),
[tool catalog](docs/tool-catalog.md),
[initial-evaluation recovery](docs/initial-evaluation-recovery.md), and the
[changelog](CHANGELOG.md).

## Citation and license

For the method and experiments, see [NextEval: An Agent-Based Solver and Benchmark for Derivative-Free Optimization](https://arxiv.org/abs/2610.36553).
The release updates the toolset label and some model-facing documentation.
The reported model runs predate these edits and were not rerun for this release.

Citation metadata is in [CITATION.cff](CITATION.cff). NextEval Solver is
released under the [Apache License 2.0](LICENSE).
