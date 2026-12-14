# Task-agent contract

Contract: `nexteval.task-agent/2`. Companions:
`docs/task-tools.md` (generated tool manual, campaign tools included),
`docs/tool-catalog.md` (generated catalog of the toolset),
`docs/architecture.md` (kernel layering).

See [deadlines and slow objectives](deadlines-and-slow-objectives.md) for
timeout-result semantics, runner cleanup responsibilities, and the proposed
event-driven waiting design for expensive evaluations.

## Contract 2: campaigns and the strategist

Contract 2 keeps everything below and adds the kernel **method campaigns**.
A campaign is a bounded run of one optimization method inside the kernel,
parameterised by the agent, reported step by step, and executed through the
same validation, transaction, radius-transition and trace path as a
single-step action:

| tool | method | continuation state (kernel method book) |
|---|---|---|
| `run_trust_region` | Powell-style trust region with minimum-Frobenius-norm quadratic models, ratio test, Lagrange geometry steps, two-radius resolution control | radius, resolution, carried Hessian, interpolation set |
| `run_line_search` | bracketing plus safeguarded parabolic search along the model valley axis, model descent, last successful step, a coordinate, or a custom vector | direction, best step |
| `run_poll_sweep` | positive-basis poll with re-centring and halving | poll length |
| `run_coordinate_search` | compass search with one step size per axis | per-axis steps |
| `newton_jump` | Newton iteration on a determined positive-definite quadratic model: one evaluation per jump, chained while the jumps improve up to `max_evaluations` (default 1) | last jump outcome, chain length |
| `run_geometry_rebuild` | points placed to determine a model class | none |

Two fields exist only on kernel-authored decisions and have no schema on
any agent tool: the **predicted reduction** that feeds the ratio test (from
the model the method built itself) and the **radius rule** the kernel
applies after the evaluation. Agent arguments naming them are rejected as
unknown parameters. Every campaign step is a recorded decision with a
`campaign` attribution (id, kind, step, label); the campaign summary is a
`campaign` trace event and appears in the run summary.

Strategist reads, all zero-cost: `get_situation` (budget, incumbent,
progress rate, model credibility and realized ratios, curvature and
quadratic-consistency evidence including the `quadratic_check` block -- how
many distinct points the whole-sample test still needs and whether the
budget can reach them -- the kernel radius and every family's saved scale,
the campaign log as a compact decision history (what each campaign was
asked, what came of it, its factual `phase`), and readiness of every action
with reasons),
`preview_model` (a fit, its trust-region step, its Newton point, and a
predicted value at an optional query offset), `read_diagnostic structure`
(whole-sample quadratic consistency). The single-step catalog tools remain
available through `execute_action`.

Every `run_trust_region` report carries a kernel-computed, factual `phase`
(`building`, `progressing`, `resolving`, `stalled`) with the recent ratios
and whether the resolution floor was reached; it names what the slice spent
its evaluations on and ranks no action. The trust region reduces its own
resolution when steps at the current resolution stop improving (NEWUOA's
end-of-resolution test), evicts far points first when a collapsed region
leaves a set spread over many radii, and keeps stepping on a singular but
affinely determined set while its steps succeed (geometry is repaired after
a failure, as in NEWUOA), so a slice whose ratios are negative while it is
`building` is not evidence against the method. Prompt `task-shared/1` lists
the tools and their costs and documents the autopilot's policy as one
reference strategy; it prescribes no plan.

`solve(fun, x0, options)` runs a task with the built-in `NativeToolRunner`
(also exported as `ToolCallingTaskRunner`) wrapped in `FallbackRunner`.
Custom `AgentRunner`s run over the same environment, so the two sides of a
comparison differ only in who decides the strategy. Campaigns are capped per
call by `max_evals_per_method_call` (default 40; the task states it as
`campaign_max_evals`) and truncated to the remaining budget.

### Trust-region pause and resume

For `run_trust_region`, reaching `max_evaluations` pauses the method. The next
call continues the same numerical path when its effective method parameters
are unchanged and no evaluation, action, other campaign, or scale change
occurred between the calls. Read-only tools may be called between slices.
The next slice may have a different evaluation cap. Pending geometry work,
failure counters, model state, and the random stream are retained privately.

An explicit `continuation="reset"` starts afresh. A method-local stop, changed
parameters, or an intervening numerical operation takes the existing rebuild
path; it is not an exact continuation. If a method stop is reached on the
last evaluation of a slice, the next call can report that stop while spending
zero additional evaluations. This does not terminate the agent's task.

This exact-continuation contract applies to trust-region campaigns within one
solver run. Other method families retain the state listed above, but are not
promised to be invariant to slicing. Private continuation state is not a
cross-process checkpoint or a restoration of the agent's conversation.

## Control flow and trust model

The trusted side exclusively owns the objective, the ordered evaluation
ledger, budgets, validation, RNG, diagnostics, the trace, and termination.

### One runner per solve

Control is inverted: **one `AgentRunner.run(task, gateway)` invocation
spans the complete solve**, the way a coding agent owns a Terminal-Bench
task. The runner autonomously interleaves reads, analyses, memory
operations, and sampling actions — in any order, any number of times —
until it calls `finalize`, returns, or a hard limit fires. There is no
per-decision boundary imposed on the conversation and nothing is injected
automatically: the agent asks for what it wants (`get_state`,
`read_history`, `read_diagnostic`, ...) and every `execute_action` result
is returned immediately and truthfully to the same ongoing conversation.

```mermaid
flowchart LR
    R[AgentRunner - one invocation per solve] -->|tool calls| G[ToolGateway]
    G --> E[DFOTaskEnvironment]
    E -->|"fun(x) via transaction"| L[(immutable ledger)]
    E --> D[(diagnostics, manuals, knowledge, memory)]
    E --> TR[(trace: evaluation / decision / model_call / tool_call / tool_read)]
    G -->|serializable results| R
```

The runner receives exactly two things:

1. a **serializable task description** (`nexteval.dfo-task/1`): dimension,
   start point and its observed value, budgets/limits, the frozen task-tool
   schemas, and per-proposal-tool action schemas generated from the
   catalog (fingerprinted). It contains no Python objective handle, no
   benchmark identity, no optimum, no verifier data, no credentials, and
   no mutable internal object — it must round-trip through JSON, and does
   (test-asserted).
2. a **gateway** whose every call is counted, wall-clock checked, and
   dispatched by the environment.

Sampling actions execute *inside* the environment through the kernel's
`apply_resolved_decision` mechanics: schema validation, kernel-ordered evaluation with budget
truncation, ledger append, trust-region ratio, radius transition, decision
memory, trace events. **There is no record/log tool** (test-asserted):
recording is mechanical and outside the agent's power to invoke, skip, or
forge.

## Security boundary

- `fun` never leaves the environment; only the kernel transaction calls it,
  and every actual call appends exactly one ordered ledger record first.
- The evaluation ledger, the agent's session/event records, and the
  optional filesystem trace are three disjoint stores. The trace separates
  `evaluation`, `decision` (executed actions), `model_call`, `tool_call`
  (every gateway call), and `tool_read` (served reads/memory ops) streams.
- Forgery attempts (unknown tools, fabricated "record" calls) are charged,
  structured errors that mutate nothing.
- An invalid action costs no evaluations; validation failures are returned
  to the agent, and there is no silent deterministic substitution.

## Budgets and termination (all clean; result = ledger minimum as recorded)

| limit | option | status on exhaustion |
|---|---|---|
| objective evaluations | `maxfev` | 1 (batches truncated to the remainder) |
| tool-call turns | `task_max_tool_calls` (200) | 3 |
| model calls / tokens | `model_call_limit` / `model_token_limit` | runner finalizes → 7 |
| wall time | `wall_time_limit_s` (one global cooperative budget from environment creation, checked after the initial evaluation, per call and at runner return; the task carries `budgets.wall_time_remaining_s`) | 8 — if the initial evaluation alone spends it, the runner is never invoked |
| read/result bytes | `max_read_result_chars` (default `max(200000, 2000 × maxfev)` serialized characters; the task carries the resolved value as `budgets.max_read_result_bytes`) | reads fail structurally; acting stays possible — a byte budget can never deadlock an episode |
| radius collapse | `rhoend` (+`rhoend_restarts`) | **not a task stop** — method-local, see below |
| agent chose to stop | `finalize` or a runner return reporting a clean stop | 7 |
| runner reported a session deadline | `{"stop": "wall-timeout"}` | 8 when the kernel had not already ended the episode; otherwise the kernel's reason stands and the run is marked not clean |
| runner reported a provider/harness failure | `{"stop": "provider-error"}`, `"harness-error"`, … | 9 the same way; never 7 |
| runner raised | — | 9 (completed trace events survive) |

### A method's floor is not the task's end

Ending the task when the kernel radius reaches `rhoend` would end it while
the strategist still has budget, a live conversation, and other methods to
try, and would treat one method's exhausted resolution as a certificate about
the objective — which it is not, least of all on a noisy one. The floor is
**method-local**:

- the campaign that drove the scale there ends with its own stop reason
  (`resolution_floor` for the trust region, `length_floor` for a poll) or
  with the kernel's `radius_floor` when the method itself would have kept
  going; no step is evaluated at a collapsed scale;
- the task stays open. `get_state`/`get_situation` report
  `at_resolution_floor`, and the agent reads, resumes, switches method,
  resets the scale, or finalizes — nothing runs automatically;
- a campaign **started** while the kernel scale is at the floor takes the
  initial radius as its scale reference (traced as a `radius_floor_escape`
  transition), so a collapsed reference cannot poison a newly chosen
  method; the family's own saved scale in the method book is untouched,
  and the agent's `length` / `radius_factor` / `initial_step` still
  multiply the reference. An exact trust-region continuation is the exception:
  it keeps the paused method's scale, just as an uninterrupted campaign would;
- `rhoend_restarts` remains an explicit opt-in kernel restart, exactly as
  before, until it is spent.

### After a hard termination

Budget, wall time, the tool-call cap, the invalid-evaluation limit and an
explicit `finalize` all end the task the moment they fire. They block every
further evaluation; they do not blind the agent:

- `get_state`, `get_situation`, `read_history`, `read_diagnostic`,
  `read_manual` and `read_memory` are still served, read-only, charged to
  the read-byte budget, for up to `POST_TERMINATION_CALL_ALLOWANCE` (8)
  calls, each traced; beyond that every call is refused and only counted
  (`post_termination_calls` / `post_termination_rejected` in the summary);
- `finalize` is idempotent: accepted again, changing neither the status,
  the recorded reason, the counters nor the incumbent;
- every sampling tool, memory write and preview is refused with the
  original terminal reason. Nothing after termination spends budget or
  mutates method state.

Finalizing *before* a hard limit remains the agent's choice; the prompt
prefers using the budget and allows a reasoned early stop.

### How a runner's return is read

`summary["runner_stop"]` records the runner's own stop label (`stop`, or
the packaged runner's older `stopped`) and its classification: `clean`,
`timeout`, `error`, `unknown` (a label the kernel does not recognise) or
`malformed` (not a string). Only `timeout` and `error` can set a status,
and only when the kernel has not already ended the episode; an unknown
label is recorded as unknown and never rounded to a finish or a failure.
The exception path and the report path agree: a runner that raises after
the budget was spent and one that reports `provider-error` after the
budget was spent both keep status 1, keep the ledger and the incumbent
exactly as produced, record the failure (`runner_error`), spend nothing more,
and are not `comparable_under_budget`.

**Nothing runs after the task ends.** Once the agent finalizes or a hard limit
ends the task, no deterministic controller spends the remaining budget.
`FallbackRunner` is part of the runner: it completes a session that ended
without `finalize` while budget remains, never a task that already ended.

## Memory and compaction

Two different things, deliberately separate:

- **Notebook memory** (`memory_write`/`read_memory`/`memory_delete`): the
  bounded kernel-owned store from the session runtime, persisted across
  the episode, never read by the environment for any decision.
- **Conversation retention** is a *harness policy*, configured on the
  runner and disclosed in `describe()` — it is part of every configuration
  fingerprint, not a hidden solver rule. `ToolCallingTaskRunner` ships
  `{"strategy": "none"}` and `{"strategy": "window", "max_messages": N}`
  (whole units are dropped oldest-first so tool_call/result pairs never
  split; the system prompt and task message are pinned).

## Reply limit and cut-off replies

`ToolCallingTaskRunner` asks for at most `max_tokens` output tokens per reply
(default 4096; it was 1024 before this release). A reply that reaches the
limit while a tool call is being written is never dispatched: the adapter
marks the call `truncated` (or `provider_unparsed` when a gateway forwards
the unparsed text, as in `{"raw_arguments": "..."}`; with the OpenAI-compatible
adapter, the last call of a `length` reply is dispatched only when its
arguments arrived as a JSON string that parsed completely -- an object a
gateway already decoded cannot prove completeness and is marked `truncated`
too), the runner answers it
with a structured "not executed, nothing spent" error, and the next reply is
allowed up to twice as many tokens (by default up to `4 * max_tokens`, at most
two consecutive times). Complete calls of a partly cut-off reply run once.
The runner report records `truncated_replies`, `unusable_tool_calls`,
`truncation_retries`, `max_tokens_initial` and `max_tokens_largest_requested`;
every provider request records its own requested and effective limit. Other
harnesses choose their own limits (Claude Code 2.1.28x was observed sending
32000), so equal NextEval inputs do not imply equal decoding settings.

## Configuration example

```python
import numpy as np
from nexteval import AnthropicCompatClient, ToolCallingTaskRunner, minimize

runner = ToolCallingTaskRunner(
    max_tokens=4096,  # the default; recovery doubles up to 4x on a cut-off reply
    temperature=0.0,
    compaction={"strategy": "window", "max_messages": 60},
)
result = minimize(
    fun, np.asarray(x0), runner=runner,
    model=AnthropicCompatClient(thinking="disabled"),  # env-configured
    toolset="nexteval.toolset/1",
    options={
        "maxfev": 50, "seed": 0,
        "model_call_limit": 60, "task_max_tool_calls": 150,
        "wall_time_limit_s": 600.0, "trace": "debug",
    },
)
```

`result.decisions_by_source` reads `{"task-agent": n}` for internal numerical
steps, not distinct model calls. `summary.json` records the runner description, its prompt
hash and compaction policy, the tool-call and read-byte usage, and the
runner's own report.

## Writing a new harness (extension guide)

A harness is anything satisfying `nexteval.AgentRunner`:

```python
class MyRunner:
    def describe(self):
        # Everything that shapes behavior: harness id+version, model
        # identity, prompt hash, compaction/memory policy, limits.
        # NEVER credentials. Configuration fingerprints hash this.
        return {"harness_id": "my-harness", "harness_version": "1", ...}

    def run(self, task, gateway):
        # task: the serializable nexteval.dfo-task/1 description.
        # gateway.call(name, arguments) -> serializable dict.
        # Loop until gateway.done or you choose to finalize.
        ...
        return {"anything": "serializable"}  # your report, stored in the summary
```

- A harness may implement `preflight(settings)`; the episode calls it
  before the environment is built and before the initial evaluation, with a
  read-only mapping (`dimension`, `maxfev`,
  `wall_time_limit_s`, `user_instructions`). Raise to refuse the
  configuration: the exception propagates and zero objective calls are made.
- A harness that owns its model and authentication sets the class attribute
  `uses_external_model = True`; `minimize` then rejects `model=` and the
  in-process model call/token limits before evaluation and binds no metered
  handle (`model_request_count` is `None`).
- In-process LLM harnesses may implement `bind_model(handle)`; the episode
  binds the kernel-METERED model handle there — never construct your own
  unmetered client inside a harness.
- `task["budgets"]["wall_time_remaining_s"]` is what is left of the one
  global wall budget at hand-over; a harness-owned deadline must be derived
  from it, never from a fresh copy of `wall_time_limit_s`.
- A harness that keeps a model conversation open for the whole solve should
  speak the shared `nexteval.task-session/1` lifecycle contract (idle-reply
  correction, turn boundaries by reply id, no replay of an executed call,
  one session deadline) through the root exports described in
  [agent configuration](agent-configuration.md), and declare
  `lifecycle_contract` in `describe()`.
- Out-of-process harnesses (Claude Agent SDK, OpenAI/compatible agents,
  DeepSeek Harness, Codex/terminal agents) adapt by forwarding the task
  description and proxying `gateway.call` over their own transport; both
  directions are plain JSON. The environment does not care who is on the
  far side — harness+model is the measured condition, and the bench repo
  owns the packaging and condition matrix for comparing them.
- Multi-action semantics are versioned (`turn_protocol` in the task
  description, currently `one-sampling-action-per-turn/1`): a harness
  declares a model-turn boundary — in-process via `gateway.begin_turn()`,
  over a wire as a distinguished `begin_turn` message sent before
  dispatching that reply's tool calls — and the environment then executes
  at most one sampling action per turn, deferring the rest unspent with a
  structured notice (reads are unrestricted). A harness that never
  declares boundaries gets per-call semantics. Which semantics
  were active is recorded per episode (`turn_protocol_active` in the
  summary), and whether a harness declares boundaries is part of its
  `describe()` fingerprint — so configurations with different multi-action
  semantics can never be silently pooled.
- Determinism: everything environment-side is seeded (`options["seed"]`);
  a deterministic harness therefore reproduces exactly.
