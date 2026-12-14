# Architecture

## Overview

`solve()` runs one **task episode**: a single runner owns the whole solve and
drives a trusted environment (`engine/episode.py`, `DFOTaskEnvironment`)
through a tool gateway. The mechanics of optimization are kernel-owned
**method campaigns** (`engine/methods.py`, continuation state in
`engine/method_book.py`); the agent is a strategist over them
(`docs/task-agent.md`, contract `nexteval.task-agent/2`). The numerical core
includes `numerics/mfn.py` (minimum-Frobenius-norm quadratic interpolation and
Lagrange polynomials, the NEWUOA update), `numerics/linesearch.py` and
`numerics/structure.py` (whole-sample quadratic structure).

NextEval Solver 1.0 has one toolset, the shared decision space (toolset
identifier `nexteval.toolset/1`): the agent and the
deterministic autopilot (`engine/autopilot.py`) act on the same tools with the
same parameters. By default the built-in runner is wrapped in
`FallbackRunner`, so the autopilot spends what a failed agent session leaves;
the autopilot alone is not a `solve` option.

## Scope

The solver minimizes scalar objectives on R^n for any n >= 1. Its methods are
designed and tuned for deterministic objectives; `objective_noise` lets a user
declare noisy or unknown observations, which turns off evaluation caching and
tells every agent what was declared, but adds no noise-robust averaging or
detection. It does not support bounds, constraints or derivatives. The
defaults and tool guidance are intended for 1 <= n <= 50 (the paper reports
problems with n <= 20), and the default budget (`maxfev`) is 200 actual
objective evaluations — both are defaults,
not capability caps: neither the dimension nor an explicitly requested
`maxfev` is bounded above.

A single-step action may propose an **ordered batch of candidates**. The
kernel, never the tool, owns evaluation order, truncation against the
remaining budget, and the single radius transition per decision.

## Trust boundary

The kernel (`engine/`) is the only code that can call the objective, consume
budget, append to the evaluated ledger, update the radius, terminate the run,
or write the trace. Runners and tools are fallible: tools receive an immutable
`SolverSnapshot` (non-writeable arrays, frozen mappings, a read-only ledger
view) and return pure data; a runner receives a serializable task description
and a gateway. Everything they produce is re-validated kernel-side.

```text
kernel (trusted): ObjectiveInvoker (sole holder of fun) -> EvaluationTransaction
                  BudgetLedger, OptimizationHistory (ledger), radius policy,
                  MeteredTextModel, TraceWriter, termination
runner side:      AgentRunner.run(task, gateway) -> report
                  gateway.call(tool, arguments) -> structured result
tools:            ObservationTool.observe(snapshot) -> mapping   (pure, read-only)
                  ProposalTool.propose(snapshot, params, rng) -> CandidateProposal
```

The task description has no field for `fun`, the evaluator, the budget,
mutable history, the trace writer, run paths, raw options, callbacks, or
credentials. Task descriptions and tool results are losslessly
JSON-serializable, so an external runner on the far side of a wire receives
exactly what the built-in runner receives.

## The evaluated ledger

The ledger is a mechanical chronological record: exactly one `EvaluationRecord` per actual call to
`fun` (including the initial point and failed/interrupted calls), appended in call order only by
`EvaluationTransaction`, which performs budget reservation, the `fun` call, the ledger append, and
the evaluation trace event as one consistency boundary. `nfev == len(ledger)` at every externally
observable boundary; a `BaseException` from the objective is committed as an `interrupted` record
before it propagates. Duplicate-cache lookups never call `fun`, never append, never consume budget;
they emit a separate `cache_hit` trace event. The incumbent is derived from the ledger; there is no
separately mutable best.

## One sampling action

1. The kernel freezes a `SolverSnapshot`; expensive diagnostics (geometry,
   local model fits) are lazy observation tools, computed at most once per
   decision, deep-frozen, and shared by the reads and the tools.
2. A gateway call names a campaign or a single-step catalog action. The kernel
   validates the name and the parameter schema, invokes the proposal tool for
   an unevaluated `CandidateProposal`, and re-validates the candidate (shape,
   finiteness, step-norm guard). Proposal annotations are logged and never
   drive kernel control flow; radius moves are classified from validated tool
   identity.
3. `apply_resolved_decision` (`engine/solver.py`) settles the action:
   `EvaluationTransaction.commit` evaluates and records atomically, the kernel
   updates the radius and checks `ftarget` immediately after the evaluation.
4. The truthful per-evaluation result returns to the same ongoing
   conversation. At most one sampling action executes per declared model turn.

## Model accounting

`MeteredTextModel` (kernel-owned) is the only path from the built-in runner to a provider. Every
`complete()` — first attempt, repair, provider error — is one metered call with its own trace
event; the call budget is consume-before-call and the token budget is trailing. One tool call
is never assumed to equal one provider call. Provider adapters perform **exactly one HTTP request
per `complete()`** and never retry internally, so `model_call_limit` is a strict upper bound on
actual wire requests; retries are runner-owned and consume new metered calls.
Model accounting is fully separate from `nfev`.

## Runtime dependency direction

```text
agent/   (contracts: Action, TextModel, ToolSpec; task runner and tools)
   ^                ^
engine/          models/
episode + meter  provider adapters
imports agent/;  import agent/ only
zero provider code
   ^
api.py (composition root)

external research/bench adapters -> top-level public API only
```

Enforced by `tests/test_architecture.py`: the engine imports no provider SDK or `models/` code;
`agent/` imports neither the engine nor providers; benchmarks import only the public surface.

## Solver Trace

The solver's durable artifact is a **Solver Trace**, not an agent trajectory. A
persistent run has a directory containing `manifest.json`, `summary.json`, and
`events.jsonl` when the selected trace tier records events. Each file is marked
with `schema: "nexteval.trace/2"` and `artifact_kind: "solver_trace"`.

`manifest.json` stores run configuration and provenance; `summary.json` stores
the final outcome and accounting; `events.jsonl` is an append-only sequence of
`{schema, artifact_kind, seq, type, payload}` envelopes. The stable joins are
`eval_id` for objective calls, `decision_id` for a decision and its transitions,
`tool_call.index` for gateway calls, and `model_call.call_index` for model
requests. Do not join records by timestamps.

The evaluation ledger is the ordered set of `evaluation` events. It contains
every actual objective call, including exceptions and non-finite results;
`cache_hit` is separate because it is not an objective call. The summary
contains at least `nfev`, `ledger_length`, `best_value`,
`best_x`, `status`, `success`, `completion_quality`,
`comparable_under_budget`, termination information, and model/tool accounting.
The trace never promises hidden chain-of-thought: prompt capture is separately
configured and sanitized, and provider reasoning is recorded only when a
provider explicitly returns an allowed field.

An external agent-trajectory file (ATIF `agent/trajectory.json`) is a separate
**Agent Trajectory** artifact.
A research package may contain both artifacts, but its
`trajectory-bundle-manifest.json` is a bundle manifest, not a solver trace
schema.
See [the trace contract](trace-contract.md) for the normative file layout.

## Model complexity

A full quadratic model needs `(n+1)(n+2)/2` coefficients: 6 at n=2, 66 at n=10, 1326 at n=50. It
therefore cannot be a default under a 200-evaluation budget, but it is entirely affordable in low
dimension. The kernel fits linear, diagonal-quadratic and full-quadratic models through one
kernel-owned service (`engine/services.py`), reports each with rank, condition, and closed-form
leave-one-out error, and lets the resolved sample size decide which classes are even admissible.

## Trust-region control

The radius policy (`engine/radius.py`) is the standard ratio test
`rho = actual reduction / predicted reduction`, thresholds 0.1 and 0.7 (the values Powell's
NEWUOA/BOBYQA family implements), halve/double updates, and expansion only when the step reached the
boundary, plus a hold for explicit hypothesis points (`explicit_points`). Two properties matter:

- the predicted reduction is computed **by the kernel from the kernel's own fitted model**, memoised
  on the snapshot so it is the same object the tool stepped on. Tool annotations claiming a
  predicted reduction are logged and ignored;
- the radius is shrunk on a bad step **only when the model was certified accurate on the current
  region**. A bad step from an uncertified model is evidence about the model, not the region;
  shrinking there collapses the radius while the sample set stays where it was.

The trust-region campaign uses the textbook defaults: initial radius 1.0 for
`rhobeg="auto"` (SciPy COBYQA's default), 2n+1 interpolation points, stall
limit 2n+1, and NEWUOA's point-drop weighting `max(0.1 delta, rho)`.

### `rhoend` in a task

Reaching `rhoend` does not end a task: a resolution floor is method-local.
The campaign reports its own stop and the task stays open for the strategist
to read the state, change method or scale, resume, or finalize. Under a fixed
evaluation budget the remaining calls are already paid for, and the reported
result is a running minimum over the ledger, so continuing can never make it
worse.

`rhoend_restarts` (default `0`) is an explicit opt-in: while restarts are
available the kernel itself rebuilds the region at its initial size around the
current incumbent; a restart clears the ratio bookkeeping with the region and
is recorded as a `rhoend_restart` transition event. Enabling it for one solver
in a comparison whose baselines are not restarted is an unfair protocol; the
option is therefore off by default.

## Toolset

The solver has one toolset: the shared decision space of the paper
configuration. Its catalog is `1.0` (`1.0-nohelpers` with
`analysis_helpers=False`); see [the tool catalog](tool-catalog.md).
