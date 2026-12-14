# Deadlines, incumbents, and slow objective evaluations

## Implemented behavior

The objective transaction owns the chronological evaluation ledger. The agent
cannot edit it. `OptimizationHistory.best()` selects the first record attaining
the lowest **finite, valid observed value**, including the initial point. It
does not invoke either the model or the objective. `DFOTaskEnvironment.conclude()`
returns an independent copy of that point and its recorded value. The incumbent
is derived from the canonical ledger, not maintained as a second mutable truth.

Invalid values and errors remain in the raw ledger. They do not compete for the
incumbent. When no finite valid observation exists, the existing result fallback
is `x0` with `fun=None`; callers must inspect the status, not interpret this as a
successful minimization. No value is fabricated for an unfinished evaluation.

A trusted whole-task runner that exhausts its own session deadline must:

1. Stop issuing model requests and dispatching new objective actions.
2. Shut down and reap only the worker processes it owns. Keep the solver process
   and its ledger alive. Closing an agent is not killing the solver's caller.
3. Return a serializable report containing `stop="wall-timeout"`, retaining
   elapsed time and provider diagnostics as appropriate.

The solver maps that report to **status 8**, even if the last evaluation already
spent the budget. It returns the existing incumbent with `success=False` and
`comparable_under_budget=False`. It does not call `finalize` on the model's
behalf and spends no further evaluations after a deadline. Provider request
timeouts remain errors; they are not silently reclassified as session deadlines.
The solver also checks its own elapsed deadline when a runner returns without
making another gateway call.

There is **one global wall deadline**. `wall_time_limit_s` starts when the
environment is created and includes the initial evaluation, which is always
performed (in both modes the deadline is checked after `f(x0)`, never before
it, so a small budget cannot skip the start point depending on setup time).
The task description carries `budgets.wall_time_remaining_s`; a runner-owned
session deadline is derived from it, and the packaged Claude runner records
the value it used as `session_timeout_s`. When the initial evaluation alone
spends the budget, the kernel returns the incumbent with status 8 and never
invokes the runner: no session, no model request, no fresh deadline.

The incumbent can be useful despite an incomplete execution. Returning it is
not a claim of convergence or a reason to discard the raw partial trajectory.
Benchmark admission is a separate policy: a study with a declared wall-time
budget can explicitly score time-limited incumbents, whereas a function-budget
study must not silently relabel them as clean full-budget completions.

## Current limitations

`wall_time_limit_s` is a **cooperative** kernel limit, checked at gateway,
campaign, and runner-return boundaries. It does not safely preempt an arbitrary
synchronous Python objective, a blocked native extension, or an uncooperative
in-process runner. External runners own their subprocess watchdog and cleanup.
Returning a timeout report is not itself proof that all child processes were
reaped; adapters need lifecycle tests for that claim.

In the packaged `ClaudeCodeTaskRunner`, the deadline cancels the SDK session;
the installed SDK closes streams and escalates EOF to terminate/kill/wait.
Its synchronous gateway call still runs inside the async tool handler. A slow
objective can therefore block the event loop and delay the watchdog. Do not
claim support for strict slow-objective cancellation from this implementation.

## Proposed slow-objective execution (not implemented options)

**Deferred.** This is a separate future workstream, not part of the
timeout-status fix.
Track its deliverables and acceptance criteria in the [roadmap](roadmap.md).

Preserve a single logical agent session, with the following host-side lifecycle:

```text
AGENT_DECIDING -> TOOL_PENDING -> WAITING_FOR_EVALUATION
                      ^                  |
                      |                  v
                SAME SESSION <- COMMITTED_TOOL_RESULT
```

While a tool is pending, the host waits on an event/future. It issues **no new
model request to ask whether the evaluation is finished**. A resident CLI process
can be idle without continuously generating tokens. This is transport waiting,
not a fresh agent decision at every evaluation.

For evaluations lasting minutes, retain the running session and unresolved tool
call. For hours or days, a future adapter may persist the transcript/session id,
pending tool-call id, evaluation job id, and committed kernel checkpoint, release
the client process, then resume that same logical session when the result arrives.
Session-resume support alone does not prove a provider can resume an unresolved
MCP call; each adapter must test exact tool-call/result pairing before advertising
this capability. Never replay a pending action as a new evaluation on reconnect.

Keep three clocks distinct:

| Clock | Meaning | Policy |
|---|---|---|
| Total solve wall time | Decision time plus objective wait and cleanup | Existing `wall_time_limit_s`; never silently pause it |
| Agent-active time | Provider generation and agent work, excluding objective waiting | Proposed separate optional limit |
| Evaluation job time | One physical evaluation's allowed runtime | Proposed cancellation policy and optional limit |

A strict evaluation timeout requires an isolated evaluator process/job, not
merely `asyncio.to_thread`: cancelling a future does not safely stop an arbitrary
Python/native function. Kernel-owned transactions must serialize completion,
charge every started physical evaluation, retain errors and interrupted attempts,
and commit each completed result exactly once. Stop submissions at the deadline;
decide explicitly whether to cancel or drain an in-flight evaluation. Late results
must not silently rewrite a result already returned to the caller.

### Noise caveat

The minimum observed value can be an extreme negative noise realization. It is
not necessarily the point with the lowest true objective or best estimated mean.
Future resampling/estimation policies should distinguish `best_observed` from
`recommended_x` and account for every repeat evaluation. The solver has no access
to benchmark truth and cannot use noiseless values to choose its return point.

## Validation and evidence

`tests/test_task_timeout_result.py` covers a best point occurring initially,
mid-trajectory, or last; NaN/Inf preservation; no evaluations after timeout; timeout
before any agent action; timeout after the evaluation budget; elapsed deadline
without another tool call; provider-error separation; and trace/result agreement.

Timed-out runs already returned exactly the ledger minimum and matching point,
but their runner reported `wall-timeout` while the solver result said agent
finalization. That status inconsistency is the bug addressed here.

References:

- [Claude Agent SDK session persistence and resume](https://code.claude.com/docs/en/agent-sdk/sessions)
- [Python asyncio waiting and cancellation](https://docs.python.org/3/library/asyncio-task.html)
