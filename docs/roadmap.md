# Development roadmap

## Deferred: slow-objective execution

- Status: planned, not started; a separate future workstream.
- Scope: solver environment and whole-task runner lifecycle. Do not introduce a
  per-decision agent restart loop or a benchmark dependency into the solver.
- Design: [deadlines and slow objectives](deadlines-and-slow-objectives.md).

### Planned deliverables

1. A kernel-owned evaluation worker that keeps a slow objective from blocking
   the agent transport and deadline supervisor.
2. Event-driven waiting within one logical agent session, with no model requests
   merely to poll job progress. Deliver each tool result to its original call.
3. Explicit total-wall, agent-active, and single-evaluation timing policies,
   including whether an in-flight evaluation is drained or cancelled.
4. Durable job/session checkpoints for long waits, where supported and verified
   by the harness adapter. Reconnection must not repeat a physical evaluation.
5. Deterministic shutdown that preserves the ledger and returns its valid
   incumbent without a model call; reap only owned processes.

### Acceptance criteria

- Waiting causes zero additional model requests and objective calls.
- Resumption preserves the conversation and tool-call/result pairing.
- Every started physical evaluation is accounted for; completed results are
  committed once, including after disconnect/reconnect races.
- Timeout and cancellation tests leave no owned orphan process or late mutation
  of an already returned result. Raw errors and interrupted attempts survive.
- Existing fast-objective behavior and defaults remain unchanged, so recorded
  experiment results remain reproducible; new execution options are explicit
  and tested.

