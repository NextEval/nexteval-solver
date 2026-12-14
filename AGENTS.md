# NextEval repository rules

- `src/nexteval/` is the installable solver and must never import `benchmarks` or `optiprofiler`.
- Only `engine/objective.py` holds the user objective; only `engine/transaction.py` drives it.
- The evaluated ledger is mechanical: exactly one record per actual objective call, in call order,
  appended only by the kernel transaction. `nfev == len(ledger)` at every observable boundary.
  Cache hits append nothing and consume nothing.
- Observation and proposal tools are pure functions of an immutable snapshot; they must not consume
  function evaluations, mutate state, or receive the kernel root RNG.
- Anything the kernel computes and shares — fitted models, the distinct-point sample, covariance
  estimates, diagnostics — is handed out read-only. These objects are memoised and consumed by the
  reads, the tools, *and* the kernel's own ratio test, so a writable array is a channel through
  which a tool could change kernel control flow.
- Kernel method campaigns (`engine/methods.py`) are trusted kernel code parameterised by the
  agent. Every point they propose goes through the same validation, transaction, single radius
  transition and trace path as an agent action. The predicted reduction that feeds the ratio test
  and the radius rule the kernel applies exist only on kernel-authored decisions; no agent tool
  schema carries them, and the gateway rejects unknown fields before validation. Continuation
  state lives in the kernel method book and is read-only to the agent.
- `FallbackRunner` hands what a failed agent session leaves to `AutopilotRunner.drive` over the
  same gateway; every call it makes is listed in `TEXTBOOK_ACTIONS` and must remain an agent tool
  with the same arguments.
- A decision may propose an ordered batch of 1-3 candidates. The kernel owns evaluation order,
  truncation against the remaining budget, and the single radius transition per decision. If any
  candidate fails validation the whole batch is rejected: partial acceptance would let a tool hide
  an illegal point behind a legal one.
- The trust-region ratio uses a model the kernel fitted. A tool may not supply, and the kernel may
  not read, a tool-authored predicted reduction.
- A tool is specified once, as a `ToolManual`. Its validator schema, its model-facing text and the
  committed catalogs (`docs/tool-catalog.md`, `docs/task-tools.md`) are all generated from
  that one object; never hand-maintain a second copy
  of either. `tests/test_catalog.py` and `tests/test_task_tools.py` fail when a committed catalog
  drifts from the generator, so regenerate rather than edit.
- Citations live in `src/nexteval/catalog/citations.py` and must be verified against an
  authoritative record before being added. Do not cite from memory.
- Every actual objective call, including exceptions, non-finite returns, and interrupts, consumes
  budget and appends an ordered record before any exception propagates.
- Runners receive only the serializable task description and the gateway; never `fun`, budget,
  mutable history, trace writers, run paths, or credentials. All in-process provider traffic flows
  through the kernel-metered model handle bound to the runner.
- The engine imports no provider SDKs and nothing from `models/`; `agent/` imports neither the
  engine nor providers. Enforced by `tests/test_architecture.py`.
- Public benchmark code may use only the public root `nexteval` surface (the exports in
  `nexteval/__init__.py`); never `nexteval.<submodule>` imports.
- Never log, serialize, or commit credentials; provider secrets live only in the environment.
  Runner configuration carries secrets by *name indirection* only (`env_from`); model specs reject
  credential-bearing keys.
- External agent runtimes (`interop/`: the Claude Code and Codex task runners) speak only the task
  contract (`nexteval.task-agent/2`). They are a distinct metering class from in-process runners;
  never pool results across them, and never claim more than a runner's reported isolation class
  (see `docs/interop-threat-model.md`).
- Hidden benchmark instances and private verifier logic do not belong in this repository.
- The intended scope is deterministic, scalar, unconstrained problems; defaults and tool guidance
  are written for 1-50 variables. That is not a capability limit: no code may reject larger
  dimensions or budgets.
