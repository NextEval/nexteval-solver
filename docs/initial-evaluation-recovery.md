# Initial evaluation recovery

A finite vector `x0` need not have a finite objective value: a simulator may
raise an exception, overflow, or return NaN outside an unknown domain.
Every task uses the same bounded startup path.

1. Evaluate `x0` through the normal evaluation transaction.
2. If its value is finite, proceed normally. No recovery probes or
   extra model calls are made.
3. Otherwise, probe coordinate directions around the original `x0`, starting
   at `rhobeg`. Completed sweeps alternate smaller and larger scales:
   `1, 1/4, 4, 1/16, 16, ...`. Stop at the first finite value.
4. Start the configured runner with that incumbent
  and the remaining budget. All startup records remain in history.

For a recovered task, `x0` and `f0` still describe the requested start (`f0`
is null). An `initial_recovery` marker supplies the finite anchor and its
evaluation ID. The recovered value is never relabeled as the value at x0.

```python
result = nexteval.solve(fun, x0, {
    "model": model,
    "maxfev": 100,
    "initial_recovery_evals": 8,
    "invalid_eval_limit": 10,
})
```

`initial_recovery_evals` is the maximum number of **additional real objective
calls** after the failed first call; it defaults to 8. Set it to 0 for the
previous immediate-stop behavior. It is further limited by the remaining
`maxfev`, `invalid_eval_limit` (including the failed first call), and the
cooperative wall-time limit. A synchronous objective call cannot be forcibly
interrupted by this time limit. Unrepresentable and duplicate candidates are
skipped within a bounded candidate-generation limit.

This is an initialization safeguard, not an optimization campaign, new agent
loop, or claim that the domain has been identified. It uses only `x0`, solver
options, and actual oracle replies. No problem name, formula, optimum, or
benchmark-specific rule is available. Recovery may fail for distant or thin
valid regions. A completely failing simulator remains a failure.

The default is deliberately small: for dimension 2 or higher, eight probes
do not reach an expanding sweep; for dimension 5 or higher, they cover only
the first four coordinate axes. Thus the default is a local boundary repair,
not a full-domain feasibility search. Broader coverage requires increasing
both the recovery allowance and, if necessary, `invalid_eval_limit`. Startup
failures consume that global invalid allowance; it is not reset when a finite
anchor is found. The recovery event reports this startup share explicitly.

## Evidence and termination

- Every actual call, including a failed or interrupted one, consumes budget
  and appends one ordered record. Recovery records use decision ID 0 and
  `source_tool="initial_recovery"`; they are not attributed to the agent.
- Raw in-memory records preserve Inf/NaN. An exception has no returned value,
  so its record has `value=None` plus error metadata. JSON surfaces use null
  for nonfinite values, with status/error identifying the failure. No large
  penalty value is written into the ledger or fitted as an observation.
- A recovery trace event reports the attempts and stop reason. A finite
  recovery value meeting `ftarget` terminates normally before agent startup.
  Otherwise, failure to obtain an incumbent returns status -1. A startup
  wall-time stop returns status 8. Neither is reported as successful.
- KeyboardInterrupt and SystemExit propagate after the attempt is recorded;
  the trace is finalized even when the interruption happens at x0.
- A task runner is invoked only after finite startup.

## Relation to established solvers

[PDFO, Section 4.5](https://doi.org/10.1007/s12532-024-00257-9)
uses a moderated extreme barrier: a large finite internal penalty replaces
NaN/Inf so its interpolation-based solver can continue. This supports treating
evaluation failures as hidden-domain information rather than immediately
aborting. NextEval does not adopt that penalty substitution, because raw
evidence and finite-only model fitting are separate contracts. The bounded
startup search is a simpler recovery mechanism, not a reproduction of PDFO.

## Benchmark versioning

This changes behavior only after a failed initial evaluation. Do not silently
replace the solver in a running comparison. Record the solver commit and
effective option, and run a separate paired recovery experiment. Finding a
finite incumbent does not make an infinite-start relative-reduction profile
  well-defined; benchmark scoring must handle that case explicitly.

The numeric status -1 remains stable, but its explanatory message now mentions
initial recovery. Consumers should branch on the numeric status, not an exact
English message string.
