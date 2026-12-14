# Interop threat model and per-runtime conformance

- scope: what each task runtime actually guarantees, what it does not,
  which tests exercise each claim, and the residual trust in each case
- companion: `docs/interop.md` (the boundary), `tests/test_isolation.py`,
  `tests/test_trust_boundary.py`, `tests/test_claude_task_runner.py`,
  `tests/test_codex_task_runner.py`, `tests/test_task_interface.py`

The house rule for every row below is the one the kernel has always lived
by: name the guarantee at its proven strength, and assert the residuals in
tests instead of wishing them away.

## Threat classes considered

1. **Kernel-object reach** — the runner obtains the objective, the mutable
   ledger, the budget, the trace writer, the root RNG, or kernel control-flow
   state, and forges accounting or outcomes.
2. **Credential exposure** — the runner (or its model) reads the kernel's
   provider credentials or unrelated host secrets.
3. **Identity leakage** — the task payload carries problem identity,
   host paths, or run locations the runner is not entitled to.
4. **Budget evasion** — the runner spends provider or transport resources
   beyond the configured caps, or dodges the evaluation ledger.
5. **Output flooding / hangs** — the runner starves or stalls the kernel.

## Runtime 1: in-process runners (`NativeToolRunner`, custom runners)

**Class: object isolation / capability discipline.** Python-object isolation
in one process is bug containment, not a sandbox (`tests/test_isolation.py`
asserts the breakable wrappers *are* breakable); the load-bearing guarantee is
that the kernel never reads back a value it handed across the boundary, and
every control-flow input is recomputed from kernel-owned state
(`tests/test_trust_boundary.py`, each regression a once-working exploit).
Threats 1 and 4 are handled by that discipline plus `MeteredTextModel`
(consume-before-call) and the gateway's own counters. Threat 2 residual: an
in-process runner is code in the kernel's address space; it could read
`os.environ`. That is why live-run leakage auditing scans every outbound
prompt for credential values, and why nothing stronger than "capability
discipline" is ever claimed for this runtime.

## Runtime 2: `ClaudeCodeTaskRunner` (whole-task, in-process MCP tools)

**Classification: `trusted-external-harness`.** The runner (one
SDK session per solve) exposes the task gateway to Claude Code as in-process
MCP tools and registers nothing else: built-in tools disabled, allowed tools
limited to the NextEval names, `strict_mcp_config`, empty setting sources,
no session persistence. The *model* therefore has no read/exec/network
capability through the harness (threat 2 against host files is closed at the
model-capability level), and every action still passes the kernel gateway
(threats 1 and 4 handled by the environment exactly as for the built-in
runner; metering class `external-sdk-reported`, never pooled with in-process
runners).

Residuals, stated at their real strength:

- The SDK's subprocess transport gives the CLI **this process's complete
  environment** plus the runner's `env` overrides (verified in
  `claude_agent_sdk/_internal/transport/subprocess_cli.py`, 0.2.158). Any
  provider credential or NextEval setting in the parent environment is
  visible to the CLI process. `env_from` adds or overrides; it cannot remove.
  Isolate a personal login by mapping `HOME`/`CLAUDE_CONFIG_DIR` to a
  dedicated directory; nothing in the runner wipes or reads login state.
- The CLI **binary** is a same-UID host process running unconfined: it can
  read any host path its user can. Tool restriction is not OS sandboxing;
  `describe()["os_sandbox"]` is `False`.
- Identity leakage (threat 3): the task payload is the same identity-free
  `nexteval.dfo-task/1` description every runner gets
  (`tests/test_objective_identity_isolation.py`); `user_instructions` is user
  data inside it and is the caller's responsibility.
- Credential exposure through diagnostics: exact values of mapped or
  credential-named environment variables are stripped from SDK error text,
  and the kernel redacts the report again
  (`tests/test_claude_task_runner.py::test_transport_exception_redacts_credentials_and_preserves_receipt`,
  `test_redaction_targets_credential_names_not_unrelated_values`).
- Output flooding / hangs (threat 5): one global wall deadline derived from
  `budgets.wall_time_remaining_s`, `max_turns` per query and in total, a
  bounded same-session idle-correction policy, and an exact-set registration
  receipt that fails closed on missing *or* unexpected tools.

Turn boundaries are gated by tool-use id in a `PreToolUse` hook, so
one-sampling-action-per-turn does not depend on the SDK's scheduler order
(`test_reordered_tool_request_waits_for_its_assistant_message`,
`test_call_without_pre_tool_use_admission_fails_closed`). The adverse order
is reproduced with a fake SDK; it was not observed with the pinned SDK/CLI.

## Runtime 3: `CodexTaskRunner` (whole-task, app-server dynamic tools)

**Classification: `trusted-external-harness`.** One app-server thread per
solve exposes the task gateway as dynamic tools; every action still passes the
kernel gateway (threats 1 and 4 as above; metering class
`external-sdk-reported`). The Codex process inherits the environment except
the provider-credential variables listed in the
[Codex guide](codex-task-runner.md), runs as a same-UID host process, and its
login state lives under `CODEX_HOME`; tool restriction is not OS sandboxing.
The task payload is the same identity-free description every runner gets.

## Metering-class separation (all runtimes)

In-process runners: wire-call metering (`model_call_limit` bounds HTTP POSTs —
`tests/test_anthropic_client.py` proves the bound under retryable failures).
External runners: what the runtime reports, plus the kernel's own gateway,
evaluation and wall-clock metering. The two answer different questions; bench
reports label them and never pool them. An external runner's internal token spend
is *its provider's* accounting, and any cost figures for such runners come from
that provider's records, clearly marked as external.
