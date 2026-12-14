# Agent and model configuration

## Stable configuration boundaries

| Input | Responsibility |
| --- | --- |
| `fun`, `x0`, `args` | The numerical problem; the objective stays in the environment. |
| `model=` | A provider client/specification for the built-in runner. |
| `runner=` | An external whole-task harness, including its own model/auth configuration. |
| `options["user_instructions"]` | Optional user guidance delivered as user content in the task. |
| `options["runner_options"]` | Built-in task-runner configuration. Configure a supplied `runner` directly instead. |
| `options["maxfev"]` | Shared objective-call budget, enforced independently of prompts. |
| `options["wall_time_limit_s"]` | One global, cooperative wall budget for the whole solve, including the initial evaluation. |

Do not pass `model=` to `minimize` when supplying `ClaudeCodeTaskRunner`.
The external runner already owns its model. Conflicting selections fail before
the initial objective evaluation rather than silently ignoring one input.

## Built-in complete session

```python
from nexteval import OpenAICompatClient, minimize

# Provider clients also support environment-based credential configuration.
client = OpenAICompatClient()  # configure the documented OPENAI_* environment
result = minimize(
    fun, x0, model=client,
    options={
        "maxfev": 200,
        "user_instructions": "Prefer continuing useful campaigns before switching methods.",
        "runner_options": {"max_tokens": 4096, "max_turns": 200},
    },
)
```

`AnthropicCompatClient` and `AzureOpenAICompatClient` are alternative provider
clients, not Claude Code or Codex harnesses. See [provider setup](usage.md)
for endpoint, credential and reasoning settings.

## Claude Code complete session

Install the optional integration:

```bash
pip install 'nexteval[claude-code]'
```

```python
from nexteval import ClaudeCodeTaskRunner, minimize

runner = ClaudeCodeTaskRunner(
    model="your-provider-model-id",
    effort="medium",
    max_turns=200,
    timeout_s=3600,
)
result = minimize(
    fun, x0, runner=runner,
    options={"maxfev": 200, "user_instructions": "Inspect history before restarting."},
)
```

Without an explicit endpoint/credential mapping, the SDK uses the existing CLI
authentication/environment. For a compatible API, configure name indirection:

```python
runner = ClaudeCodeTaskRunner(
    model="your-provider-model-id",
    base_url="https://your-provider.example/anthropic",
    env_from={"ANTHROPIC_API_KEY": "MY_PROVIDER_KEY"},
    thinking={"type": "disabled"},
)
```

The value of `MY_PROVIDER_KEY` belongs in the process environment, never in
`user_instructions`, a manifest, or a committed script. Some gateways require
`ANTHROPIC_AUTH_TOKEN` instead. No provider-specific proxy, model fallback or
silent model substitution is bundled.

**Thinking on the wire.** Claude Code's `--thinking disabled` does not always
send a `thinking` field: measured against loopback APIs with CLI 2.1.278,
2.1.280 and 2.1.281, a model id the CLI does not recognise as Claude (for
example a DeepSeek model behind an Anthropic-compatible route) gets no field
at all -- and such a route then applies its own default, which may be thinking
on -- while `--max-thinking-tokens N` (an `enabled` request) is sent as
`{"type": "adaptive"}` without the budget. The runner therefore transmits an
explicit `{"type": "disabled"}` or `{"type": "enabled", "budget_tokens": N}`
through the CLI's `CLAUDE_CODE_EXTRA_BODY` variable, merged into the value the
CLI would otherwise see (an `env_from` mapping of that variable if present,
else the inherited one; other fields kept). Because the CLI sends a `thinking`
object from that variable verbatim and it overrides the CLI's own flag, EVERY
explicit request -- `disabled`, `enabled` and `adaptive` -- is checked against
it: a value that is not a JSON object, or whose `thinking` disagrees with the
request, is refused at preflight, before the first evaluation (the error names
thinking types only). `adaptive` is otherwise transmitted by the CLI's flag;
with no `thinking` at all nothing is checked and the CLI default applies
(observed: adaptive thinking on). The runner cannot see the wire, so it
reports `thinking_requested`, `thinking_wire_control` (what it instructed),
`thinking_transport` and `thinking_blocks_observed` (reasoning blocks the model
returned, counted and never read). A reasoning block under a `disabled`
request stops the run as a harness error instead of continuing silently.
`effort` stays an SDK request whose effect is not reported back.

**Native session transcript.** By default the CLI runs with
`--no-session-persistence` and writes no transcript. `session_persistence=True`
drops that flag, so Claude Code keeps its own session JSONL under its config
directory (`$CLAUDE_CONFIG_DIR/projects/<cwd-slug>/<session-id>.jsonl`). Point
the config directory somewhere you collect, for example
`env_from={"CLAUDE_CONFIG_DIR": "MY_SESSION_DIR"}`. The transcript's `assistant`
events carry the model ID each reply reported; a benchmark can audit model
identity from this native record as well as from `runner_report.actual_models`.
The transcript holds the conversation; review it before sharing.

The runner opens one SDK session per solve. It registers only NextEval tools,
disables built-in tools and ambient project settings, and checks the actual SDK
initialization receipt against the generated catalog in both directions. A
missing tool, including `run_line_search`, is an error, not a reduced-tool
fallback; an unexpected extra tool is an error too. The mismatch diagnostic
names the installed SDK and CLI versions. Registration proves registration,
not that every upstream request has been independently inspected.

### Session lifecycle and idle replies

Harness version `nexteval/4` applies a versioned idle-reply policy,
`same-session-correction/1`. Claude Code ends a turn whenever the model
answers without a tool call. When that happens while the task is still open
(no `finalize`, budget left), the runner sends one correction in the **same
SDK session**, so the model keeps its conversation and its choice of what to
do next:

> Continue by calling a tool: read what you need, a sampling-action tool to
> spend evaluations, or finalize.

The text is the one the built-in runner uses; its hash is part of
`describe()`. `idle_corrections` (default 1) bounds corrections per idle
streak; a turn that made a gateway call resets the streak. A further idle
reply stops the run with `stop="model-no-tool-progress"`, which the kernel
records as a harness error (status 9), never as an agent `finalize`.
`idle_corrections=0` restores the strict behaviour of `nexteval/1`, which
ended the session on the first text-only reply. The runner never corrects an
SDK error result, never launches a new agent per decision, and never calls
`finalize` on the model's behalf. Corrections stop when the runner's total
assistant-turn count reaches `max_turns` (`stop="turn-limit"`), and the whole
session, corrections included, stays under the one wall deadline below.

`max_turns` is also passed to the CLI, which enforces it per query. NextEval
additionally counts unique assistant message ids across queries and stops
after the final admitted reply's tools. Multiple SDK content blocks with the
same message id count once. A CLI-originated limit error remains an SDK error;
the adapter's total bound reports `turn-limit`, never `finalize`. The report records `queries`,
`idle_replies`, `corrections_sent`, `assistant_messages` and the SDK's own
`sdk_num_turns`/`sdk_terminal_reason` so both bounds are auditable.
Changing `idle_corrections` changes the harness fingerprint; freeze it per
experiment. `nexteval/1` runs remain comparable only with each other.

### Preflight: refusing invalid configuration before f(x0)

The kernel calls an optional `preflight(settings)` on a runner before the
environment is built and before the initial objective evaluation. `settings` is a read-only mapping
(`dimension`, `maxfev`, `wall_time_limit_s`,
`user_instructions`; keys may be added). A raised exception propagates
unchanged: an invalid configuration costs zero objective calls and opens no
trace. Runners without the method are simply not asked.

`ClaudeCodeTaskRunner.preflight` refuses, in this order: a running asyncio
event loop (`RuntimeError`; use `await asyncio.to_thread(minimize, ...)`), a
missing optional SDK (`ImportError`), an `effort` level the installed SDK does
not declare (`ValueError`, checked against the SDK's own `EffortLevel` type
rather than assumed), a `cli_path` that is not an executable file, and an
`env_from` source variable that is not set (named by variable name only).
The same checks run again inside `run` for drivers that bypass `minimize`.

Both whole-task adapters accept `runtime_versions` for exact CLI/SDK pins;
version mismatches also fail before `f(x0)`. The `claude-code` extra now pins
SDK `0.2.158` (bundled CLI `2.1.280`); `claude-code-legacy` pins SDK `0.2.152`
(CLI `2.1.259`). Install one profile, not both. See
[pinned agent runtimes](runtime-compatibility.md) for the complete matrix,
Codex direct/Code Mode handling, receipt fields and upgrade procedure.

### Isolation and environment

`describe()["isolation_class"]` is `trusted-external-harness`, the
repository's canonical label for a harness that is trusted the way any
locally run tool is. What the label means here:

- The SDK's subprocess transport starts the Claude Code CLI with this
  process's **complete environment**, then applies the `env` overrides the
  runner builds (`env_from` targets, `ANTHROPIC_BASE_URL`, model aliases,
  `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC`, `ENABLE_TOOL_SEARCH=false`).
  `env_from` can add or override a variable; it cannot remove one. Any
  provider key already in the parent environment is therefore visible to the
  CLI process. `describe()` reports `child_environment` and `home`
  (`inherited`, or `mapped` when `env_from` sets `HOME`).
- Tool restriction is not OS sandboxing. The **model** can only call the
  NextEval MCP tools (built-in tools disabled, `strict_mcp_config`, empty
  setting sources), so it has no shell, file or network capability through
  the harness. The **CLI binary** is a same-UID host process that runs
  unconfined. `describe()["os_sandbox"]` is `False`.
- Login and provider behaviour: without `base_url`/`env_from`, the CLI uses
  its existing login state (its configuration directory, or an
  `ANTHROPIC_API_KEY`/`ANTHROPIC_AUTH_TOKEN` already in the environment).
  With `env_from`, the mapped values take precedence for the child. The runner
  never reads, exports, logs or persists credential values, and never wipes or
  edits login state. To isolate the CLI from a personal login, map `HOME` and
  `CLAUDE_CONFIG_DIR` to a dedicated directory through `env_from`, as the wire
  tests do.
- Residual risk, stated plainly: an operator who needs a real filesystem or
  environment boundary must run the whole solve inside an OS sandbox
  (container, bubblewrap, nsjail). See `docs/interop-threat-model.md`,
  transport 4.

### One wall deadline

`wall_time_limit_s` is one global, cooperative budget that starts when the
environment is created and includes the initial evaluation. The task carries
`budgets.wall_time_remaining_s`, what is left when the runner is handed the
task. `ClaudeCodeTaskRunner` derives its session deadline from
`min(timeout_s, wall_time_remaining_s)` and records it as
`session_timeout_s`; it never restarts the clock after `f(x0)`. If the
initial evaluation alone consumes the budget, the kernel returns the recorded
incumbent with status 8 without invoking the runner at all: no session, no
model request. The cancellation closes the SDK subprocess but cannot preempt
a blocking Python objective; use a separate process for a hard objective
deadline. See [deadlines and slow objectives](deadlines-and-slow-objectives.md).

### Turn boundaries and event ordering

One assistant message defines one model-turn boundary; the environment then
executes at most one sampling action per turn and defers the rest unspent
(reads are unrestricted). The boundary is declared by a `PreToolUse` hook
keyed by `tool_use_id`: the hook waits until the runner has consumed the
assistant message that owns that id and verifies its tool name and arguments.
The handler matches that payload to its admission and declares the turn under
the dispatch lock. The CLI writes the assistant message before it asks to run
the message's tools, but the SDK handles the two on different asyncio tasks,
so the order in which the runner observes them is scheduler-dependent. The
id gate removes that dependence. A call whose id never appears is denied; a
call that reaches a tool handler without admission is not dispatched, the
session is interrupted and the run ends as a harness error (`gate_errors` in
the report). Handler arrival order is not assumed to match hook order.
Concurrent identical payloads with different call ids cannot be disambiguated
by the SDK handler interface: they fail closed rather than return a result
under the wrong id. Ordinary sequential identical calls remain supported.
Repeated ids return detached recorded results; changed payloads under an old
id are protocol errors. These cases have offline scheduling regressions and
the ordinary batched path is also covered with the real SDK on loopback.

### Runner metadata and the extension contract

`describe()` is the configuration fingerprint and must be stable per configuration. It
carries: `harness_id`, `harness_version`, `contract` (the task contract the
runner speaks, `nexteval.task-agent/2`), `sdk_version` and
`sdk_effort_levels` (read from the installed SDK; `None` when it is absent),
`cli_path`, `model_requested`, `provider_base_url`, `env_from` (names only),
`prompt_version`/`prompt_sha256`, `tool_schema_version`, `effort_requested`,
`thinking_requested`, `max_turns`, `timeout_s`, `idle_corrections`,
`idle_reply_policy`, `idle_correction_sha256`, `metering_class`,
`turn_boundaries`, `turn_boundary_gate`, `isolation_class`, `os_sandbox`,
`child_environment`, `home`, `preflight` and `session_deadline`.

Requested versus effective: the SDK reports no effective effort or thinking
setting back. The report records the instructed thinking control and what was
observed instead: `thinking_wire_control`, `thinking_blocks_observed`,
`tool_projection` (count, `sha256` of the exact MCP tool list handed to the
SDK and `canonical_sha256` of its portable form, equal to the task's
`tool_schema_sha256` when nothing was lost), `actual_models`
(model ids from assistant messages), `cli_version` and `session_id` from the
init receipt, `usage`, `sdk_result_subtype`, `sdk_terminal_reason`,
`sdk_num_turns` and `api_error_status`. Treat `effort_requested` and
`thinking_requested` as requests until a recorded provider run confirms them.

Public extension fields used by the kernel:

- `uses_external_model = True` on a runner class tells `minimize` that the
  harness owns its model and authentication: `model=`/`options["model"]`,
  `model_call_limit` and `model_token_limit` are rejected before evaluation,
  no metered model handle is bound, and `model_request_count` is `None`. A
  research adapter that manages its own transport must set it to get the same
  conflict checks.
- `preflight(settings)` as described above.
- `bind_model(handle)` for in-process runners that use the kernel-metered
  model.
- Task fingerprints: `task["contract"]` and `task["instructions_version"]`
  (the task contract and instruction text version), `task["instructions_sha256"]`
  (the exact instructions delivered, which include the run's observation
  statement), `task["observation_policy"]` (the declared `objective_noise`, the
  resolved evaluation cache and the statement version), `tool_schema_version`
  and `tool_schema_sha256` (the portable presentation), and
  `task["catalog"]["fingerprint"]` (the canonical catalog). The root export
  `tool_schema_fingerprint(task["tools"])` reproduces `tool_schema_sha256`
  so benchmark code can verify it without private imports.
- `task["user_instructions"]` carries the user guidance when it is nonempty.
- `task["budgets"]["wall_time_remaining_s"]` as described above.

All of these imports work without the optional SDK installed; only running
the Claude runner needs it.

## Shared task-session lifecycle contract

`nexteval.task-session/1` names the lifecycle behaviour every whole-task
harness that keeps a model conversation open for a solve must share, so that
results from different vendors are comparable at the lifecycle level even
though their SDK mechanics and context handling differ. The packaged Claude
runner and the built-in `ToolCallingTaskRunner` declare it in `describe()`
(`lifecycle_contract`); a Codex app-server adapter must declare and satisfy
the same rows before its results are pooled with either.

| Row | Required behaviour | Shared helper | Contract tests |
| --- | --- | --- | --- |
| Session identity | One logical session or thread per solve; a corrective follow-up stays on it; tools never start a fresh agent. | the harness's own transport | `test_task_session_contract.py`, `test_claude_wire.py::test_idle_reply_is_corrected_in_the_same_session` |
| Turn versus task | A turn that ends without a tool call while the task is open is an idle reply, not a finalize: correct with `IDLE_CORRECTION_TEXT` once per idle streak, then stop with `IDLE_STOP` (a harness error). Genuine provider errors are never corrected away. | `IdleCorrectionPolicy` | `..._is_corrected_...`, `..._repeated_idle_...`, `..._sdk_error_result_is_never_corrected` |
| Environment inputs | The shared system/task/user messages, the portable tool catalog and an exact registration receipt in both directions. | `build_task_messages`, `portable_tool_specs`, `check_tool_registration`, `tool_schema_fingerprint` | `test_tool_visibility_receipt_is_exact_in_both_directions` |
| State ownership | The harness owns the conversation; the ledger, incumbent and method state stay in the environment and survive a follow-up. | the gateway | every scenario test asserts `nfev == ledger_length` |
| Termination | `finalize`, an exhausted evaluation budget or the wall deadline end the task cleanly with the best point and full history; a method's resolution floor is local, not a task stop; no repeated post-terminal calls. | the gateway's terminal payload and the `PostToolUse`/interrupt stop | `..._exhausted_budget_...`, `..._finalize_completes_...` |
| Retry | An idle correction, a transport retry and a crash recovery are distinct. A redelivered call id is served from the record, never re-executed; equal parameters under a new id are a new call. | `ExecutedCalls` | `..._lost_response_is_served_from_the_record...`, `test_redelivered_tool_use_id_is_served_from_the_record` |
| Budget | One solve-wide wall clock including initialization and corrections; no fresh time, token or turn allowance on a follow-up beyond the documented per-query CLI limit. | `session_deadline_s`, `budgets.wall_time_remaining_s` | `..._timeout_before_initialization_...`, `..._timeout_after_initialization_...` |
| Preflight and errors | Configuration checks precede the initial evaluation; a provider timeout is not the global deadline; interrupted numeric data are kept and never labelled clean. | `preflight(settings)`, the kernel's stop classification | `test_preflight_refuses_...`, `..._interrupted_session_preserves_incumbent_and_ledger` |
| Isolation | No prior-task memory, ambient project instructions, extra tools or evaluator data; the real residual access is recorded (`isolation_class`, `child_environment`, `os_sandbox`). | the harness's `describe()` | `test_describe_is_the_truthful_public_contract` |
| Evidence | Requested versus observed model/effort, versions, tool schema hash, prompt layers, session/turn ids, correction count and reason, terminal cause, usage, partial-data status. | `session_report` skeleton plus harness receipts | `test_session_report_carries_the_shared_evidence_keys` |

The shared names are root exports: `TASK_SESSION_CONTRACT`,
`IDLE_REPLY_POLICY`, `IDLE_CORRECTION_TEXT`, `IDLE_STOP`,
`IdleCorrectionPolicy`, `TurnBoundaries`, `ExecutedCalls`,
`session_deadline_s` and `session_report`, next to `build_task_messages`,
`portable_tool_specs`, `check_tool_registration`, `tool_schema_fingerprint`
and the `preflight(settings)` hook. They are pure bookkeeping and import
without any vendor SDK. `tests/test_task_session_contract.py` drives a
scripted reference harness built from them through the kernel for every row
above; it proves that the bookkeeping composes with the environment, not
that any vendor runtime behaves.

Replay requires a nonempty call id. The built-in runner accepts calls without
an id but executes each as a new call, without claiming replay protection.
The Claude and Codex adapters require ids in their runtime protocols.
Non-finite argument values remain subject to gateway validation; constructing
an internal replay key does not validate, normalize or accept them.

Identical labels such as `medium` do not establish identical reasoning
budgets across vendors, and context compaction or memory differ per harness.
Those differences stay visible in `describe()` and the report; they are part
of the harness under comparison, never flattened.

## Codex whole-task runner

`CodexTaskRunner` now implements the shared lifecycle using Codex app-server.
See the [Codex task runner guide](codex-task-runner.md) for the public API,
existing-login and Responses-provider setup, version requirements, test
evidence and limitations. It uses the same common prompt, portable tools,
idle-correction policy, evaluation gateway and solve-wide deadline as Claude.
Real CLI 0.154.0/0.156.1 loopback tests observe all 18 tools, direct/Code Mode
callbacks and same-thread correction;
live provider equivalence is not claimed. The app-server offers no full tool
registration receipt, so per-run `actual` and `matched` remain unknown.

## Custom harnesses, including Codex

The public `AgentRunner` contract remains `run(task, gateway)` plus `describe()`,
with the optional `preflight(settings)` and `bind_model(handle)` hooks.
`task["tools"]` contains the portable, catalog-generated presentation.
Existing adapters that forward it inherit the schema fix without maintaining
their own tool definitions. The environment still validates every request
against its original canonical schemas, including bounds and conditionals.

Use these public helpers instead of extracting a prompt through a fake model:

```python
from nexteval import (
    build_task_messages, check_tool_registration, portable_tool_specs,
    tool_schema_fingerprint,
)

messages = build_task_messages(task)       # system + user/task, including user guidance
specs = portable_tool_specs(task["tools"]) # detached and idempotent
assert tool_schema_fingerprint(task["tools"]) == task["tool_schema_sha256"]
# After obtaining the runtime's actual receipt, normalize its tool namespace:
receipt = check_tool_registration([s.name for s in specs], registered_names,
                                  runtime={"sdk_version": "...", "cli_version": "..."})
```

The portable projection is schema-aware: it descends only through JSON
Schema keyword positions (`properties`, `items`, `prefixItems`, `allOf`,
`anyOf`, `oneOf`, `if`/`then`/`else`, `additionalProperties`, `$defs`, ...)
and describes the gateway-enforced metadata (`minimum`, `maximum`,
`exclusiveMinimum`, `exclusiveMaximum`, `multipleOf`, `default`) on each
subschema. A parameter literally named `default`, `minimum`, `description`
or `properties` is a parameter and stays exactly as declared; the value of a
`default` and the members of an `enum` are data and are never annotated. The
output is detached from the input and idempotent, and the shipped catalog's
fingerprint is unchanged by this rule.

`tool_schema_version` and `tool_schema_sha256` identify the presentation in the
task. Built-in and Claude reports retain schema receipts. A requested allowlist
is not an actual registration receipt. Deferred/discoverable tools and upstream
transmission require separate evidence; unknown visibility must not be marked
as verified. No fixed tool count is assumed.

`CodexTaskRunner` is the packaged whole-task runner for Codex. Claude tests do not certify Codex/GPT
tool visibility or provider behavior; each adapter has independent wire tests.

## Guidance and experimental reproducibility

`user_instructions=None` (or an empty string) adds no user guidance. Nonempty
text supplements, but does not replace, the fixed system instructions. It never
changes gateway validation, budgets or allowed objective access. Custom runners
receive the text in their task (`user_instructions`); the built-in, Claude Code
and Codex runners deliver it as part of the task message. Evaluator isolation is
not relaxed for guidance. See [interop](interop.md).

Enabled traces can retain user guidance as part of the effective options. Treat
it as model-visible, potentially persisted data. Do not include secrets or
evaluator-only identities, optima, formulas, seeds or clean scoring values in
benchmark guidance. A solver user can describe their own problem; a benchmark
must separately freeze and audit the permitted information policy.

The shared portable schema adds explicit constraint descriptions. It changes
model-visible information even when the numerical implementation is unchanged.
New comparisons must freeze that version on both sides; old results stay tied
to their original manifests. This change does not retroactively certify old
Claude experiments or require rerunning unrelated model studies.

## Credential redaction in SDK diagnostics

SDK error text can quote the environment. The runner removes exact values
before recording `runner_report["sdk_error"]` and then applies the shared
credential-pattern redaction. Which values: every `env_from` mapping whose
target or source name is credential-bearing, at any length (an explicitly
mapped short secret stays protected), and every inherited environment
variable with a credential-bearing name whose value is at least eight
characters long. Names are classified by whole `_`-separated tokens
(`ANTHROPIC_API_KEY`, `GITHUB_TOKEN`, `PGPASSWORD`), never by substring, so a
setting such as `TOKENIZERS_PARALLELISM=false` is not a credential and the
word `false` is left intact in diagnostics. The kernel redacts the report and
`runner_error` again before they reach the result or a trace.

## Verified scope

The integration has offline SDK-boundary tests (`tests/test_claude_task_runner.py`,
a fake SDK that emulates init receipts, tool_use ids, PreToolUse/PostToolUse
hooks, multi-query sessions and adverse event ordering) and an opt-in real
SDK/CLI test against a loopback fake Messages API (`tests/test_claude_wire.py`).
The latter checks actual tool transmission, line-search execution, guidance,
same-session idle correction, PreToolUse admission, CLI turn-limit results
and shutdown without a paid model; `tests/test_claude_wire_contract.py` checks
the transmitted `thinking` control for Claude and non-Claude model ids, the
fail-closed stop on returned reasoning under `disabled`, and that every wire
tool schema keeps the portable names, types, enums, numeric bounds and
conditional text (run with the bundled CLI 2.1.280 and with 2.1.278/2.1.281
via `NEXTEVAL_TEST_CLAUDE_CLI`). Provider-specific authentication, effort,
model identity and live numerical performance still require a bounded
real-endpoint preflight. This is a trusted external harness with
tool restriction, not a hostile-agent OS sandbox.

SDK interface reference: [Anthropic Python Agent SDK](https://github.com/anthropics/claude-agent-sdk-python).
