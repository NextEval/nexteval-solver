# Codex task runner

`CodexTaskRunner` runs a whole solve in **one Codex app-server thread**.
Codex owns conversation history, reasoning and context management. NextEval
owns the objective, evaluation ledger, method state, tools and incumbent.
This is not `codex exec` restarted for every evaluation or decision.

## Existing CLI login

Install Codex CLI separately and log in using its supported procedure. This
adapter requires **codex-cli >= 0.154.0**; use the pinned recommended version
**0.156.1**, or the legacy profile **0.154.0**. Both profiles have real-CLI
direct and Code Mode loopback tests. It uses POSIX pipes/process groups;
Windows is unsupported. See [pinned runtimes](runtime-compatibility.md) for
installation, exact version enforcement and the compatibility gate.

```python
from nexteval import CodexTaskRunner, minimize

runner = CodexTaskRunner(model="gpt-5.5", effort="medium")
result = minimize(
    fun, x0, runner=runner,
    options={
        "maxfev": 100,
        "wall_time_limit_s": 3600,
        "user_instructions": "Prefer continuing a promising campaign.",
    },
)
```

Use a model id available to your account, not necessarily this example.
Do not also pass `model=` to `minimize`: the external runner owns model and
authentication. Existing `CODEX_HOME` and login are used in place. The adapter
does not log in, copy credential files, or store their contents in artifacts.

## Responses-compatible API

```python
runner = CodexTaskRunner(
    model="your-provider-model-id",
    effort="medium",
    base_url="https://your-provider.example/v1",
    env_from={"OPENAI_API_KEY": "MY_PROVIDER_API_KEY"},
)
```

`env_from` contains environment **names**, not secret values. Alternatively,
omit `base_url` and pass `model_provider="your-codex-provider"` to use a named
provider already configured in Codex. This is Codex's Responses transport;
an arbitrary Chat Completions endpoint is not interchangeable with it.
Provider authentication and live model availability require a separate smoke
test. A loopback test proves protocol behavior, not account access.

## Lifecycle settings

| Setting | Default | Meaning |
|---|---|---|
| `model` | required | Requested model id; rerouting or a settings mismatch fails explicitly |
| `effort` | `None` | Runtime effort request; resolved setting recorded; labels are not equivalent token budgets across vendors |
| `max_turns` | `408` | Upstream model responses, including responses across corrective follow-ups; `None` removes this adapter cap |
| `idle_corrections` | `1` | Corrections per consecutive idle streak; `0` stops on the first nonterminal completion |
| `timeout_s` | `None` | Additional session time cap, bounded by the solve's remaining wall budget |
| `max_output_bytes` | `67108864` | Total stdout/stderr transport bound; exceeding it returns a harness error |
| `cli_path` | `codex` | Executable path or PATH name |
| `prompt_version` | `task-shared/1` | The only prompt. Same NextEval prompt builder as Claude and the built-in task runner |
| `runtime_versions` | `None` | Optional exact pins, e.g. `{"cli": "0.156.1"}`; checked before any evaluation |

Both Codex and Claude use `nexteval.task-session/1`: the same correction text,
one sampling action per admitted reply/window, replay protection by call id, and one
global wall deadline. Equal arguments under a **new** call id remain a new
action; retransmitting an already executed id does not spend evaluations again.
The call's tool name and arguments must also match the original payload;
changing them under an old id is a protocol error. The current adapter
fingerprint is `codex-app-server-dynamic-tools` / `nexteval/3`.

Direct calls use exact raw response/call IDs. Code Mode nested calls use a
completed `exec`/`wait` response window plus a matching dynamic-tool start
receipt. The protocol does not expose exact child-to-parent response IDs;
the report records that limitation, rather than fabricating attribution.
All nested calls in a window share one sampling allowance. See
[transport semantics](runtime-compatibility.md#direct-calls-and-code-mode).

A tool request whose upstream reply attribution never arrives fails with a
protocol error after at most five seconds, including when no solve deadline
is configured. This only bounds already-emitted protocol events; it does not
limit model thinking or objective evaluation time. The owned process group is
closed before its temporary working directory is removed.

After a nonterminal text-only turn ends, the correction goes to the **same
thread** with its history intact. This is live-session continuation, not
process-crash recovery. A crashed process is not automatically restarted or
replayed. Errors and deadlines preserve the environment's recorded incumbent
and trace; an error is never silently relabeled as an agent `finalize`.
The adapter cannot preempt a blocking Python objective evaluation.

## Tools, prompts and isolation

The same `build_task_messages` and `portable_tool_specs` helpers supply the
NextEval system prompt, user guidance and full tool catalog to all three
harnesses. Shell, browser, project instructions, ambient MCP servers, plugins,
skills, host environments, user-question tools and notification commands are
disabled. Codex and Claude still have different internal context-management
implementations; matching NextEval inputs does not erase those differences.

**This is a trusted local harness, not an OS sandbox.** The CLI runs as the
same user and inherits the parent's environment plus `env_from`. Tool
restrictions limit the model interface, not what a malicious CLI binary could
read. Use a separate OS/container boundary for untrusted runtimes.

Codex currently exposes no complete dynamic-tool registration receipt.
`runner_report.tool_registration` therefore records `actual=None` and
`matched=None`, never a fabricated match. The opt-in real CLI test independently
observes all 18 tools at a loopback model endpoint; a future CLI version needs
that gate rerun. Runtime settings receipts also do not prove the provider's
actual backend model identity (`upstream_model_verified=False`).

```sh
RUN_CODEX_WIRE_TESTS=1 python -m unittest discover -s tests -p test_codex_wire.py -v
```

The tests use a temporary home, fake credentials and a loopback HTTP server.
They verify the actual upstream tool set, `run_line_search`, batched actions,
termination, and same-thread correction without a paid model call, and compare
every transmitted tool schema with the task's portable projection. Observed
with codex-cli 0.156.1: the CLI drops `minimum`, `maximum` and `default` from
the schemas it sends; every such constraint still reaches the model in the
property's description ("Gateway-validated parameter metadata"), and the
gateway keeps enforcing it. `runner_report.tool_projection` records the count
and content hashes of the exact dynamic-tool list handed to the app server.

Results obtained with another adapter must not be relabeled as runs of this
adapter. Always retain solver SHA, CLI version, model/effort,
harness id/version, lifecycle contract, prompt and tool fingerprints.
