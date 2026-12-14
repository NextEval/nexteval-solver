# Pinned agent runtimes

The whole-task adapters support different vendor tool transports without
changing NextEval's numerical tools, prompt, evaluation ledger or incumbent.
Pin the **solver commit, CLI, SDK, model and effort** for an experiment. A CLI
version alone does not determine a model's tool mode or prove provider access.

## Installation profiles

The machine-readable source of truth is
[`runtime_versions.json`](https://github.com/NextEval/nexteval-solver/blob/main/src/nexteval/interop/runtime_versions.json).
It is included in the wheel and drives the `agent-compatibility` CI matrix.

| Profile | Codex CLI | Claude Agent SDK | Bundled Claude Code CLI |
|---|---|---|---|
| `recommended` | `0.156.1` | `0.2.158` | `2.1.280` |
| `legacy` | `0.154.0` | `0.2.152` | `2.1.259` |

```sh
# Recommended. Codex is a separate executable, not a Python dependency.
npm install -g @openai/codex@0.156.1
python -m pip install 'nexteval[claude-code]'

# Alternatively, in a separate environment, use the legacy profile.
npm install -g @openai/codex@0.154.0
python -m pip install 'nexteval[claude-code-legacy]'
```

The two Python extras pin the SDK exactly. Do not install both in one
environment. The SDK wheel supplies its CLI; a globally installed `claude`
does not replace it unless `cli_path` is explicitly set. Retain the solver
version/commit in your dependency lock as well. These instructions do not
install a login or API credentials.

For an unreleased source checkout, use `python -m pip install '.[claude-code]'`
(or `'.[claude-code-legacy]'`) from that checkout instead of the PyPI command.

## Enforcing pins

```python
from nexteval import ClaudeCodeTaskRunner, CodexTaskRunner

codex = CodexTaskRunner(
    model="gpt-5.6-sol", effort="medium",
    runtime_versions={"cli": "0.156.1"},
)
claude = ClaudeCodeTaskRunner(
    model="your-provider-model", effort="medium",
    runtime_versions={"sdk": "0.2.158", "cli": "2.1.280"},
)
```

`runtime_versions=None` keeps compatibility with existing code. Explicit
pins must be exact stable versions, not ranges; a mismatch fails **before
the initial objective evaluation**. Codex versions below `0.154.0` remain
unsupported. Other versions may work but are not certified by a matching
profile. `describe()` and `runner_report.runtime_compatibility` retain the
observed versions, requested pins and matched profile. The tested Claude
executable is passed explicitly to the SDK and checked again against its
session initialization receipt.

From a source checkout, inspect an installation without login or model calls:

```sh
python tools/check_runtime_profile.py recommended codex
python tools/check_runtime_profile.py recommended claude-code
```

## Direct calls and Code Mode

Codex chooses tool transport using its model catalog as well as feature
settings. A `code_mode_only` entry cannot be made direct merely by disabling
the optional Code Mode flag. The adapter handles both transports; it never
rewrites the model catalog to force GPT-5.6/6 to behave like GPT-5.5.

- **Direct:** a dynamic callback is matched to its raw `function_call` ID.
- **Code Mode:** a raw `exec`/`wait` response opens an action window. Each
  nested callback needs a matching `dynamicToolCall` start receipt, allowed
  tool, matching arguments, and the current thread/turn. All nested calls
  in that window share one sampling-action allowance, including batched calls.
- **Yield and wait:** a subsequent `wait` response opens a new window. A
  replayed child ID keeps its original allowance and recorded result.

The supported app-server protocol provides **no exact parent response ID**
for a nested callback. A response window is a conservative scheduling rule,
not proof of the parent of a yielded cell. Reports therefore record
`nested_parent_response_verified=False` and the observed transport in
`runner_report.tool_protocol`. Do not pool direct and Code Mode results
as if their internal scheduling were identical. Tools, budgets and replay
protection remain shared; read-only calls never grant extra sampling budget.

It does not loosen arbitrary tools, response validation, thread
identity, evaluation budgets or replay checks.

The Claude harness fingerprint is `nexteval/4`: runtime preflight, explicit
CLI resolution and initialization-version checks are observable runner changes.
Its version probe inherits the parent environment plus `env_from` overrides,
just like SDK execution, including PATH-dependent executable wrappers.

When calling a runner directly, perform `preflight()` before starting the
session deadline. Its CLI version probe has a separate ten-second timeout;
the automatic probe in `run()` is skipped only when the deadline is already
exhausted. `minimize()` performs preflight before objective evaluation.
Consumers should use `report.get("tool_protocol")` for sessions that produce
no tool events. A yielded Code Mode callback without a current exec/wait
response window fails closed rather than receiving an unverified allowance.

## Compatibility gate and future changes

CI installs both exact profiles and runs the real CLIs against local fake
Responses/Messages endpoints, with no paid requests. Tests cover tool
projection, direct and nested calls, Code Mode batching/yield/wait, same-session
correction, termination, and Claude thinking controls. Separate offline tests
exercise malformed, foreign, replayed and mismatched events. These are
**protocol tests**, not live model-quality or account-access tests.

For an upgrade: change one isolated installation, run these gates, review any
vendor event changes in `interop/codex_protocol.py` or `interop/claude_task.py`,
then update the pin manifest and this table together. Do not scatter version
comparisons through the numerical engine, relax a safety check without a
replacement invariant, or silently relabel old experiments.

```sh
RUN_CODEX_WIRE_TESTS=1 python -m unittest discover -s tests -p 'test_codex*.py' -v
RUN_CLAUDE_WIRE_TESTS=1 python -m unittest discover -s tests -p 'test_claude*.py' -v
```

Set `NEXTEVAL_TEST_CODEX_CLI` to test a separately installed Codex executable.
The Claude wire-contract tests also accept `NEXTEVAL_TEST_CLAUDE_CLI`; the
profile gate uses the SDK's bundled executable by default. A custom CLI/SDK
combination needs its own full receipt. Live authentication and model routing
require a separate bounded smoke test before launching experiments.
