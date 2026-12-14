# Interoperability: external agents as task runners

The interoperability boundary is the **task contract**
(`nexteval.task-agent/2`), not any product's SDK: one serializable task
description (`nexteval.dfo-task/1`) and a gateway whose every call is counted,
validated and dispatched by the trusted environment. An external agent runtime
is a task runner like the built-in one; it receives exactly the task and tool
results the built-in runner receives.

## What crosses the boundary

The task carries the dimension, the start point and its observed value, the
budgets, the task instructions (with their version and hash), the observation
declaration, the tool schemas (portable JSON Schema with a fingerprint), the
catalog fingerprint and the memory budget. `build_task_messages` renders the
system prompt (`task-shared/1`) and the task message; the built-in, Claude Code
and Codex runners all use it.

What is never in a task: the objective, the mutable ledger, kernel
control-flow state beyond the documented reads, credentials, host paths, trace
locations, benchmark identities or optima.

**Optional `user_instructions`.** When the solve was given
`options["user_instructions"]`, the task carries it as a top-level string
field; it is absent otherwise. It is user guidance, not a system instruction:
it never changes validation, budgets or the tool menu.

## Runtimes

1. **In-process `TextModel`** — `AnthropicCompatClient` (Anthropic protocol:
   Anthropic API, Anthropic-compatible gateways, DeepSeek's
   `/anthropic` endpoint) and `OpenAICompatClient` (OpenAI protocol:
   DeepSeek native, any OpenAI-compatible gateway; preserves
   `reasoning_content`). `AzureOpenAICompatClient` is separate because Azure
   uses `api-key`, deployment URLs, and a required `api-version`. All three:
   exactly one HTTP POST per `complete()`, no
   internal retries, token held privately, provider error bodies sanitized
   (configured secret redacted, detail capped). Metered by
   `MeteredTextModel`: `model_call_limit` is a strict bound on wire requests.
   The built-in `NativeToolRunner` drives them.

2. **`ClaudeCodeTaskRunner`** — one Claude Agent SDK session per solve; the
   gateway is exposed as in-process MCP tools and nothing else is
   registered. See [agent configuration](agent-configuration.md).

3. **`CodexTaskRunner`** — one Codex app-server thread per solve with the
   gateway as dynamic tools. See [the Codex guide](codex-task-runner.md).

External runtimes manage their own authenticated model transport
(`uses_external_model = True`); `minimize` then refuses `model=` and
in-process model limits for them.

## Metering classes — never pool them

| class | what is counted | enforced by |
|---|---|---|
| in-process metered | provider wire requests and tokens | `MeteredTextModel`; `model_call_limit` / `model_token_limit` |
| external SDK reported | what the external runtime reports about its own turns | the runtime's own limits (`max_turns`, timeouts) |

An external program's *internal* provider calls, retries, and token spend are
invisible to the kernel and accounted by that program's own plan. Every
gateway call, every objective evaluation and the wall clock are metered by
the kernel for both classes. Results from the two metering classes answer
different budget questions and must be reported as such.

## Model specifications

A model can be given as a client, the string `"env"`, or a provider
specification mapping (`nexteval.models.spec.build_model`). Specifications are
committable by construction: credential-bearing keys are refused at every
depth (providers read the environment), and the run manifest removes them
again regardless of how the specification was built.
