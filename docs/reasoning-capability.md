# Models that will not stop reasoning

Some endpoints no longer let you turn thinking off. Reasoning is emitted
before the answer and shares the completion ceiling with it, so a ceiling that
looks generous can be consumed entirely by reasoning and the call returns **no
actionable text**. Retrying changes nothing: the model reasons again.

This was reported from a GLM 5.3 Flash endpoint at a 2048-token ceiling. It is
not a GLM problem. It is a property some endpoints have, so NextEval models it
as a **declared provider capability**, never inferred from a model name.

## The three capabilities

```python
OpenAICompatClient(..., reasoning_capability="controllable" | "mandatory" | "unknown")
```

| value | meaning | what a corrective turn does |
|---|---|---|
| `controllable` | thinking can be disabled | sends the correction with `thinking: {"type": "disabled"}`, but only if you configured a `thinking` field in the first place |
| `mandatory` | thinking cannot be disabled | leaves your thinking config alone and gives the correction a **larger ceiling** — the only lever left |
| `unknown` | not established (**default**) | budgeted like `mandatory`; no disable directive is sent and nothing is asserted |

`unknown` is the default deliberately. It preserves the previous wire
behaviour exactly when you pass no new arguments, and it is the honest state
before someone checks.

**A `mandatory` endpoint never receives a disable directive.** Sending one
would be rejected or silently ignored, and the run record would then claim
thinking was off when it was not.

## Configuring it through a model specification

The usual path is a credential-free provider specification in the options:

```python
solve(fun, x0, options={
    "model": {
        "provider": "openai-compat",
        "base_url": "https://your-endpoint/v1",
        "model": "your-model-id",
        "reasoning_capability": "mandatory",
        "corrective_max_tokens": 4096,
        "output_reserve_tokens": 512,
    },
})
```

The same keys work for `"provider": "anthropic-compat"`, which also takes
`thinking`, `thinking_budget_tokens`, `thinking_purposes`.

**Credentials are never spec keys.** They are read from the environment, and a
spec containing `api_key`, `auth_token` or similar is refused — as is a
misspelling like `reasoning_capabilty`, so a typo cannot silently leave the
setting off.

The resolved description carries the capability and both ceilings, so two runs
that differ in reasoning capability are distinguishable as experimental
conditions and cannot be pooled by accident.

## This applies to the Anthropic-shaped adapter too, and there it is worse

`AnthropicCompatClient` takes the same `reasoning_capability` argument, and it
matters more there. Its recovery was to resend the corrective turn with
thinking off. Measured against a mandatory-thinking endpoint:

```
thinking omitted                -> 200, valid action, thinking block present
thinking {"type":"disabled"}    -> HTTP 400 InvalidParameter: thinking.type `disabled`
```

So on a mandatory endpoint that recovery does not merely fail to help — it
turns **every** corrective call into a provider error, and the decision is
lost to a transport failure rather than to the formatting problem the repair
existed to fix.

With `reasoning_capability="mandatory"` (or `"unknown"`) the adapter keeps its
configured thinking mode on corrective turns and never sends the rejected
directive. The default stays `"controllable"` there, which preserves the
existing behaviour for endpoints that do accept it.

`AnthropicCompatClient` takes `corrective_max_tokens` as well, and on a
mandatory endpoint you want it: not sending the rejected directive avoids an
HTTP 400, but on its own it leaves the corrective turn repeating the very
ceiling that starved the attempt. The ceiling is the only lever that remains.

It is refused **at construction**, against the reserve that will actually
apply — the resolved one, including its default of 1536 and any
`NEXTEVAL_OUTPUT_RESERVE_TOKENS` value, not the argument you happened to pass.
What the floor is depends on what the thinking mode declares:

| `thinking` | corrective ceiling must be at least | why |
|---|---|---|
| `"enabled"` | `thinking_budget_tokens + output_reserve_tokens` | both numbers are declared |
| `"auto"` | `output_reserve_tokens` alone | auto sends no `budget_tokens`; the provider decides whether and how much to think, so adding a budget would invent a number. The ceiling must still hold the answer reserve, and that much is checkable |
| `"disabled"` | not checked | reasoning is off |

This remains a configuration guard. It refuses a setup with no room to answer
even in principle; it does not make provider reasoning stop, and no finite
reserve can.

## Ceilings

```python
OpenAICompatClient(
    base_url=..., model=...,
    reasoning_capability="mandatory",
    corrective_max_tokens=4096,   # ceiling for the ONE corrective turn
    output_reserve_tokens=512,    # refuse a ceiling with no room to answer
    extra_body={"thinking": {"type": "enabled"}},
)
```

- `corrective_max_tokens` applies only to `repair` / `session_repair`. Every
  other purpose keeps the request's own ceiling, so **experimental budgets are
  not silently inflated** — a corrective turn is a separately metered model
  call and its effective ceiling is recorded as
  `provider_meta.max_tokens_effective` alongside `max_tokens_requested`.
- `output_reserve_tokens` refuses, at startup and again per request, a ceiling
  smaller than the reserve.

**The reserve does not make reasoning stop.** Nothing request-side can
guarantee that on a mandatory endpoint. It only refuses a configuration that
has no room to answer even in principle.

## When the correction also fails

The built-in task runner retries a truncated reply that carried no
dispatchable tool call a bounded number of times (`truncation_recovery`; by
default twice, doubling the requested token limit up to `4 * max_tokens`). An
unusable call is never dispatched. When the retries are exhausted, the agent
session ends with an auditable reason naming truncation; under
`FallbackRunner` the autopilot then completes the run, and what it spends is
reported as **fallback** — never as a successful agent action.

## Wire-parameter caveats

- This client sends **`max_tokens`**, which is what most
  OpenAI-compatible endpoints expect. OpenAI's own reasoning models expect
  `max_completion_tokens` instead. Use `max_tokens_field="max_completion_tokens"`
  for those endpoints rather than editing the adapter.
- `max_tokens_field` accepts **only** those two names. It is not a free-form
  field: `max_tokens_field="model"` would otherwise build a body whose `model`
  value was a token count, and a typo like `max_token` would send no ceiling at
  all. Both are refused at construction.
- **Some endpoints cap the ceiling at 4096.** A larger
  `corrective_max_tokens` may be rejected outright with
  `InvalidParameter: max_tokens`. Check your endpoint's limit before raising
  it; a rejected corrective call is a provider error, not a repair.
- The exact syntax for a thinking toggle is **provider-specific and not
  something this adapter guesses**. Pass whatever your endpoint documents
  through `extra_body`, and if a corrective turn needs different fields, pass
  those through `corrective_extra_body`.

## What is recorded

`describe()` — and therefore the run manifest and the frozen configuration —
carries `reasoning_capability`, `corrective_max_tokens`,
`output_reserve_tokens`, `max_tokens_field`, and the *key names* of both
extra-body maps. Values are not recorded, so nothing secret is written.

Per call, **both adapters** record the same normalized reasoning fields in
`provider_meta`: `purpose`, `reasoning_capability`, `max_tokens_requested` and
`max_tokens_effective`. Each adds its own transport fields on top — the
OpenAI-shaped one `finish_reason`, `reasoning_tokens`, `reasoning_chars`,
`max_tokens_field`; the Anthropic-shaped one `stop_reason`, `thinking_effective`,
`reasoning_blocks`, `reasoning_chars`.

`max_tokens_requested` and `max_tokens_effective` differ exactly when a
corrective ceiling applied, so a trace says which ceiling a correction really
ran under instead of leaving it to be assumed.

**Raw hidden reasoning is never stored** — only counts and lengths. Two runs
whose endpoints differ in `reasoning_capability` are not the same experimental
condition and must not be pooled.
