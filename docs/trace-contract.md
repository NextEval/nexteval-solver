# Solver Trace Contract

This page defines the stable filesystem artifact emitted by NextEval when
persistent tracing is enabled. It is intended for `nexteval-analysis`,
research pipelines, and downstream benchmark adapters.

## Vocabulary

| Term | Meaning |
|---|---|
| **Solver Trace** | NextEval's exact, kernel-owned run artifact. It records the objective ledger, validated actions, transitions, and sanitized accounting. |
| **Evaluation Ledger** | The ordered `evaluation` events for actual calls to `fun`, including failed and non-finite calls. |
| **Agent Trajectory** | An external agent-trajectory artifact (ATIF) such as `agent/trajectory.json`. It records an external agent session and is not a Solver Trace. |
| **Research Bundle** | A research-layer directory that may package a Solver Trace, Agent Trajectory, baselines, and metadata. Its `trajectory-bundle-manifest.json` is not a trace schema. |

The old terms `native trace`, `native run`, and `Native Solver` are not used in
new public output. They remain accepted as compatibility names in downstream
readers. `native` may still describe a provider's native tool-call protocol.

## Layout

The canonical run root is `<run_dir>/<run_id>/`:

```text
<run_id>/
  manifest.json          # required for persistent traces
  summary.json           # required for persistent traces
  events.jsonl           # present for trajectory/debug/develop tiers
  prompts.jsonl.gz       # optional, only when explicitly captured
```

`trace="summary"` writes the manifest and summary but no event stream.
`trace="trajectory"`, `"debug"`, and `"develop"` also write `events.jsonl`.
Prompt bodies and hidden chain-of-thought are never implied by the presence of
a trace; prompt capture is a separate, sanitized opt-in.

## Envelope and identifiers

Every persisted JSON object has:

```json
{
  "schema": "nexteval.trace/2",
  "artifact_kind": "solver_trace"
}
```

Every event line additionally has a strictly increasing per-run `seq`, a
`type`, and a `payload` object:

```json
{
  "schema": "nexteval.trace/2",
  "artifact_kind": "solver_trace",
  "seq": 17,
  "type": "evaluation",
  "payload": {"eval_id": 4, "x": [0.1, 0.2], "value": 3.5}
}
```

Use these exact identifiers when joining streams:

| Identifier | Join scope |
|---|---|
| `eval_id` | One objective evaluation and its ledger record |
| `decision_id` | A controller decision, its action, evaluations, and transitions |
| `tool_call.index` + `decision_id` | A gateway/tool call |
| `model_call.call_index` + `decision_id` | A model request |
| `campaign_id` + `decision_id` | A bounded multi-step method campaign |

Timestamps are descriptive metadata only. Analysis tools must not use them as
approximate join keys.

### Campaign continuation receipt

A trust-region `campaign` event may include `continuation_receipt`. This is
trace-only diagnostic metadata, not part of the agent-visible tool result:

| Field | Meaning |
|---|---|
| `mode` | How this campaign started: `fresh`, `reset`, `rebuild`, or `exact` |
| `reason` | Human-readable explanation of that start mode |
| `paused_by` | How this current campaign ended, including natural stops; not why the previous campaign ended |

For example, `mode="exact"` with `paused_by="stalled"` means that a paused
campaign resumed exactly and subsequently stalled. It does not mean a
previously stalled campaign was resumed exactly. An exact continuation can
spend zero evaluations when reporting a method stop pending at the previous
cap boundary. Use the event's `evaluations` and ledger records to count work,
not the number of continuation receipts. Older traces omit this metadata;
absence must not be interpreted as a verified restart or exact continuation.

## Required interpretation

The manifest carries package/runtime provenance, effective options, execution
mode, model/harness descriptions, toolset fingerprints, trace configuration,
and sanitized metadata. It must not contain credentials or the objective
identity.

The summary is the stable run-level interface. Consumers should use
`nfev`, `ledger_length`, `best_value`, `best_x`, `status`,
`success`, `completion_quality`, `comparable_under_budget`, termination
information, `fallback_count`, `invalid_action_count`,
`model_request_count`, `gateway_call_count`, `controller_action_count`, and
`method_step_count`. Older fields such as `agent_calls`, `tool_calls`, and
`final_radius` remain for compatibility but should not be used as proxies for
model requests or cross-method evaluation counts.

The kernel owns the trace and writes evaluation events mechanically. An agent
cannot skip, forge, or rewrite ledger records. A truncated run may therefore
contain a valid event prefix; consumers must use the summary and completion
fields to decide whether it is eligible for a comparison.

## Compatibility

Readers should accept `nexteval.trace/2`. New runs use only
`nexteval.trace/2` with `artifact_kind: "solver_trace"`.

ATIF files must be loaded through their own adapter. Do not merge an
Agent Trajectory into `events.jsonl`, and do not infer hidden reasoning from a
missing or redacted model response.
