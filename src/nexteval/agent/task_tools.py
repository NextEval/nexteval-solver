"""Task-agent tools: the frozen tool surface of one whole-episode agent.

Contract version :data:`TASK_CONTRACT_VERSION` (``nexteval.task-agent/2``).
One long-lived agent runner owns the episode; the trusted
``DFOTaskEnvironment`` owns the objective, the ledger, budgets, validation,
RNG, diagnostics, trace, and termination. The runner talks to it only
through these tools, dispatched by the environment's gateway.

Single source of truth: the read/memory tools are the *same manual objects*
as the session tools (imported, not copied), so their schemas, docs, and
budget classes cannot fork. The task agent adds:

- ``get_situation`` — the strategist's one-page picture (budget, progress,
  model credibility, curvature, scale per method family, campaign log,
  readiness of every action), ON DEMAND;
- ``get_state`` — the compact solver numbers (kept from contract 1);
- ``preview_model`` — a zero-cost fit and step preview: what a model class
  says right now, its trust-region step, its Newton point, and a predicted
  value at an optional query offset. A hypothesis, never a record;
- the **campaign tools** (``run_trust_region``, ``run_line_search``,
  ``run_poll_sweep``, ``run_coordinate_search``, ``newton_jump``,
  ``run_geometry_rebuild``): bounded kernel-owned method runs whose
  schemas come from the catalog's campaign manuals and are offered as
  provider-native tools (``campaign_tool_specs``);
- ``execute_action`` — one single-step sampling action from the proposal
  catalog, executed IMMEDIATELY inside the environment: validated against
  the generated schema, evaluated through the kernel transaction
  (budget-truncated), appended to the ledger, radius updated, and the real
  per-evaluation outcomes returned to the same ongoing conversation;
- ``finalize`` — the agent deliberately ends the episode; the result is
  the running minimum over the ledger, exactly as recorded.

There is deliberately NO record/log tool: everything above is appended
mechanically by the environment, and nothing the agent can call or skip
changes what gets recorded.

``docs/task-tools.md`` is generated from this module
(``python -m nexteval.agent.task_tools``) and drift-tested.
"""
from __future__ import annotations

import hashlib
from typing import Any

from .contracts import ModelToolCall, ToolSpec
from .session_tools import (
    MEMORY_DELETE,
    MEMORY_WRITE,
    NONFINITE_REMEASURE_RULE,
    READ_DIAGNOSTIC,
    READ_HISTORY,
    READ_MANUAL,
    READ_MEMORY,
    SEARCH_KNOWLEDGE,
    SessionToolManual,
    _obj,
    session_request_for,
)

TASK_CONTRACT_VERSION = "nexteval.task-agent/2"

#: Single source of the task instructions delivered in every task
#: description; versioned so configurations can never silently mix instruction
#: texts, and kept consistent with the runner prompts: objective
#: evaluations are the optimization budget (normally spend it), while
#: model/tool/byte/time ceilings are separate hard metered resources.
#: What the observations are is the user's ``objective_noise`` declaration,
#: stated by :func:`observation_statement` and appended per run.
TASK_INSTRUCTIONS_VERSION = "nexteval.task-instructions/1"
_TASK_INSTRUCTIONS_BASE = (
    "Minimize an unknown scalar objective of the stated dimension within "
    "the stated evaluation budget. You cannot call the objective yourself "
    "and will never see its name, formula, or optimum. "
    "The kernel runs the mechanics of optimization for you as bounded "
    "CAMPAIGNS (run_trust_region, run_line_search, run_poll_sweep, "
    "run_coordinate_search, newton_jump, run_geometry_rebuild): each spends "
    "up to the evaluations you allow, follows its method's own rules for "
    "every point, and reports every step. Your job is strategy: which "
    "campaign, how many evaluations, from which saved state, when to switch, "
    "and when the evidence licenses a hypothesis test such as newton_jump. "
    "Read get_situation before deciding; read preview_model, structure and "
    "the other diagnostics when a decision hinges on them; use "
    "execute_action for a single hand-chosen step only when a campaign cannot "
    "express it. Every result you receive is exactly what was recorded; the "
    "environment appends all records mechanically. Objective evaluations "
    "are the optimization budget you are judged on: normally use the whole "
    "budget, finalizing early only on a reached target or when no viable "
    "action remains. Model calls, tool calls, read-result bytes, and wall "
    "clock are separate hard metered ceilings — spend them economically."
)

#: Version of the observation statement every task agent receives.
OBSERVATION_STATEMENT_VERSION = "nexteval.objective-observations/1"


def observation_statement(objective_noise: str, evaluation_cache: bool) -> str:
    """What every agent is told about observations, from the run's settings.

    Generated once per run by the kernel from the user's ``objective_noise``
    declaration and the resolved evaluation cache, and delivered verbatim to
    every runtime (built-in, Claude, Codex). ``"unknown"`` claims neither
    determinism nor detected noise.
    """

    if objective_noise == "none":
        lead = (
            "OBSERVATIONS. The user has declared the objective deterministic: "
            "evaluating the same point again returns the same value."
        )
    elif objective_noise == "present":
        lead = (
            "OBSERVATIONS. The user has declared the observations noisy: "
            "evaluating the same point again can return a different value, so "
            "every value is one observation, not the exact objective. Do not "
            "take a small search scale, a stalled method or one low value as "
            "proof of convergence."
        )
    elif objective_noise == "unknown":
        lead = (
            "OBSERVATIONS. Whether the observed values contain noise has not "
            "been specified: do not assume that evaluating the same point again "
            "returns the same value, and do not assume that it does not."
        )
    else:
        raise ValueError(f"Unknown objective_noise {objective_noise!r}")
    if evaluation_cache:
        cache = (
            "Evaluation caching is on: proposing an already-evaluated point "
            "returns its stored value, spends no evaluation and adds no new "
            "information."
        )
    else:
        cache = (
            "Evaluation caching is off: proposing an already-evaluated point "
            "spends one evaluation and records a new observation."
        )
    return lead + " " + cache


#: The ANALYSIS paragraph: what run_analysis does, without a schedule. The
#: helpers sentence follows it when ``analysis_helpers`` is on (the default).
_ANALYSIS_NEUTRAL = (
    "ANALYSIS. run_analysis runs Python you write on a read-only copy of every evaluation "
    "(X, F, valid, x_best, ...; numpy, and scipy when installed). It costs no evaluations; only "
    "the points you put in `candidates` are evaluated, at most max_evaluations of them "
    "(max_evaluations 0 only prints)."
)
_ANALYSIS_NEUTRAL_HELPERS = (
    " Two helpers are predefined there: suggest(k) fits a quartic and a quadratic to all valid "
    "evaluations, prints how well each predicts held-out values, and returns up to k minimisers "
    "of the better one when it predicts them (an empty list otherwise); fit_poly(degree, "
    "nearest=None) returns one such fit (print it; fit.minimisers(k)). Any other analysis is "
    "yours to write."
)

#: The autopilot's policy, documented as one reference strategy. It must
#: describe ``AutopilotRunner.drive`` exactly (tests/test_toolset.py pins the
#: numbers).
AUTOPILOT_REFERENCE_INSTRUCTIONS = (
    "AUTOPILOT (reference strategy). The kernel's autopilot is a fixed policy over the tools "
    "above, with the same parameters you have; it completes the run when an agent session ends "
    "while budget remains without a finalize. Its policy: before every decision it reads "
    "get_situation; it runs run_trust_region with continuation 'auto' and max_evaluations 2n+1; "
    "after a campaign that stopped with resolution_floor, stalled or radius_floor, and after two "
    "campaigns in a row that spent nothing, it runs run_trust_region with continuation 'reset', "
    "radius_reference 'initial_radius' and radius_factor 1.0 instead; it finalizes after six "
    "campaigns in a row that spent nothing. It uses no other campaign, no execute_action and no "
    "run_analysis. The kernel defaults it relies on are the ones run_trust_region documents "
    "(initial radius 1.0, npt 2n+1, stall limit 2n+1)."
)


def task_instructions(objective_noise: str = "unknown", evaluation_cache: bool = False,
                      *, analysis_helpers: bool = True) -> str:
    """The effective task instructions for one run's observation settings:
    the task, the ANALYSIS paragraph, the autopilot's policy as a reference
    strategy, and the observation statement."""

    text = _TASK_INSTRUCTIONS_BASE
    text += "\n\n" + _ANALYSIS_NEUTRAL + (_ANALYSIS_NEUTRAL_HELPERS if analysis_helpers else "")
    text += "\n\n" + AUTOPILOT_REFERENCE_INSTRUCTIONS
    return text + "\n\n" + observation_statement(objective_noise, evaluation_cache)


def task_instructions_version(analysis_helpers: bool = True) -> str:
    """The version string of the instructions :func:`task_instructions` builds."""

    return TASK_INSTRUCTIONS_VERSION + ("+helpers" if analysis_helpers else "")


def observation_information(objective_noise: str, evaluation_cache: bool) -> dict[str, Any]:
    """The shared observation declaration: statement, settings and version.

    Built once per run by the kernel; task agents receive the settings in
    their task and the statement inside the instructions.
    """

    statement = observation_statement(objective_noise, evaluation_cache)
    return {
        "objective_noise": objective_noise,
        "evaluation_cache": bool(evaluation_cache),
        "statement": statement,
        "statement_version": OBSERVATION_STATEMENT_VERSION,
        "statement_sha256": hashlib.sha256(statement.encode("utf-8")).hexdigest(),
    }


#: The instructions under the default declaration (``objective_noise=
#: "unknown"``, automatic caching off). The text a run actually delivered is
#: in its task description and manifest, with its hash.
TASK_INSTRUCTIONS = task_instructions()

#: Budget classes of the task tools. The read/memory classes are inherited from
#: the session tools; ``objective-evaluations`` marks the one tool that
#: spends the scarce resource; ``episode-control`` tools spend nothing but
#: the model turn that carries them.
TASK_BUDGET_CLASSES = (
    "session-read",
    "session-memory",
    "objective-evaluations",
    "episode-control",
)

GET_SITUATION = SessionToolManual(
    tool_id="get_situation",
    category="observation-read",
    budget_class="session-read",
    summary=(
        "Read the strategist's one-page picture: budget, incumbent, progress "
        "rate and stall count, model credibility and recent realized ratios, "
        "curvature and quadratic-consistency evidence, the kernel radius and "
        "each method family's saved scale, the campaign log, and which "
        "campaigns and tools currently satisfy their preconditions (with "
        "reasons when they do not). It ranks nothing."
    ),
    input_schema=_obj({}),
    output=(
        "{budget, incumbent, progress, scale, model, campaigns, readiness}"
    ),
    failure_modes=("episode already terminated — charged",),
    example={},
)

PREVIEW_MODEL = SessionToolManual(
    tool_id="preview_model",
    category="observation-read",
    budget_class="session-read",
    summary=(
        "Zero-cost preview: fit the requested model class from the ledger "
        "(the kernel's own fit, at the current radius) and report its "
        "credibility, its trust-region step and predicted reduction, its "
        "Newton point when positive definite, and the predicted value at an "
        "optional query offset from the incumbent. Spends nothing and records "
        "nothing: a hypothesis, not a result."
    ),
    input_schema=_obj(
        {
            "model": {
                "type": "string",
                "enum": ["auto", "mfn_quadratic", "quadratic", "diagonal_quadratic", "linear"],
                "default": "auto",
                "description": (
                    "'mfn_quadratic' is the trust-region campaign's own model "
                    "(minimum-Frobenius-norm, carrying its saved curvature); "
                    "'auto' picks the richest usable class"
                ),
            },
            "radius_fraction": {
                "type": "number",
                "minimum": 0.05,
                "maximum": 1.0,
                "default": 1.0,
                "description": "trust-region step cap as a fraction of the current kernel radius",
            },
            "query_offset": {
                "type": "array",
                "items": {"type": "number"},
                "description": (
                    "optional displacement from the incumbent (problem dimension) "
                    "at which to report the model's predicted value"
                ),
            },
        }
    ),
    output=(
        "{model: {class, points_used, usable, determined, condition, ...}, "
        "trust_region_step: {point, step_norm, predicted_reduction}, newton: "
        "{point, predicted_value, distance_over_radius, positive_definite}, "
        "query: {offset, predicted_value}}"
    ),
    failure_modes=(
        "the class cannot be fitted yet (too few poised points) — reported, charged",
        "query_offset of the wrong length — charged",
    ),
    example={"model": "mfn_quadratic", "radius_fraction": 1.0},
)

GET_STATE = SessionToolManual(
    tool_id="get_state",
    category="observation-read",
    budget_class="session-read",
    summary=(
        "Read the compact solver state on demand: dimension, evaluations "
        "used/remaining, incumbent value and point, search scale, and the "
        "episode limits. Nothing is pushed to you automatically — call this "
        "when you want the current numbers."
    ),
    input_schema=_obj({}),
    output=(
        "{dimension, evaluations_used, evaluation_ceiling, "
        "remaining_objective_evaluations, f_best, x_best, search_scale, "
        "actions_executed, tool_calls_used, limits}"
    ),
    failure_modes=("episode already terminated — charged",),
    example={},
)

EXECUTE_ACTION = SessionToolManual(
    tool_id="execute_action",
    category="sampling-action",
    budget_class="objective-evaluations",
    summary=(
        "Execute ONE single-step sampling action from the proposal catalog NOW "
        "(model_step, geometry_repair, direction_step, poll_set, ...). Use it "
        "for a hand-chosen step a campaign cannot express. The environment "
        "validates the named tool and parameters against the generated "
        "catalog schema (see the task description's action_tools), evaluates "
        "the resulting point or batch through the trusted kernel — truncated "
        "to the remaining objective budget — appends the ledger records, "
        "updates the radius, and returns the real outcomes (eval_id, x, "
        "value, validity, cache_hit) plus the radius transition. An invalid "
        "action costs no evaluations, mutates nothing, and is returned as a "
        "structured error. " + NONFINITE_REMEASURE_RULE
    ),
    input_schema=_obj(
        {
            "tool": {"type": "string", "description": "proposal tool id from action_tools"},
            "parameters": {"type": "object", "description": "must satisfy that tool's schema"},
            "purpose": {
                "type": "string",
                "enum": ["exploit", "explore", "geometry", "measure"],
            },
            "rationale": {"type": "string", "description": "auditable memo, <=120 words"},
        },
        required=("tool",),
    ),
    output=(
        "{ok, evaluations: [{eval_id, x, value, valid, cache_hit}], "
        "improved, f_best, remaining_objective_evaluations, ratio, "
        "search_scale: {old, new, reason}, truncated_from}. A re-measured "
        "point appears twice in `evaluations`, in call order; the second "
        "record carries `nonfinite_retry: true` and `retry_of_eval_id`. `ratio` is the "
        "trust-region agreement: actual improvement divided by the model's "
        "predicted improvement (negative means the step made things worse "
        "than predicted; near 1 means the model is trustworthy at this "
        "scale). `search_scale` reports how the environment resized its "
        "step-length scale in response, with the reason."
    ),
    failure_modes=(
        "unknown tool or schema-invalid parameters — structured error "
        "carrying the tool's exact schema and a valid example; no "
        "evaluation spent, no state mutated",
        "tool precondition unmet (e.g. too few points to fit the requested "
        "model) — structured error with the tool's preconditions; nothing "
        "spent",
        "objective budget already exhausted — the episode terminates cleanly",
        "second sampling action in the same model turn — deferred with a "
        "structured notice, nothing spent: re-decide with the first "
        "action's result (reads are unrestricted)",
    ),
    example={
        "tool": "model_step",
        "parameters": {"model": "auto", "step": "trust_region", "radius_fraction": 1.0},
        "purpose": "exploit",
        "rationale": "geometry-adequate model and healthy trust region",
    },
)

FINALIZE = SessionToolManual(
    tool_id="finalize",
    category="episode-control",
    budget_class="episode-control",
    summary=(
        "End the task deliberately. The result is the running minimum "
        "over the evaluation ledger — nothing you state here changes what "
        "was recorded. A campaign's stop (resolution_floor, radius_floor, "
        "stalled, length_floor) ends that method at that scale, not the "
        "task: the budget stays available and you choose what runs next. "
        "Prefer to use the budget; finalize early when the evidence says "
        "further spending is not worth it, and say why. After a hard limit "
        "has already ended the task, finalize is accepted once more without "
        "changing the recorded stop reason."
    ),
    input_schema=_obj({"reason": {"type": "string"}}),
    output="terminates the episode with status 'agent finalized'; idempotent after a hard limit",
    failure_modes=(),
    example={"reason": "converged: last five evaluations changed f_best by <1e-9"},
)

#: The complete frozen tool surface of task-agent mode, in the order
#: presented to the model.
TASK_TOOLS: tuple[SessionToolManual, ...] = (
    GET_SITUATION,
    GET_STATE,
    READ_DIAGNOSTIC,
    READ_HISTORY,
    READ_MANUAL,
    SEARCH_KNOWLEDGE,
    READ_MEMORY,
    MEMORY_WRITE,
    MEMORY_DELETE,
    PREVIEW_MODEL,
    EXECUTE_ACTION,
    FINALIZE,
)

#: Tools the gateway handles itself rather than mapping to a session read.
#: Campaign tools are gateway tools too; their names come from the toolset
#: (``registry.campaign_names``) and are checked by the environment.
GATEWAY_TOOLS = ("get_situation", "get_state", "preview_model", "execute_action", "finalize")


def task_tool_specs() -> tuple[ToolSpec, ...]:
    return tuple(manual.tool_spec() for manual in TASK_TOOLS)


def _campaign_description(manual: Any) -> str:
    lines = [manual.summary.strip(), f"Evaluation cost: {manual.budget_cost}."]
    if manual.preconditions:
        lines.append("Preconditions: " + "; ".join(manual.preconditions))
    if manual.requires_observations:
        lines.append("Informed by: " + ", ".join(manual.requires_observations))
    lines.append(
        "Runs NOW inside the trusted kernel and returns every step (eval_id, value, "
        "improved, ratio, radius) plus f_best before/after, the stop reason and the "
        "family's saved continuation state. A campaign that cannot start returns a "
        "precondition error and spends nothing. One sampling action per model turn. "
        "Its stop reason ends this campaign only, never the task: at a floor "
        "(resolution_floor, radius_floor, length_floor) or a stall the budget stays "
        "available and you choose what runs next -- a campaign started while the "
        "kernel scale is at rhoend takes the initial radius as its scale reference "
        "unless you pass one."
    )
    return "\n".join(lines)


def campaign_tool_specs(registry: Any) -> tuple[ToolSpec, ...]:
    """One provider-native tool per kernel campaign the toolset offers.

    The input schema IS the campaign manual's generated schema plus the
    shared purpose/rationale wrapper fields; the environment strips the
    wrapper and validates the rest against that same schema.
    """

    manuals = registry.campaign_manuals()
    specs = []
    for tool_id, manual in manuals.items():
        schema = dict(manual.json_schema())
        properties = dict(schema.get("properties", {}))
        clash = set(properties) & set(_ACTION_WRAPPER_FIELDS)
        if clash:
            raise ValueError(
                f"campaign {tool_id!r} parameter(s) {sorted(clash)} collide with the "
                "action wrapper fields"
            )
        properties.update(_ACTION_WRAPPER_FIELDS)
        schema["properties"] = properties
        specs.append(
            ToolSpec(name=tool_id, description=_campaign_description(manual),
                     input_schema=schema)
        )
    return tuple(specs)


#: Prefix of the per-proposal native action tools ("per_tool" surface).
ACTION_TOOL_PREFIX = "act_"

#: Wrapper fields shared by every action tool; kept out of the proposal
#: parameter namespace by :func:`action_tool_specs`'s clash guard.
_ACTION_WRAPPER_FIELDS = {
    "purpose": {
        "type": "string",
        "enum": ["exploit", "explore", "geometry", "measure"],
        "description": "What this spend is for (recorded, audited).",
    },
    "rationale": {
        "type": "string",
        "description": "Auditable memo, <=120 words.",
    },
}


def action_tool_name(tool_id: str) -> str:
    return ACTION_TOOL_PREFIX + tool_id


def proposal_id_for(name: str, proposal_names: tuple[str, ...]) -> str | None:
    """The proposal tool id behind a native action-tool name, or None."""

    if not name.startswith(ACTION_TOOL_PREFIX):
        return None
    tool_id = name[len(ACTION_TOOL_PREFIX):]
    return tool_id if tool_id in proposal_names else None


def _action_description(manual: Any, summary: str, max_batch: int) -> str:
    """Compact decision-time description generated from the tool's manual.

    Everything a model needs BEFORE choosing: what it does, what it costs,
    what must hold first, which diagnostics inform it, and how it fails.
    The full manual remains one `read_manual` away.
    """

    lines = [summary.strip()]
    if manual is not None:
        cost = getattr(manual, "budget_cost", "")
        if cost:
            lines.append(f"Evaluation cost: {cost}")
        elif max_batch > 1:
            lines.append(f"Evaluation cost: up to {max_batch} evaluations.")
        preconditions = tuple(getattr(manual, "preconditions", ()) or ())
        if preconditions:
            lines.append("Preconditions: " + "; ".join(preconditions))
        reads = tuple(getattr(manual, "requires_observations", ()) or ())
        if reads:
            lines.append(
                "Informed by read_diagnostic: " + ", ".join(reads)
            )
        failure_modes = tuple(getattr(manual, "failure_modes", ()) or ())
        if failure_modes:
            lines.append("Failure modes: " + "; ".join(failure_modes))
    else:
        lines.append(f"Evaluation cost: up to {max_batch} evaluation(s).")
    lines.append(
        "Executes NOW through the trusted kernel; the returned evaluations, "
        "ratio, and search_scale transition are the recorded truth. An "
        "invalid call costs no evaluations. One sampling action per model "
        "turn: a second in the same reply is deferred unspent."
    )
    lines.append(NONFINITE_REMEASURE_RULE)
    return "\n".join(lines)


def action_tool_specs(registry: Any) -> tuple[ToolSpec, ...]:
    """One provider-native tool per proposal strategy (`per_tool` surface).

    The input schema IS the generated catalog schema for that proposal tool
    (single source: :meth:`ToolManual.json_schema` via the registry), plus
    the shared purpose/rationale wrapper fields. Schema-aware providers can
    therefore constrain argument types at generation time instead of
    discovering them through validation errors.
    """

    schemas = registry.parameter_schemas()
    manuals = registry.manuals()
    specs = []
    for tool_id in registry.proposal_names:
        schema = dict(schemas[tool_id])
        properties = dict(schema.get("properties", {}))
        clash = set(properties) & set(_ACTION_WRAPPER_FIELDS)
        if clash:
            raise ValueError(
                f"proposal tool {tool_id!r} parameter(s) {sorted(clash)} "
                "collide with the action wrapper fields"
            )
        properties.update(_ACTION_WRAPPER_FIELDS)
        schema["properties"] = properties
        manual = manuals.get(tool_id)
        summary = getattr(manual, "summary", "") or ""
        specs.append(
            ToolSpec(
                name=action_tool_name(tool_id),
                description=_action_description(
                    manual, summary, registry.max_batch(tool_id)
                ),
                input_schema=schema,
            )
        )
    return tuple(specs)


def task_read_request_for(call: ModelToolCall) -> dict[str, Any] | None:
    """The session-read request for a read/memory tool call, or ``None``
    for the gateway-handled tools. Unknown names flow through the
    structured error path."""

    if call.name in GATEWAY_TOOLS:
        return None
    return session_request_for(call)


def render_markdown(campaign_specs: tuple[ToolSpec, ...] = ()) -> str:
    """The committed task-tool manual. Regenerate with

        python -m nexteval.catalog.render_task_tools > docs/task-tools.md

    ``campaign_specs`` come from the caller (``campaign_tool_specs`` over the
    nexteval.toolset/1 registry) so this leaf-level module never imports the toolset.
    """

    import json

    lines = [
        f"# Task-agent tools ({TASK_CONTRACT_VERSION})",
        "",
        "Generated from `nexteval/agent/task_tools.py`. Do not edit by hand;",
        "`tests/test_task_tools.py` fails when this file drifts from the source.",
        "",
        "One long-lived agent runner owns the whole optimization episode and",
        "talks to the trusted environment exclusively through these tools.",
        "The read/memory tools are the same specification objects as the",
        "session tools; the task agent adds `get_situation`,",
        "`get_state`, `preview_model`, `execute_action`, `finalize`, and the",
        "kernel campaign tools listed at the end (generated from the nexteval.toolset/1",
        "catalog's campaign manuals). Campaign tools and `execute_action` are",
        "the only tools that spend objective evaluations; there is no",
        "record/log tool — the environment appends every ledger, action, and",
        "trace record mechanically. Per-proposal-tool parameter schemas are",
        "generated from the tool catalog and delivered in the task",
        "description's `action_tools` field, versioned by the catalog fingerprint.",
        "",
    ]
    for manual in TASK_TOOLS:
        lines += [
            f"## `{manual.tool_id}`",
            "",
            f"- category: {manual.category}",
            f"- budget class: `{manual.budget_class}`",
            f"- summary: {manual.summary}",
            f"- input schema: `{json.dumps(manual.input_schema, sort_keys=True)}`",
            f"- output: {manual.output}",
        ]
        if manual.failure_modes:
            lines.append("- failure modes:")
            lines += [f"  - {mode}" for mode in manual.failure_modes]
        lines += [
            f"- example: `{json.dumps(dict(manual.example), sort_keys=True)}`",
            "",
        ]
    lines += ["## Campaign tools (kernel methods, `nexteval.toolset/1`)", ""]
    for spec in campaign_specs:
        lines += [
            f"### `{spec.name}`",
            "",
            "- budget class: `objective-evaluations`",
            "- description: " + spec.description.replace("\n", " "),
            f"- input schema: `{json.dumps(dict(spec.input_schema), sort_keys=True)}`",
            "",
        ]
    return "\n".join(lines)


def main() -> int:
    """Static surface only; the committed document is produced by
    ``python -m nexteval.catalog.render_task_tools`` (campaign tools included)."""

    import sys

    sys.stdout.write(render_markdown())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
