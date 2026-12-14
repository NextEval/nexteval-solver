"""Tool specification types: one source, three consumers.

A tool is described exactly once, as a :class:`ToolManual`. From that single
value object the package derives

1. the JSON-Schema dict the kernel validator already consumes,
2. the bounded policy-facing manual text the prompt shows, and
3. the committed markdown catalog.

Nothing about a tool is written twice, so a validator and a prompt cannot drift
apart — the failure mode that makes hand-maintained agent tool descriptions
quietly wrong.
"""
from __future__ import annotations

import json

from dataclasses import dataclass, replace
from typing import Any, Mapping

CATEGORIES: tuple[str, ...] = (
    "observation",
    "local-model",
    "direct-search",
    "stochastic-zo-es",
    "experimental-design",
    "noisy-simulation",
    "gp-bo",
    "escape-hatch",
    "campaign",
    "hypothesis-test",
)

FREEDOM_KINDS: tuple[str, ...] = ("scalar", "choice", "vector", "count", "flag", "program")

_JSON_TYPES = {
    "number": "number",
    "integer": "integer",
    "boolean": "boolean",
    "choice": "string",
    "vector": "array",
    "text": "string",
}


@dataclass(frozen=True)
class ParamSpec:
    """One agent-controlled degree of freedom."""

    name: str
    kind: str  # number | integer | boolean | choice | vector
    description: str
    default: Any = None
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple[str, ...] | None = None
    min_items: int | None = None
    max_items: int | None = None
    required: bool = False
    freedom: str = "scalar"
    max_length: int | None = None

    def __post_init__(self) -> None:
        if self.kind not in _JSON_TYPES:
            raise ValueError(f"Unknown parameter kind: {self.kind!r}")
        if self.freedom not in FREEDOM_KINDS:
            raise ValueError(f"Unknown freedom kind: {self.freedom!r}")
        if self.kind == "choice" and not self.choices:
            raise ValueError(f"Parameter {self.name!r} of kind 'choice' needs choices")
        if (self.kind == "text") != (self.max_length is not None):
            raise ValueError(f"Parameter {self.name!r}: max_length is required for, and only for, kind 'text'")

    def json_schema_property(self) -> dict[str, Any]:
        schema: dict[str, Any] = {
            "type": _JSON_TYPES[self.kind],
            "description": self.description,
        }
        if self.kind == "vector":
            schema["items"] = {"type": "number"}
            if self.min_items is not None:
                schema["minItems"] = self.min_items
            if self.max_items is not None:
                schema["maxItems"] = self.max_items
        if self.choices is not None:
            schema["enum"] = list(self.choices)
        if self.minimum is not None:
            schema["minimum"] = self.minimum
        if self.maximum is not None:
            schema["maximum"] = self.maximum
        if self.max_length is not None:
            schema["maxLength"] = self.max_length
        return schema

    def render(self) -> str:
        bits: list[str] = [f"`{self.name}`", f"({self.kind}"]
        if self.choices:
            bits.append(f", one of {'|'.join(self.choices)}")
        if self.minimum is not None or self.maximum is not None:
            low = "-inf" if self.minimum is None else f"{self.minimum:g}"
            high = "inf" if self.maximum is None else f"{self.maximum:g}"
            bits.append(f", in [{low}, {high}]")
        if self.kind == "vector":
            bits.append(f", length {self.min_items or 1}-{self.max_items or 'n'}")
        if self.max_length is not None:
            bits.append(f", at most {self.max_length} characters")
        bits.append(")")
        head = "".join(bits)
        tail = "required" if self.required else f"default {self.default!r}"
        return f"{head} — {self.description} [{tail}]"

    def to_dict(self) -> dict[str, Any]:
        record = {
            "name": self.name,
            "kind": self.kind,
            "description": self.description,
            "default": self.default,
            "minimum": self.minimum,
            "maximum": self.maximum,
            "choices": list(self.choices) if self.choices else None,
            "min_items": self.min_items,
            "max_items": self.max_items,
            "required": self.required,
            "freedom": self.freedom,
        }
        if self.max_length is not None:
            record["max_length"] = self.max_length
        return record


@dataclass(frozen=True)
class ConditionalRequirement:
    """``dependent`` is required exactly when ``parameter`` resolves to
    ``when_value``, and forbidden otherwise.

    Declared once on the :class:`ToolManual` and compiled into the emitted
    JSON Schema, so the provider-facing schema and the internal shape
    validator read the SAME condition and cannot drift. "Resolves to"
    accounts for the parameter's default: an omitted discriminator counts
    as its default value.

    This states SHAPE legality only — which arguments may accompany which
    — never whether the named source is available at run time. That
    remains a state-dependent precondition, checked by the tool.
    """

    parameter: str
    when_value: Any
    dependent: str

    def describe(self) -> str:
        return (
            f"`{self.dependent}` is required when `{self.parameter}` is "
            f"'{self.when_value}', and must be omitted otherwise"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "parameter": self.parameter,
            "when_value": self.when_value,
            "dependent": self.dependent,
        }


@dataclass(frozen=True)
class Regime:
    dimensions: str
    noise: str
    budget: str

    def render(self) -> str:
        return f"dimensions: {self.dimensions}; noise: {self.noise}; budget: {self.budget}"

    def to_dict(self) -> dict[str, str]:
        return {
            "dimensions": self.dimensions,
            "noise": self.noise,
            "budget": self.budget,
        }


@dataclass(frozen=True)
class Example:
    parameters: Mapping[str, Any]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {"parameters": dict(self.parameters), "reason": self.reason}


@dataclass(frozen=True)
class ToolManual:
    """The complete specification of one proposal tool."""

    tool_id: str
    category: str
    summary: str
    provenance: tuple[str, ...]
    equations: tuple[str, ...]
    use_cases: tuple[str, ...]
    regime: Regime
    preconditions: tuple[str, ...]
    requires_observations: tuple[str, ...]
    parameters: tuple[ParamSpec, ...]
    degrees_of_freedom: str
    output_kind: str  # point | batch
    budget_cost: str
    determinism: str
    rng_scope: str
    validation: tuple[str, ...]
    safeguards: tuple[str, ...]
    success_signal: str
    failure_modes: tuple[str, ...]
    fallback: str
    interactions: str
    good_examples: tuple[Example, ...] = ()
    bad_examples: tuple[Example, ...] = ()
    max_batch: int = 1
    #: Declarative shape conditions (see :class:`ConditionalRequirement`).
    conditional_requirements: tuple[ConditionalRequirement, ...] = ()

    def __post_init__(self) -> None:
        if self.category not in CATEGORIES:
            raise ValueError(f"Unknown category: {self.category!r}")
        if self.output_kind not in ("point", "batch", "campaign"):
            raise ValueError(f"Unknown output kind: {self.output_kind!r}")
        if self.output_kind in ("point", "campaign") and self.max_batch != 1:
            raise ValueError("A 'point' or 'campaign' tool must have max_batch == 1")
        if not 1 <= self.max_batch <= 3:
            raise ValueError("max_batch must be between 1 and 3")
        names = [spec.name for spec in self.parameters]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate parameter names in {self.tool_id}")
        by_name = {spec.name: spec for spec in self.parameters}
        for rule in self.conditional_requirements:
            # A rule that names something the tool does not have would
            # silently never fire; that is a specification bug, not a
            # tolerable no-op.
            for field_name in (rule.parameter, rule.dependent):
                if field_name not in by_name:
                    raise ValueError(
                        f"{self.tool_id} conditional requirement names unknown "
                        f"parameter {field_name!r}"
                    )
            discriminator = by_name[rule.parameter]
            if discriminator.choices and rule.when_value not in discriminator.choices:
                raise ValueError(
                    f"{self.tool_id} conditional requirement value "
                    f"{rule.when_value!r} is not a choice of {rule.parameter!r}"
                )
            if by_name[rule.dependent].required:
                raise ValueError(
                    f"{self.tool_id} cannot make unconditionally-required "
                    f"parameter {rule.dependent!r} conditional"
                )

    def replace_conditional_requirements(
        self, rules: tuple[ConditionalRequirement, ...]
    ) -> "ToolManual":
        """A copy carrying different conditions — used by tests and by
        callers composing catalogs; validation runs again in __post_init__."""

        return replace(self, conditional_requirements=tuple(rules))

    # -- derivation 1: the kernel validator schema -------------------------
    def json_schema(self) -> dict[str, Any]:
        schema: dict[str, Any] = {
            "type": "object",
            "properties": {
                spec.name: spec.json_schema_property() for spec in self.parameters
            },
            "required": [spec.name for spec in self.parameters if spec.required],
            "additionalProperties": False,
        }
        conditions = [self._compile_condition(rule) for rule in self.conditional_requirements]
        if conditions:
            schema["allOf"] = conditions
        return schema

    def _compile_condition(self, rule: ConditionalRequirement) -> dict[str, Any]:
        """One ConditionalRequirement as standard JSON Schema if/then/else.

        The ``if`` matches when the discriminator RESOLVES to the trigger
        value, which includes the omitted case whenever the trigger is
        also the parameter's default.
        """

        explicit = {
            "properties": {rule.parameter: {"const": rule.when_value}},
            "required": [rule.parameter],
        }
        if self.parameter(rule.parameter).default == rule.when_value:
            condition: dict[str, Any] = {
                "anyOf": [explicit, {"not": {"required": [rule.parameter]}}]
            }
        else:
            condition = explicit
        return {
            "if": condition,
            "then": {"required": [rule.dependent]},
            "else": {"not": {"required": [rule.dependent]}},
        }

    def parameter(self, name: str) -> ParamSpec:
        for spec in self.parameters:
            if spec.name == name:
                return spec
        raise KeyError(f"{self.tool_id} has no parameter {name!r}")

    def defaults(self) -> dict[str, Any]:
        return {
            spec.name: spec.default
            for spec in self.parameters
            if spec.default is not None
        }

    # -- derivation 2: the policy-facing manual ----------------------------
    #: The card style: the JSON example, the conditional rule, the
    #: preconditions in brief, and the full-card sections.
    CARD_STYLES = ("enhanced",)
    DEFAULT_CARD_STYLE = "enhanced"

    def render(self, detail: str = "brief", style: str | None = None) -> str:
        style = style or self.DEFAULT_CARD_STYLE
        if style not in self.CARD_STYLES:
            raise ValueError(
                f"Unknown card style {style!r}; known: {self.CARD_STYLES}")
        lines = [f"### `{self.tool_id}` ({self.category})", self.summary]
        if self.output_kind == "campaign":
            lines.append("- output: campaign (a bounded sequence of kernel-chosen "
                         "evaluations, reported step by step)")
        else:
            lines.append(
                f"- output: {self.output_kind}"
                + (f", up to {self.max_batch} ordered points" if self.max_batch > 1 else "")
            )
        lines.append(f"- evaluation cost: {self.budget_cost}")
        if self.output_kind != "campaign":
            lines.append("- non-finite values: a point whose first value is non-finite (or an "
                         "objective error) can be measured once more, at one more evaluation, "
                         "before the action is settled")
        if self.parameters:
            lines.append("- parameters:")
            lines.extend(f"  - {spec.render()}" for spec in self.parameters)
        else:
            lines.append("- parameters: none")
        # JSON, in both detail levels. These are the only concrete examples the
        # agent gets, and they were rendered as a PYTHON dict repr -- single
        # quotes, `True`, no distinction between 1 and "1" -- to a model whose
        # job is to emit JSON. Models then send numeric arguments
        # as quoted numerics, and this is the one place the card could have
        # shown otherwise.
        if self.good_examples and self.output_kind == "campaign":
            # Campaign tools are called natively: the parameters ARE the call.
            lines.append(f"- example `{self.tool_id}` call (exact JSON):")
            lines.append("  " + json.dumps(dict(self.good_examples[0].parameters)))
        elif self.good_examples:
            # The COMPLETE execute_action payload, not the bare parameters.
            # The wrapper is part of the protocol, and a card that shows only
            # the inner object invites a call that omits it. Deliberately
            # generic: no problem name, no objective value, no coordinate.
            lines.append("- example `execute_action` call (exact JSON):")
            lines.append("  " + json.dumps(self.example_action()))
        for rule in self.conditional_requirements:
            # The rule's own words, so a future rule shape stays correct here.
            lines.append(f"- conditional rule: {rule.describe()}")
        if self.preconditions:
            # In brief too: a precondition failure is a real rejection, and
            # the agent was reading the BRIEF card when it hit one.
            lines.append("- preconditions: " + "; ".join(self.preconditions))
        if detail == "brief":
            lines.append(f"- use when: {self.use_cases[0] if self.use_cases else 'n/a'}")
            lines.append("- ask for `detail: \"full\"` for result fields, "
                         "rejection categories and recovery guidance")
            return "\n".join(lines)

        lines.append(f"- controls: {self.degrees_of_freedom}")
        lines.append(f"- regime: {self.regime.render()}")
        if self.requires_observations:
            lines.append(
                "- read first: " + ", ".join(f"`{n}`" for n in self.requires_observations)
            )
        lines.append("- use when:")
        lines.extend(f"  - {case}" for case in self.use_cases)
        lines.append(f"- success signal: {self.success_signal}")
        if self.failure_modes:
            lines.append("- failure modes:")
            lines.extend(f"  - {mode}" for mode in self.failure_modes)
        if self.safeguards:
            # What the kernel does on its own (non-finite values, noise,
            # extreme values): an agent that cannot read it mistakes a
            # deliberate behaviour for a failure.
            lines.append("- safeguards (kernel-enforced):")
            lines.extend(f"  - {safeguard}" for safeguard in self.safeguards)
        lines.append(f"- on failure: {self.fallback}")
        lines.append(f"- interacts with: {self.interactions}")
        lines.append(f"- determinism: {self.determinism}")
        for example in self.good_examples:
            rendered = json.dumps(dict(example.parameters))
            lines.append(f"- good: `{rendered}` — {example.reason}")
        for example in self.bad_examples:
            rendered = json.dumps(dict(example.parameters))
            lines.append(f"- avoid: `{rendered}` — {example.reason}")

        # What comes back, and what to do when nothing does. Requested, never
        # injected: this is the half of the card that is long, and paying for
        # it on every turn is what the read budget exists to prevent.
        lines.append("- result fields: " + ", ".join(self.result_fields()))
        lines.append(
            "- if a call is refused, the reply carries `rejection_category`: "
            "`schema` (arguments did not match this card), `precondition` "
            "(the tool cannot run in this state — see preconditions above), "
            "`unknown_tool` (wrong name for this surface), `budget` (a "
            "ceiling was reached) or `execution` (the tool ran and failed). "
            "Only `schema` is fixed by editing arguments."
        )
        lines.append(
            "- argument types are enforced exactly: send JSON numbers and "
            "arrays, never strings. A quoted number or a single-key-wrapped "
            "array may be repaired for you; the reply lists every repair "
            "under `coercions_applied` and each one still counts as a "
            "contract violation."
        )
        lines.append(f"- recovery: {self.fallback}")
        return "\n".join(lines)

    #: Catalog category -> the action protocol's `purpose` enum. These are two
    #: different vocabularies and they were being conflated: the rendered
    #: example carried purpose="direct-search", which the protocol enum
    #: (exploit|explore|geometry|measure) rejects. A card that advertises a
    #: refused call is worse than one that shows no example at all.
    PURPOSE_BY_CATEGORY = {
        "direct-search": "explore",
        "local-model": "exploit",
        "experimental-design": "geometry",
        "stochastic-zo-es": "explore",
        "escape-hatch": "explore",
        "campaign": "exploit",
    }
    DEFAULT_PURPOSE = "explore"

    def example_action(self) -> dict[str, Any]:
        """A complete, protocol-valid `execute_action` payload.

        Generic by construction: the parameters come from the manual's own
        good example, and nothing here carries a coordinate, an objective
        value or a problem name.
        """

        return {
            "tool": self.tool_id,
            "parameters": (dict(self.good_examples[0].parameters)
                           if self.good_examples else {}),
            "purpose": self.PURPOSE_BY_CATEGORY.get(self.category,
                                                    self.DEFAULT_PURPOSE),
            "rationale": "one short sentence saying why this move now",
        }

    def result_fields(self) -> tuple[str, ...]:
        """What a successful call reports back.

        Derived from the output kind rather than restated per tool, so it
        cannot drift from what the kernel actually returns.
        """

        common = ("eval_id", "value", "source_tool")
        if self.output_kind == "campaign":
            return ("campaign_id", "evaluations", "f_best_before", "f_best_after",
                    "steps", "stop_reason", "continuation")
        if self.output_kind == "point":
            return common + ("realized_step", "radius_before", "radius_after")
        return common

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_id": self.tool_id,
            "category": self.category,
            "summary": self.summary,
            "provenance": list(self.provenance),
            "equations": list(self.equations),
            "use_cases": list(self.use_cases),
            "regime": self.regime.to_dict(),
            "preconditions": list(self.preconditions),
            "requires_observations": list(self.requires_observations),
            "parameters": [spec.to_dict() for spec in self.parameters],
            "degrees_of_freedom": self.degrees_of_freedom,
            "output_kind": self.output_kind,
            "max_batch": self.max_batch,
            "budget_cost": self.budget_cost,
            "determinism": self.determinism,
            "rng_scope": self.rng_scope,
            "validation": list(self.validation),
            "safeguards": list(self.safeguards),
            "success_signal": self.success_signal,
            "failure_modes": list(self.failure_modes),
            "fallback": self.fallback,
            "interactions": self.interactions,
            "good_examples": [example.to_dict() for example in self.good_examples],
            "bad_examples": [example.to_dict() for example in self.bad_examples],
        }


def resolve_parameters_from_manual(
    manual: "ToolManual", parameters: Mapping[str, Any]
) -> dict[str, Any]:
    """Documented defaults applied and numerics clipped into documented bounds.

    This is *the* resolution rule for a catalog-backed tool. The kernel calls
    it directly on the manual it holds, so the parameters it uses to score a
    step (the model class, the sample width, the ridge) can never be
    misreported by the tool object — the tool has no say in what the kernel
    believes it was asked to do. Tools use the same function for their own
    behavior, so there is exactly one implementation to drift.
    """

    resolved: dict[str, Any] = {}
    for spec in manual.parameters:
        if spec.name in parameters:
            value = parameters[spec.name]
        elif spec.default is not None:
            value = spec.default
        else:
            continue
        if spec.kind in ("number", "integer") and isinstance(value, (int, float)):
            if spec.minimum is not None:
                value = max(value, spec.minimum)
            if spec.maximum is not None:
                value = min(value, spec.maximum)
            if spec.kind == "integer":
                value = int(value)
            else:
                value = float(value)
        resolved[spec.name] = value
    return resolved


@dataclass(frozen=True)
class ObservationManual:
    """Specification of one read-only observation tool."""

    tool_id: str
    summary: str
    provenance: tuple[str, ...]
    fields: Mapping[str, str]
    eager: bool
    cost: str = "no objective evaluations; recomputed at most once per decision"
    caveats: tuple[str, ...] = ()
    category: str = "observation"

    def render(self, detail: str = "brief") -> str:
        lines = [f"### `{self.tool_id}` (observation)", self.summary]
        if detail != "brief":
            lines.append("- fields:")
            lines.extend(f"  - `{name}`: {text}" for name, text in self.fields.items())
            if self.caveats:
                lines.append("- caveats:")
                lines.extend(f"  - {text}" for text in self.caveats)
        lines.append(f"- cost: {self.cost}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_id": self.tool_id,
            "category": self.category,
            "summary": self.summary,
            "provenance": list(self.provenance),
            "fields": dict(self.fields),
            "eager": self.eager,
            "cost": self.cost,
            "caveats": list(self.caveats),
        }
