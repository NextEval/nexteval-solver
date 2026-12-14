"""Kernel-side action and tool-parameter validation.

The kernel validates every action against the frozen legal-tool set and the
named tool's ``parameters_schema`` before any proposal tool runs. Schemas are
small hand-written JSON-Schema-shaped dicts; the checker below supports the
subset the core toolset needs (types, ranges, enums, required keys, unknown-
key rejection) without adding a dependency.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

from .policy import Action


@dataclass(frozen=True)
class ActionValidation:
    action: Action
    valid: bool
    error: str | None = None


def _coerce_scalar(value: Any, expected: str) -> tuple[Any, bool]:
    """Try to coerce ``value`` to the ``expected`` scalar type.

    Returns ``(coerced_value, True)`` on success and ``(value, False)`` when
    no lossless coercion exists. Only unambiguous conversions are performed:
    numeric strings for number/integer, integral floats for integer, and the
    literal strings true/false for boolean. Nothing is rounded or truncated.
    """

    if expected == "number":
        if isinstance(value, str):
            try:
                as_float = float(value.strip())
            except ValueError:
                return value, False
            # "nan"/"inf" parse as floats but are never legal parameter
            # values; leave them for the validator's finiteness rejection.
            if not math.isfinite(as_float):
                return value, False
            return as_float, True
        if isinstance(value, bool):
            return value, False
        if isinstance(value, int):
            return float(value), True
    elif expected == "integer":
        if isinstance(value, str):
            try:
                as_float = float(value.strip())
            except ValueError:
                return value, False
            if as_float.is_integer():
                return int(as_float), True
            return value, False
        if isinstance(value, float) and value.is_integer():
            return int(value), True
    elif expected == "boolean":
        if isinstance(value, str) and value.strip().lower() in ("true", "false"):
            return value.strip().lower() == "true", True
    return value, False


#: How many nested single-key wrappers to see through. Providers were
#: observed emitting {"direction": {"item": ["1", "0"]}} and, in a later run,
#: a second level of the same wrapper. The limit is small and explicit
#: because unwrapping is a guess about intent: past a couple of levels the
#: structure is more likely to mean something than to be packaging.
MAX_UNWRAP_DEPTH = 3


def _unwrap_singleton(value: Any, max_depth: int) -> tuple[Any, int]:
    """See through nested single-key wrappers to an array.

    Commits ONLY if an array is actually reached within ``max_depth``. A
    mapping that never bottoms out in a list, one with more than a single key,
    or one nested deeper than the limit is returned untouched so that strict
    validation rejects it. Arbitrary objects are never accepted as arrays --
    the repair is for unambiguous packaging, not for guessing.
    """

    current, depth = value, 0
    while isinstance(current, Mapping) and len(current) == 1 and depth < max_depth:
        (inner,) = current.values()
        depth += 1
        if isinstance(inner, (list, tuple)):
            return inner, depth
        current = inner
    return value, 0


def normalize_parameters(
    parameters: Mapping[str, Any], schema: Mapping[str, Any]
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Normalize provider-emitted parameters toward ``schema`` before strict
    validation, returning ``(normalized, coercion_notes)``.

    Providers routinely emit JSON with every scalar as a string (observed:
    ``{"h": "1.0", "index": "0"}``) or wrap arrays in a
    single-key object (observed: ``{"direction": {"item": ["1", "0"]}}``,
    and nested a further level in a later run).
    Rejecting those wholesale wastes the episode on schema ping-pong, so the
    gateway repairs the unambiguous cases and RECORDS each repair; strict
    validation still runs on the result. Anything ambiguous is left alone
    for the validator to reject.
    """

    if not isinstance(parameters, Mapping):
        return dict(), ()
    properties: Mapping[str, Any] = schema.get("properties", {})
    normalized: dict[str, Any] = {}
    notes: list[str] = []
    for name, value in parameters.items():
        spec = properties.get(name)
        expected = spec.get("type") if isinstance(spec, Mapping) else None
        if expected in ("number", "integer", "boolean"):
            coerced, changed = _coerce_scalar(value, expected)
            if changed:
                notes.append(f"{name}: {value!r} -> {expected}")
            normalized[name] = coerced
            continue
        if expected == "array":
            item_type = (spec.get("items") or {}).get("type")
            candidate, levels = _unwrap_singleton(value, MAX_UNWRAP_DEPTH)
            if levels:
                notes.append(
                    f"{name}: unwrapped {levels} single-key object level(s) "
                    "to array"
                )
            # Parse a JSON-encoded array string.
            if isinstance(candidate, str):
                import json

                try:
                    parsed = json.loads(candidate)
                except ValueError:
                    parsed = None
                if isinstance(parsed, list):
                    notes.append(f"{name}: parsed JSON string to array")
                    candidate = parsed
            if isinstance(candidate, (list, tuple)) and item_type:
                items = []
                for index, item in enumerate(candidate):
                    coerced, changed = _coerce_scalar(item, item_type)
                    if changed:
                        notes.append(f"{name}[{index}]: {item!r} -> {item_type}")
                    items.append(coerced)
                candidate = items
            normalized[name] = candidate
            continue
        normalized[name] = value
    return normalized, tuple(notes)


def _check_type(value: Any, expected: str) -> bool:
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "string":
        return isinstance(value, str)
    if expected == "array":
        return isinstance(value, (list, tuple))
    if expected == "object":
        return isinstance(value, Mapping)
    return True


#: JSON-Schema keywords this validator understands inside a conditional
#: branch. The catalog emits exactly these; anything else is reported as
#: unsupported rather than silently ignored, so a generator change can
#: never quietly disable a condition here.
_CONDITION_KEYWORDS = frozenset({"properties", "required", "not", "anyOf"})
_CONSEQUENCE_KEYWORDS = frozenset({"required", "not"})


def _condition_matches(
    condition: Mapping[str, Any], parameters: Mapping[str, Any]
) -> bool | str:
    """Whether ``parameters`` satisfies a compiled if/else branch."""

    unsupported = sorted(set(condition) - _CONDITION_KEYWORDS)
    if unsupported:
        return f"unsupported condition keyword(s): {', '.join(unsupported)}"
    if "anyOf" in condition:
        for alternative in condition["anyOf"]:
            result = _condition_matches(alternative, parameters)
            if isinstance(result, str):
                return result
            if result:
                return True
        return False
    if "not" in condition:
        result = _condition_matches(condition["not"], parameters)
        if isinstance(result, str):
            return result
        if result:
            return False
    for name in condition.get("required", ()):
        if name not in parameters:
            return False
    for name, expected in (condition.get("properties") or {}).items():
        if "const" in expected:
            if name not in parameters or parameters[name] != expected["const"]:
                return False
    return True


def _check_conditionals(
    parameters: Mapping[str, Any], schema: Mapping[str, Any]
) -> str | None:
    """Enforce the schema's own ``allOf`` if/then/else conditions.

    The provider-facing schema and this validator therefore apply the
    identical compiled rule — there is no second copy of the contract to
    fall out of step.
    """

    for rule in schema.get("allOf", ()):
        matched = _condition_matches(rule.get("if", {}), parameters)
        if isinstance(matched, str):
            return matched
        consequence = rule.get("then" if matched else "else")
        if not consequence:
            continue
        unsupported = sorted(set(consequence) - _CONSEQUENCE_KEYWORDS)
        if unsupported:
            return f"unsupported conditional keyword(s): {', '.join(unsupported)}"
        for name in consequence.get("required", ()):
            if name not in parameters:
                return (
                    f"missing required parameter: {name} "
                    f"(required by a conditional rule of this tool)"
                )
        forbidden = consequence.get("not", {}).get("required", ())
        for name in forbidden:
            if name in parameters:
                return (
                    f"parameter {name!r} must be omitted here: it applies only "
                    "under the other branch of this tool's conditional rule"
                )
    return None


def validate_parameters(parameters: Mapping[str, Any], schema: Mapping[str, Any]) -> str | None:
    """Return an error message, or None when the parameters satisfy the schema."""

    if not isinstance(parameters, Mapping):
        return "parameters must be a mapping"
    properties: Mapping[str, Any] = schema.get("properties", {})
    if not schema.get("additionalProperties", False):
        unknown = sorted(set(parameters) - set(properties))
        if unknown:
            return f"unknown parameter(s): {', '.join(unknown)}"
    for name in schema.get("required", ()):
        if name not in parameters:
            return f"missing required parameter: {name}"
    for name, value in parameters.items():
        spec = properties.get(name)
        if spec is None:
            continue
        expected = spec.get("type")
        if expected and not _check_type(value, expected):
            return f"parameter {name!r} must have type {expected}"
        if "enum" in spec and value not in spec["enum"]:
            return f"parameter {name!r} must be one of {spec['enum']}"
        if expected in {"number", "integer"}:
            # NaN compares False against every bound, so finiteness MUST be
            # checked before the range checks — never after.
            if not math.isfinite(value):
                return f"parameter {name!r} must be finite"
            if "minimum" in spec and value < spec["minimum"]:
                return f"parameter {name!r} must be >= {spec['minimum']}"
            if "maximum" in spec and value > spec["maximum"]:
                return f"parameter {name!r} must be <= {spec['maximum']}"
        if expected == "string" and "maxLength" in spec and len(value) > spec["maxLength"]:
            return f"parameter {name!r} must have at most {spec['maxLength']} characters"
        if expected == "array":
            items = spec.get("items", {})
            if "minItems" in spec and len(value) < spec["minItems"]:
                return f"parameter {name!r} must have at least {spec['minItems']} items"
            if "maxItems" in spec and len(value) > spec["maxItems"]:
                return f"parameter {name!r} must have at most {spec['maxItems']} items"
            item_type = items.get("type")
            if item_type:
                for index, item in enumerate(value):
                    if not _check_type(item, item_type):
                        return f"parameter {name!r}[{index}] must have type {item_type}"
                    if item_type in {"number", "integer"} and not math.isfinite(item):
                        return f"parameter {name!r}[{index}] must be finite"
    return _check_conditionals(parameters, schema)


def check_declared_arguments(
    arguments: Any, schema: Mapping[str, Any], *, coerce: bool
) -> tuple[dict[str, Any], tuple[str, ...], str | None]:
    """Coerce (when ``coerce``) and validate one call against its DECLARED schema.

    Returns ``(arguments, coercion_notes, error)``. With an error the call
    must not run and the raw arguments come back unchanged; otherwise the
    normalized arguments are the ones to use. The same repair-then-validate
    order the sampling and campaign tools use, so a control or read tool
    (``finalize``, ``get_state``, a history read) accepts no parameter it
    did not declare -- such as a gateway's ``raw_arguments`` wrapper around a
    cut-off call.
    """

    if not isinstance(arguments, Mapping):
        return {}, (), "arguments must be a JSON object"
    raw = dict(arguments)
    parameters, notes = normalize_parameters(raw, schema) if coerce else (raw, ())
    error = validate_parameters(parameters, schema)
    return (raw if error is not None else parameters), tuple(notes), error


def validate_action(
    action: Action,
    available_tools: tuple[str, ...],
    schemas: Mapping[str, Mapping[str, Any]] | None = None,
) -> ActionValidation:
    if action.tool not in available_tools:
        return ActionValidation(action, False, f"Unknown proposal tool: {action.tool}")
    if schemas is not None:
        schema = schemas.get(action.tool)
        if schema is not None:
            error = validate_parameters(action.parameters, schema)
            if error is not None:
                return ActionValidation(action, False, f"Invalid parameters for {action.tool}: {error}")
    return ActionValidation(action, True)
