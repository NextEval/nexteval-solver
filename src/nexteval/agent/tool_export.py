"""Portable presentation of catalog schemas; never the gateway validator.

Claude Code drops object-root conditional schemas. Codex may strip numerical
bounds. Preserve those constraints in text without relaxing kernel validation.
The traversal is schema-aware: it descends only through JSON Schema keyword
positions, so a property that happens to be named ``default`` or ``minimum``
is a parameter, not metadata, and is left exactly as declared.
"""
from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Iterable, Mapping
from typing import Any

from .contracts import ToolSpec

PORTABLE_TOOLS_VERSION = "nexteval.portable-tools/1"
_METADATA = ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum",
             "multipleOf", "default")
#: Keyword positions whose value maps names to subschemas.
_SCHEMA_MAPS = ("properties", "patternProperties", "dependentSchemas", "$defs", "definitions")
#: Keyword positions whose value is a list of subschemas.
_SCHEMA_LISTS = ("allOf", "anyOf", "oneOf", "prefixItems")
#: Keyword positions whose value is one subschema (``items`` may also be the
#: older tuple form, a list of subschemas).
_SCHEMA_SINGLE = ("items", "additionalItems", "additionalProperties", "contains", "not",
                  "if", "then", "else", "propertyNames", "unevaluatedItems",
                  "unevaluatedProperties")
_ROOT_UNSUPPORTED = ("anyOf", "oneOf", "$ref", "if", "then", "else")


def _annotate_schema(node: Any) -> None:
    """Describe gateway-enforced metadata on every subschema, in place.

    Only schema nodes are inspected. The value of ``default`` (which may be
    an object), ``enum``/``const``/``examples`` members and the names inside
    a ``properties`` map are data, never schema, and are never touched.
    """
    if not isinstance(node, dict):
        return  # boolean schemas and non-schema values
    facts = {key: node[key] for key in _METADATA if key in node}
    if facts:
        suffix = "Gateway-validated parameter metadata: " + json.dumps(
            facts, sort_keys=True, allow_nan=False) + "."
        description = node.get("description", "")
        if not isinstance(description, str):
            description = ""
        if suffix not in description:
            node["description"] = (description + " " + suffix).strip()
    for key in _SCHEMA_MAPS:
        value = node.get(key)
        if isinstance(value, dict):
            for child in value.values():
                _annotate_schema(child)
    for key in _SCHEMA_LISTS:
        value = node.get(key)
        if isinstance(value, list):
            for child in value:
                _annotate_schema(child)
    for key in _SCHEMA_SINGLE:
        value = node.get(key)
        if isinstance(value, list):
            for child in value:
                _annotate_schema(child)
        else:
            _annotate_schema(value)


def _portable(tool: Mapping[str, Any]) -> ToolSpec:
    item = copy.deepcopy(dict(tool))
    schema = item["input_schema"]
    if not isinstance(schema, dict) or schema.get("type") != "object":
        raise ValueError("Portable tools require an object-root schema")
    if any(key in schema for key in _ROOT_UNSUPPORTED):
        raise ValueError(f"Unreviewed root schema construct in {item['name']!r}")

    _annotate_schema(schema)
    conditions = schema.pop("allOf", None)
    if conditions:
        item["description"] += (
            "\nAdditional input constraints enforced by the gateway (JSON Schema allOf): "
            + json.dumps(conditions, sort_keys=True, separators=(",", ":"), allow_nan=False)
        )
    return ToolSpec(name=item["name"], description=item["description"], input_schema=schema)


def portable_tool_specs(tools: Iterable[ToolSpec | Mapping[str, Any]]) -> tuple[ToolSpec, ...]:
    """Return detached, idempotent MCP/provider-compatible tool descriptions.

    Names, parameters, types and enums are unchanged. Unsupported root
    constructs fail explicitly instead of silently dropping a tool. The
    original catalog remains authoritative for dispatch and validation.
    """
    specs = tuple(_portable(t.to_dict() if isinstance(t, ToolSpec) else t) for t in tools)
    names = [t.name for t in specs]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate tool names")
    return specs


def tool_schema_fingerprint(tools: Iterable[Mapping[str, Any]]) -> str:
    """SHA-256 of the portable tool list, as ``task["tool_schema_sha256"]``.

    Pass ``task["tools"]`` (or ``[spec.to_dict() for spec in
    portable_tool_specs(...)]``) to reproduce or verify the value a task
    carries. The digest covers names, descriptions and input schemas of the
    presentation actually sent to a harness, not the canonical validator
    schemas.
    """
    payload = json.dumps(list(tools), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


#: Name prefix Claude Code gives the tools of the ``nexteval`` MCP server.
CLAUDE_MCP_PREFIX = "mcp__nexteval__"

#: Tool-list projections a runtime is handed or sends, and how each maps back
#: to the portable ``{name, description, input_schema}`` presentation.
TOOL_PROJECTIONS = ("portable", "anthropic-messages", "openai-functions", "claude-mcp",
                    "codex-dynamic-tools")


def canonical_from_projection(
    projection: str, tools: Iterable[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Map a runtime's tool list back to portable ``{name, description, input_schema}``.

    Used to prove semantic parity: a projection is faithful when its canonical
    form hashes to the task's ``tool_schema_sha256``. Unknown projections are
    refused rather than guessed.
    """

    canonical: list[dict[str, Any]] = []
    for tool in tools:
        tool = dict(tool)
        if projection in ("portable", "anthropic-messages"):
            name, description, schema = tool.get("name"), tool.get("description"), tool.get(
                "input_schema")
        elif projection == "openai-functions":
            function = dict(tool.get("function") or {})
            name, description, schema = (function.get("name"), function.get("description"),
                                         function.get("parameters"))
        elif projection == "claude-mcp":
            name = str(tool.get("name", ""))
            name = name[len(CLAUDE_MCP_PREFIX):] if name.startswith(CLAUDE_MCP_PREFIX) else name
            description, schema = tool.get("description"), tool.get("input_schema")
        elif projection == "codex-dynamic-tools":
            name, description, schema = (tool.get("name"), tool.get("description"),
                                         tool.get("inputSchema"))
        else:
            raise ValueError(f"Unknown tool projection {projection!r}; known: {TOOL_PROJECTIONS}")
        canonical.append({"name": name, "description": description,
                          "input_schema": dict(schema or {})})
    return canonical


def tool_projection_receipt(projection: str, tools: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Stable content receipt of the exact tool list a runtime is handed or sends.

    ``sha256`` covers the projection as given; ``canonical_sha256`` covers its
    portable form and equals the task's ``tool_schema_sha256`` when the
    projection preserved every name, description and schema. Hashes and a
    count only -- the full lists stay in the task and are reproducible.
    """

    tools = [dict(tool) for tool in tools]
    return {
        "projection": projection,
        "count": len(tools),
        "sha256": tool_schema_fingerprint(tools),
        "canonical_sha256": tool_schema_fingerprint(canonical_from_projection(projection, tools)),
    }


def check_tool_registration(
    expected: Iterable[str],
    registered: Iterable[str],
    *,
    runtime: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare a runtime's actual initialization receipt, not an allowlist.

    This proves registration only, not upstream transmission. Runners must
    not substitute their requested tool list for a missing runtime receipt.
    The check is an exact set comparison in both directions: a missing tool
    and an unexpected extra tool are both errors. ``runtime`` names the
    versions that produced the receipt (for example the SDK and CLI
    versions); they are echoed in the mismatch diagnostic and the receipt.
    """
    wanted, actual = set(expected), set(registered)
    missing, unexpected = sorted(wanted - actual), sorted(actual - wanted)
    versions = {str(key): value for key, value in (runtime or {}).items()}
    if missing or unexpected:
        context = ", ".join(f"{key}={value}" for key, value in sorted(versions.items()))
        raise ValueError(
            "Tool registration mismatch" + (f" ({context})" if context else "")
            + f": missing={missing}, unexpected={unexpected}"
        )
    return {"stage": "registered", "expected": sorted(wanted), "actual": sorted(actual),
            "matched": True, "upstream_transmission": "not_observed", "runtime": versions}
