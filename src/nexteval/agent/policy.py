"""The action contract: one decision a gateway call carries to the kernel."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


@dataclass(frozen=True)
class Action:
    """One decision: a tool, its parameters, and why.

    ``batch_size`` is an optional alias for the tool's own ``count`` parameter.
    The count is the authoritative, schema-validated place a batch size lives;
    the kernel folds this alias into it and rejects the action if both are given
    and disagree, so the two can never drift apart.
    """

    tool: str
    parameters: Mapping[str, Any] = field(default_factory=dict)
    rationale: str = ""
    batch_size: int | None = None
    purpose: str = ""

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "Action":
        if not isinstance(value, Mapping):
            raise ValueError("Action must be a mapping")
        tool = value.get("tool")
        if not isinstance(tool, str) or not tool:
            raise ValueError("Action requires a non-empty string field 'tool'")
        parameters = value.get("parameters", {})
        if parameters is None:
            parameters = {}
        if not isinstance(parameters, Mapping):
            raise ValueError("Action 'parameters' must be a mapping")
        rationale = value.get("rationale", "")
        purpose = value.get("purpose", "")
        batch_size = value.get("batch_size")
        if batch_size is not None:
            if isinstance(batch_size, bool) or not isinstance(batch_size, int):
                raise ValueError("Action 'batch_size' must be an integer")
        return cls(
            tool=tool,
            parameters=dict(parameters),
            rationale=str(rationale),
            batch_size=batch_size,
            purpose=str(purpose),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool": self.tool,
            "parameters": dict(self.parameters),
            "rationale": self.rationale,
            "batch_size": self.batch_size,
            "purpose": self.purpose,
        }


