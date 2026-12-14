"""Typed trace configuration with presets.

The mandatory in-memory evaluation ledger (``OptimizationHistory``) and the
budget ledger are never configurable: correctness and budget accounting do
not depend on anything here. This module only controls the OPTIONAL
persistent filesystem trace.

Presets (strings accepted wherever a TraceConfig is):

- ``off``        — no filesystem writes at all (the public default);
- ``summary``    — run directory with manifest.json + summary.json only;
- ``trajectory`` — + events.jsonl with evaluation/cache_hit/decision/
                   transition/model_call events;
- ``debug``      — + separate ``tool_read`` / session events correlated by
                   (run_id, decision_id, session_turn_id, read_id).

``model_call`` events never contain prompt/response/reasoning text — only
usage, latency, and redacted provider metadata; reasoning is recorded only
when a provider actually returns it, and only by harness-side recorders,
never promised here. Resolution (see :meth:`SolverOptions.resolved_trace`):
explicit ``trace``, else ``off``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .sanitize import PROMPT_MODES

PRESETS = ("off", "summary", "trajectory", "debug", "develop")

#: Event type -> config gate. Anything unlisted follows "decisions" (safe
#: default for future kernel events at trajectory level and above).
_EVENT_GATES = {
    "evaluation": "evaluations",
    "cache_hit": "evaluations",
    "decision": "decisions",
    "transition": "decisions",
    "model_call": "model_calls",
    "tool_read": "tool_reads",
    "session_turn": "tool_reads",
    "tool_call": "tool_reads",
}


@dataclass(frozen=True)
class TraceConfig:
    persist: bool = False
    evaluations: bool = False
    decisions: bool = False
    model_calls: bool = False
    tool_reads: bool = False
    #: Prompt/response capture: "off" (default everywhere), "fingerprint" (a
    #: digest, no content) or "body" (sanitized text). Bodies are never
    #: reached by a preset -- "develop" gives fingerprints, and recording what
    #: the model was actually sent has to be asked for explicitly.
    prompts: str = "off"
    #: Caller-supplied strings that must never appear in a captured body. The
    #: solver never learns the objective's identity, so only the evaluator can
    #: name it; a match redacts the whole record.
    prompt_deny_tokens: tuple[str, ...] = ()
    preset: str = "off"  # provenance for replay metadata; "custom" if built directly

    def __post_init__(self) -> None:
        if self.prompts not in PROMPT_MODES:
            raise ValueError(
                f"Unknown prompts mode {self.prompts!r}; known: {PROMPT_MODES}"
            )

    @classmethod
    def from_preset(cls, name: str) -> "TraceConfig":
        if name not in PRESETS:
            raise ValueError(f"Unknown trace preset {name!r}; known: {PRESETS}")
        if name == "off":
            return cls(preset="off")
        if name == "summary":
            return cls(persist=True, preset="summary")
        if name == "trajectory":
            return cls(persist=True, evaluations=True, decisions=True,
                       model_calls=True, preset="trajectory")
        if name == "debug":
            return cls(persist=True, evaluations=True, decisions=True,
                       model_calls=True, tool_reads=True, preset="debug")
        # "develop": everything debug records, plus a fingerprint of each
        # prompt and response so a changed prompt is visible without the
        # trace ever holding what the prompt said.
        return cls(persist=True, evaluations=True, decisions=True,
                   model_calls=True, tool_reads=True, prompts="fingerprint",
                   preset="develop")

    @classmethod
    def coerce(cls, value: "TraceConfig | str") -> "TraceConfig":
        if isinstance(value, TraceConfig):
            return value
        if isinstance(value, str):
            return cls.from_preset(value)
        raise TypeError("trace must be a TraceConfig or a preset name")

    def allows(self, event_type: str) -> bool:
        if not self.persist:
            return False
        gate = _EVENT_GATES.get(event_type, "decisions")
        return bool(getattr(self, gate))

    def to_dict(self) -> dict[str, Any]:
        return {
            "preset": self.preset,
            "persist": self.persist,
            "evaluations": self.evaluations,
            "decisions": self.decisions,
            "model_calls": self.model_calls,
            "tool_reads": self.tool_reads,
            "prompts": self.prompts,
            # The tokens themselves are NOT recorded -- writing the identity
            # into the manifest would defeat the redaction they drive.
            "prompt_deny_tokens": len(self.prompt_deny_tokens),
        }
