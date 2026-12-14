"""Pure-data contracts shared by the kernel, model adapters, and runners.

This module must stay stdlib-only: it never imports the engine, model
providers, or tools.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Protocol, runtime_checkable


class ModelBudgetExhausted(RuntimeError):
    """A metered model handle refused a call: the call or token budget is
    spent. Contract-level (not an engine import) so leaf-level harness code
    can catch it and end an episode cleanly."""


class ModelConfigurationError(RuntimeError):
    """Fatal model configuration error that policy fallback must not hide.

    Provider adapters subclass this provider-neutral contract for errors that
    are deterministic for the run configuration. Transient request failures
    remain ordinary exceptions.
    """


class ModelCapabilityError(ModelConfigurationError):
    """The bound client cannot do what the runner requires.

    Deterministic for the run configuration, so it subclasses
    :class:`ModelConfigurationError` and is raised BEFORE any metered call:
    a client that does not map native tool calls cannot drive the whole-
    session task agent, and discovering that after spending the model budget
    on prose replies is strictly worse than being told at the start.
    """


@dataclass(frozen=True)
class ToolSpec:
    """One tool offered to a provider's native tool-calling interface.

    Provider-neutral: adapters map this onto their wire format (Anthropic
    ``tools[].input_schema``, OpenAI ``tools[].function.parameters``). The
    schema is JSON Schema, generated — never hand-written next to a second
    copy (see ``nexteval.agent.session_tools``).
    """

    name: str
    description: str
    input_schema: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": dict(self.input_schema),
        }


@dataclass(frozen=True)
class ModelToolCall:
    """One tool invocation a model emitted. ``arguments`` is untrusted data:
    it is validated by the kernel-side dispatcher, never executed as-is."""

    id: str
    name: str
    arguments: Mapping[str, Any]
    #: Why this call's arguments could not be read, or ``None`` when they
    #: were. An adapter that cannot decode the wire arguments must NOT fall
    #: back to an empty mapping and let the call run: most tools have a
    #: default for every parameter, so an empty mapping is a *valid* call
    #: that spends the budget on parameters the model never chose. Setting
    #: this makes the call undispatchable instead -- the runner turns it into
    #: a structured error the model can correct on its next turn. An explicit
    #: empty argument object remains a different, valid condition.
    #: Appended last with a default, so existing construction is unaffected.
    arguments_error: str | None = None
    #: Machine-readable reason for ``arguments_error`` (one of
    #: :data:`ARGUMENT_ERROR_KINDS`), so a runner can tell a call that was cut
    #: off at the reply's output limit -- recoverable by asking again with more
    #: room -- from arguments the model wrote badly. ``None`` for adapters that
    #: set only the prose ``arguments_error``, which callers read as
    #: ``"unreadable"``.
    arguments_error_kind: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "arguments": dict(self.arguments),
        }
        if self.arguments_error is not None:
            payload["arguments_error"] = self.arguments_error
        if self.arguments_error_kind is not None:
            payload["arguments_error_kind"] = self.arguments_error_kind
        return payload


#: Why a tool call's arguments could not be used
#: (:attr:`ModelToolCall.arguments_error_kind`):
#:
#: - ``"truncated"``: the reply stopped at its output limit while this call was
#:   being written, so its arguments are incomplete even if what arrived
#:   happens to parse;
#: - ``"provider_unparsed"``: the provider could not parse the argument text as
#:   JSON and forwarded it wrapped instead (see
#:   :func:`provider_unparsed_arguments`);
#: - ``"unreadable"``: the wire arguments were not a JSON object.
ARGUMENT_ERROR_KINDS = ("truncated", "provider_unparsed", "unreadable")

#: Keys under which a compatible gateway forwards argument text it could not
#: parse. Observed on an Anthropic-compatible route: a reply cut off inside a
#: tool call arrived as ``{"raw_arguments": "<partial JSON>"}``, a mapping that
#: an adapter checking only "is it an object?" dispatched as real arguments.
PROVIDER_UNPARSED_ARGUMENT_KEYS = ("raw_arguments",)


def provider_unparsed_arguments(
    arguments: Any, declared_properties: Iterable[str] | None = None
) -> bool:
    """Whether ``arguments`` is a gateway's wrapper around unparsed text.

    True for a mapping with exactly one key from
    :data:`PROVIDER_UNPARSED_ARGUMENT_KEYS` holding a string, unless the called
    tool itself declares that key as a parameter (``declared_properties``).
    With no declaration available the wrapper is assumed: treating unparsed
    text as a parameter value would dispatch a call the model never finished.
    """

    if not isinstance(arguments, Mapping) or len(arguments) != 1:
        return False
    ((key, value),) = arguments.items()
    if key not in PROVIDER_UNPARSED_ARGUMENT_KEYS or not isinstance(value, str):
        return False
    return declared_properties is None or key not in set(declared_properties)


@dataclass(frozen=True)
class ModelRequest:
    """Messages are provider-neutral mappings. Every turn carries ``role`` and
    ``content`` (a string). Two extensions exist for native tool calling, both
    ignored by text-only adapters and absent from text-only conversations:

    - an assistant turn may carry ``tool_calls``: a list of
      ``{"id", "name", "arguments"}`` mappings echoing calls the model made;
    - a ``role == "tool"`` turn carries ``tool_call_id`` and its ``content``
      is the serialized tool result for that call.
    """

    messages: tuple[Mapping[str, Any], ...]
    max_tokens: int = 1024
    temperature: float = 0.0
    #: What this call is for. Reasoning turns ("attempt", "session") versus
    #: corrective turns ("repair", "session_repair", which are formatting
    #: corrections, not reasoning tasks). A client may read this — e.g. to
    #: spend extended thinking only on the reasoning purposes, which is the
    #: only hard way to keep a provider's reasoning from consuming the whole
    #: completion ceiling before the answer starts. That is also why there is
    #: deliberately no separate "reasoning: off" request field: an adapter that
    #: ignored such a field would keep thinking while the caller believed it
    #: had been turned off, whereas an adapter that ignores ``purpose`` simply
    #: keeps today's behaviour.
    purpose: str = "attempt"  # "attempt" | "session" | "repair" | "session_repair"
    #: Native tool-calling: tools offered for this call. Empty means a plain
    #: text completion — exactly the pre-existing contract, so a text-only
    #: ``TextModel`` written before this field existed keeps working (it will
    #: simply never be sent tools by callers that check ``describe()``).
    tools: tuple[ToolSpec, ...] = ()
    #: "auto" (model may call or answer), "required" (must call some tool),
    #: or a tool name (must call that tool). Adapters map or reject.
    tool_choice: str = "auto"

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "messages": [dict(message) for message in self.messages],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "purpose": self.purpose,
        }
        if self.tools:
            payload["tools"] = [tool.to_dict() for tool in self.tools]
            payload["tool_choice"] = self.tool_choice
        return payload


@dataclass(frozen=True)
class TokenUsage:
    prompt: int = 0
    completion: int = 0
    #: How many of the billed ``completion`` tokens were internal reasoning,
    #: when the provider reports it — Anthropic
    #: ``usage.output_tokens_details.thinking_tokens``, OpenAI
    #: ``usage.completion_tokens_details.reasoning_tokens``. Normalized here
    #: rather than left in ``provider_meta`` for the same reason as
    #: ``ModelResponse.truncated``: whoever computes acceptance metrics for a
    #: run must be able to ask "how much of this spend was reasoning" without
    #: knowing which adapter produced the run.
    #:
    #: This is the measurement that has to stand in for a control. Reasoning
    #: cannot be bounded from the request (a thinking budget is a target, not a
    #: cap) so the only honest handle on it is an after-the-fact count.
    #:
    #: ``None`` means the provider did not report it, which is a different fact
    #: from "the model thought for zero tokens" and must never be read as 0 —
    #: the same discipline as ``truncated``. It is a *part of* ``completion``,
    #: not an addition to it, so ``total`` does not count it. Appended last
    #: with a default, so existing positional and keyword construction is
    #: unaffected and a client that never sets it keeps working.
    thinking: int | None = None

    @property
    def total(self) -> int:
        # `thinking` is a subset of `completion`, already billed inside it;
        # adding it here would double count.
        return self.prompt + self.completion

    def to_dict(self) -> dict[str, int | None]:
        # `thinking` is always present, as an explicit null when unreported:
        # a key that vanishes when unknown reads as "this run had none".
        return {
            "prompt": self.prompt,
            "completion": self.completion,
            "thinking": self.thinking,
        }


@dataclass(frozen=True)
class ModelResponse:
    text: str
    reasoning: str = ""
    usage: TokenUsage = field(default_factory=TokenUsage)
    latency_s: float = 0.0
    provider_meta: Mapping[str, Any] = field(default_factory=dict)
    #: Normalized "the provider stopped at the completion ceiling" signal.
    #: Providers spell this differently — Anthropic ``stop_reason ==
    #: "max_tokens"``, OpenAI ``finish_reason == "length"`` — and a policy must
    #: not branch on a provider-specific key, so each adapter maps its own
    #: field here and leaves the raw string in ``provider_meta`` for audit.
    #: This is a condition callers *detect*, never one they prevent: with
    #: extended thinking on, reasoning shares the completion ceiling with the
    #: answer and is emitted first, and its budget is a target rather than a
    #: cap, so no request-side setting short of turning thinking off keeps the
    #: answer from being crowded out.
    #: ``None`` means the client did not report it: a third-party ``TextModel``
    #: written before this field existed keeps working and reports ``None``,
    #: which callers must treat as *unknown*, never as ``False``. Appended last
    #: with a default so existing positional and keyword construction is
    #: unaffected.
    truncated: bool | None = None
    #: Native tool calls the model emitted, in emission order. Empty for
    #: text-only replies and for adapters that predate tool calling —
    #: callers must treat "no tool_calls" and "text-only adapter" alike.
    tool_calls: tuple[ModelToolCall, ...] = ()
    #: The provider's own content blocks, exactly as received, for protocols
    #: that require **verbatim replay** of a prior assistant turn.
    #:
    #: Extended thinking is the motivating case: the provider returns signed
    #: ``thinking``/``redacted_thinking`` blocks and requires the complete,
    #: unmodified blocks — signature included — back in the last assistant
    #: message when tool results are returned. Text extracted into
    #: :attr:`reasoning` cannot satisfy that: a signature does not survive
    #: normalization, and a re-serialized turn is a different turn.
    #:
    #: **Opaque by contract.** Only the adapter that produced it may
    #: interpret it. Nothing in the kernel, the runner or a policy reads,
    #: parses, validates, reorders or edits these blocks; they are carried
    #: back out the way they came in. A caller that mutates them has broken
    #: the signature and should expect the provider to reject the turn.
    #:
    #: Empty for adapters that need no replay, so existing clients are
    #: unaffected and every non-replay path is byte-identical to before.
    #: Appended last with a default, like ``truncated`` and ``tool_calls``.
    raw_content: tuple[Mapping[str, Any], ...] = ()


@runtime_checkable
class TextModel(Protocol):
    def complete(self, request: ModelRequest) -> ModelResponse:
        ...

    def describe(self) -> Mapping[str, Any]:
        """Provider, model id, decoding params. Never credentials."""
        ...


@runtime_checkable
class ToolManualStore(Protocol):
    """Bounded, traced access to the tool manuals for this decision.

    Structural, not an import: ``agent/`` stays leaf-level and the concrete
    store lives with the catalog.
    """

    @property
    def reads(self) -> tuple[str, ...]:
        ...

    def ids(self) -> tuple[str, ...]:
        ...

    def summaries(self) -> Mapping[str, str]:
        ...

    def read(self, tool_id: str, detail: str = "full") -> str:
        ...

    def read_many(self, tool_ids: tuple[str, ...], detail: str = "full") -> Mapping[str, str]:
        ...


#: The action-surface prefix a task-agent sees on its native tools
#: (``act_model_step``). Manual and catalog lookup is by CATALOG id
#: (``model_step``), so the prefixed spelling is the predictable mistake --
#: and the one an unhelpful error leaves the agent to guess its way out of.
ACTION_TOOL_PREFIX = "act_"


def unknown_id_message(label: str, value: Any, known: Iterable[str]) -> str:
    """An error a caller can act on: what was wrong, and what is valid.

    An id-only message ("Unknown tool id: 'act_model_step'") says nothing
    about the namespace that was got wrong, which is why each observed
    failure cost a tool call to recover from. This names the valid set and,
    when the id is merely the prefixed action-surface spelling, says so
    outright.

    Deliberately NOT an alias: accepting ``act_model_step`` as a lookup key
    would keep two live namespaces for one concept. Naming the mistake is
    help; silently absorbing it is a second contract.
    """

    known_ids = sorted(str(item) for item in known)
    text = str(value)
    hint = ""
    if text.startswith(ACTION_TOOL_PREFIX):
        bare = text[len(ACTION_TOOL_PREFIX):]
        if bare in known_ids:
            hint = (
                f" -- {text!r} is the action-tool name; the {label} is "
                f"{bare!r} (drop the {ACTION_TOOL_PREFIX!r} prefix)"
            )
    return f"Unknown {label}: {value!r}{hint}. Valid: {known_ids}"
