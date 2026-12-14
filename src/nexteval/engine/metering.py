"""Kernel-owned model-call accounting.

Metering is budget accounting — the same trust class as ``BudgetLedger`` — so
it lives in the engine and depends only on the ``TextModel`` protocol plus an
event callback; it imports zero provider code. The metered handle is the only
``TextModel`` a policy ever receives, and one policy decision is never assumed
to equal one provider call: every ``complete()`` — first attempt, repair,
provider error — is counted individually and traced. Model accounting is
fully separate from ``nfev``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Callable, Mapping

from ..trace.sanitize import redact_credentials, sanitize_exchange

# ModelBudgetExhausted moved to the leaf-level contracts (harness code must
# catch it without importing the engine); re-imported here so every
# pre-existing `from .metering import ModelBudgetExhausted` keeps working.
from nexteval.agent.contracts import (
    ModelBudgetExhausted,
    ModelRequest,
    ModelResponse,
    TextModel,
)


@dataclass
class ModelAccounting:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    errors: int = 0
    calls_by_purpose: dict[str, int] = field(default_factory=dict)
    #: Reasoning tokens summed over the calls that reported them, and how many
    #: calls that sum covers. Two fields rather than one nullable total: a run
    #: can mix clients that report the count with clients that do not, and
    #: ``calls_reporting_thinking == 0`` is then the honest reading "nobody
    #: reported any" as distinct from "the models thought for zero tokens".
    #: Compare against ``calls`` before quoting the sum as a share of spend.
    #: These are a *part of* ``completion_tokens``, already counted there.
    thinking_tokens: int = 0
    calls_reporting_thinking: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "errors": self.errors,
            "calls_by_purpose": dict(self.calls_by_purpose),
            "thinking_tokens": self.thinking_tokens,
            "calls_reporting_thinking": self.calls_reporting_thinking,
        }


class MeteredTextModel:
    """The only path from a policy to a provider during a solve.

    - call budget: consume-before-call; a provider error still counted;
    - token budget: trailing — a call may cross the ceiling, the next call is
      refused (completion size is unknowable in advance).
    """

    def __init__(
        self,
        inner: TextModel,
        *,
        max_calls: int | None,
        max_tokens: int | None,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
        prompt_capture: str = "off",
        prompt_deny_tokens: tuple[str, ...] = (),
    ) -> None:
        self._inner = inner
        self._max_calls = max_calls
        self._max_tokens = max_tokens
        self._on_event = on_event
        #: Every provider call in a solve passes through here, so this is the
        #: one place capture has to be wired for coverage to be complete.
        #: "off" everywhere by default; see nexteval.trace.sanitize.
        self._prompt_capture = prompt_capture
        self._prompt_deny_tokens = tuple(prompt_deny_tokens)
        self._decision_id: int | None = None
        self.accounting = ModelAccounting()

    def bind_decision(self, decision_id: int) -> None:
        self._decision_id = decision_id

    @property
    def remaining_calls(self) -> int | None:
        if self._max_calls is None:
            return None
        return max(0, self._max_calls - self.accounting.calls)

    @property
    def remaining_tokens(self) -> int | None:
        if self._max_tokens is None:
            return None
        return max(0, self._max_tokens - self.accounting.total_tokens)

    def _emit(self, payload: dict[str, Any]) -> None:
        if self._on_event is not None:
            self._on_event("model_call", payload)

    def complete(self, request: ModelRequest) -> ModelResponse:
        if self._max_calls is not None and self.accounting.calls >= self._max_calls:
            raise ModelBudgetExhausted(
                f"Model call budget of {self._max_calls} is exhausted"
            )
        if self._max_tokens is not None and self.accounting.total_tokens >= self._max_tokens:
            raise ModelBudgetExhausted(
                f"Model token budget of {self._max_tokens} is exhausted"
            )
        self.accounting.calls += 1
        purpose = request.purpose
        self.accounting.calls_by_purpose[purpose] = (
            self.accounting.calls_by_purpose.get(purpose, 0) + 1
        )
        call_index = self.accounting.calls
        start = perf_counter()
        try:
            response = self._inner.complete(request)
        except Exception as exc:  # Provider errors consumed a metered call.
            self.accounting.errors += 1
            self._emit(
                {
                    "call_index": call_index,
                    "decision_id": self._decision_id,
                    "purpose": purpose,
                    "ok": False,
                    # Redacted: a provider error can quote the request URL or
                    # an echoed header, and either can carry a credential.
                    "error": redact_credentials(f"{type(exc).__name__}: {exc}"),
                    "latency_s": perf_counter() - start,
                }
            )
            raise
        self.accounting.prompt_tokens += response.usage.prompt
        self.accounting.completion_tokens += response.usage.completion
        # Only calls that actually reported a count contribute, and the run
        # records how many did, so an unreported count can never be silently
        # summed as a zero.
        if response.usage.thinking is not None:
            self.accounting.thinking_tokens += response.usage.thinking
            self.accounting.calls_reporting_thinking += 1
        self._emit(
            {
                "call_index": call_index,
                "decision_id": self._decision_id,
                "purpose": purpose,
                "ok": True,
                # `usage` gained a "thinking" key: how much of this call's
                # completion was reasoning, null where the client did not say.
                "usage": response.usage.to_dict(),
                "latency_s": response.latency_s,
                # Normalized: trace analysis asks "was this call cut off at the
                # ceiling" without knowing which provider produced it. None
                # means the client did not report it. The raw provider string
                # stays in provider_meta below -- committed bundles read it.
                "truncated": response.truncated,
                # Content-free and client-independent: how many native calls
                # arrived and how many the adapter marked undispatchable (cut
                # off at the output limit, forwarded unparsed, unreadable), so
                # a reply that could not act is visible at every capture level.
                "tool_calls": _tool_call_summary(getattr(response, "tool_calls", ()) or ()),
                "provider_meta": _redact_meta(response.provider_meta),
                **sanitize_exchange(
                    messages=getattr(request, "messages", ()),
                    response_text=getattr(response, "text", None),
                    response_content=getattr(response, "raw_content", None),
                    tool_calls=getattr(response, "tool_calls", None),
                    mode=self._prompt_capture,
                    deny_tokens=self._prompt_deny_tokens,
                ),
            }
        )
        return response

    def describe(self) -> Mapping[str, Any]:
        return {
            "metered": True,
            "max_calls": self._max_calls,
            "max_tokens": self._max_tokens,
            "prompt_capture": self._prompt_capture,
            "inner": dict(self._inner.describe()),
        }


class PolicyModelHandle:
    """What a policy actually receives: ``complete`` and ``describe``, no more.

    The metered object itself carries the counters, the limits, and the inner
    provider client. Handing it over directly meant a policy could reset
    ``accounting.calls`` or call ``_inner.complete`` unmetered, which would make
    ``model_call_limit`` -- the guarantee every provider-run manifest rests on
    -- untrue.

    This is bug containment, not a sandbox: nothing in one Python process can
    stop determined introspection. It removes the accidental path and the
    public footgun.
    """

    __slots__ = ("_meter",)

    def __init__(self, meter: "MeteredTextModel") -> None:
        object.__setattr__(self, "_meter", meter)

    def complete(self, request: ModelRequest) -> ModelResponse:
        return object.__getattribute__(self, "_meter").complete(request)

    def describe(self) -> Mapping[str, Any]:
        return dict(object.__getattribute__(self, "_meter").describe())

    def __repr__(self) -> str:
        return "PolicyModelHandle(metered=True)"


_SENSITIVE_META_KEYS = {
    "authorization",
    "api_key",
    "auth_token",
    "access_token",
    "refresh_token",
    "token",
    "key",
    "secret",
    "password",
    "credential",
    "credentials",
    "private_key",
    "x-api-key",
    "content",
    "text",
    "message",
    "response",
    "output",
    "analysis",
    "reasoning",
    "reasoning_text",
    "reasoning_content",
}


def _tool_call_summary(calls: Any) -> dict[str, Any]:
    kinds: dict[str, int] = {}
    returned = 0
    for call in calls:
        returned += 1
        if getattr(call, "arguments_error", None) is not None:
            kind = str(getattr(call, "arguments_error_kind", None) or "unreadable")
            kinds[kind] = kinds.get(kind, 0) + 1
    return {
        "returned": returned,
        "undispatchable": sum(kinds.values()),
        "argument_errors": dict(sorted(kinds.items())),
    }


def _redact_meta(meta: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively remove credentials and model-authored text from trace meta."""

    def safe(value: Any) -> Any:
        if isinstance(value, Mapping):
            return {
                str(key): safe(child)
                for key, child in value.items()
                if str(key).lower() not in _SENSITIVE_META_KEYS
            }
        if isinstance(value, (list, tuple)):
            return [safe(child) for child in value]
        return value

    return safe(meta)
