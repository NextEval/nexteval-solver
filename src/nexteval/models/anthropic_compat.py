"""Anthropic-compatible Messages API client over the standard library.

Targets any endpoint that speaks the Anthropic ``/v1/messages`` protocol,
configured through the standard environment variables:

- ``ANTHROPIC_BASE_URL``   (e.g. ``https://gateway.example/api/v3``;
  a coding route such as ``.../api/coding`` resolves to
  ``.../api/coding/v1/messages``)
- ``ANTHROPIC_AUTH_TOKEN`` (``ANTHROPIC_API_KEY`` is accepted as a fallback)
- ``ANTHROPIC_MODEL``
- ``NEXTEVAL_THINKING`` (optional: ``enabled``, ``disabled``, or ``auto``)
- ``NEXTEVAL_THINKING_BUDGET_TOKENS`` (optional; used with ``enabled``)
- ``NEXTEVAL_THINKING_PURPOSES`` (optional; comma-separated
  ``ModelRequest.purpose`` values that get extended thinking, default
  ``attempt,session``)
- ``NEXTEVAL_OUTPUT_RESERVE_TOKENS`` (optional; minimum arithmetic headroom
  after the thinking target, default 1536)

Extended thinking and the completion ceiling
--------------------------------------------

Three facts about the protocol, which together decide most of what this module
does:

1. ``max_tokens`` is the hard ceiling on **total** output. Thinking and
   response text are billed against it together.
2. Thinking is emitted **first**. A call that thinks its way to the ceiling
   never begins the answer: the full completion is billed and no text arrives.
3. ``thinking.budget_tokens`` does **not** bound thinking. Anthropic's extended
   thinking documentation is explicit that the budget is a target rather than a
   strict cap, and that ``max_tokens`` remains the hard ceiling on total
   output. The budget steers depth; it promises nothing.

No arithmetic on ``budget_tokens`` can guarantee room for the answer. The
reserve check below is instead a configuration guard: it rejects requests that
do not even allocate the requested arithmetic headroom, while truncation
detection and corrective turns remain necessary because a provider may exceed
the thinking target. With ``budget_tokens=1024`` inside ``max_tokens=2048``, a
call can be billed the full ceiling and still return no text at all.

There is exactly one hard control over thinking: **not enabling it**. That is
what :meth:`AnthropicCompatClient._thinking_mode` is for — thinking is spent on
the reasoning purposes and withheld from the corrective ones, so the turn that
has to recover from a truncated reply has the entire ceiling available for its
answer. That is a guarantee; a budget is not.

What cannot be prevented has to be observed, so a call also reports whether the
provider stopped at the ceiling (:attr:`ModelResponse.truncated`) and how much
of the ceiling reasoning consumed (:attr:`TokenUsage.thinking`).

Invalid protocol pairings and configured headroom violations are refused
before the wire: see
:meth:`AnthropicCompatClient._check_thinking_budget`.

Extended thinking also forces ``temperature`` to 1, so a request asking for 0.0
is not sampled at 0.0. That override is required by the protocol and stays;
what changes is that the record now says so — ``provider_meta`` carries
``temperature_requested`` and ``temperature_effective``, plus
``thinking_effective``, the mode this particular call was sent with (which
``thinking_requested``, a client-level setting, cannot give once purposes are
filtered).

Forward note, deliberately not acted on here. ``thinking: {"type": "enabled",
"budget_tokens": N}`` is deprecated on Claude Opus 4.6 / Sonnet 4.6 and returns
400 on Claude Opus 4.7 and later; the replacement is ``thinking: {"type":
"adaptive"}`` with ``output_config: {"effort": ...}``. Depth is *less*
controllable there — an effort level, no token number at all — while
``max_tokens`` stays the only ceiling and thinking still comes first. Whoever
adds that mode should expect the truncation-recovery path to matter more, not
less, and should not read the absence of ``budget_tokens`` as the absence of
this failure mode.

One ``complete()`` call performs **exactly one HTTP POST**. There are no
internal retries: any HTTP or transport failure raises
:class:`ProviderRequestError` after that single request, so the kernel's
``model_call_limit`` is a strict upper bound on actual provider wire requests.
Retrying is a future kernel-owned policy; if it ever calls ``complete()``
again, that is a new metered, traced call.

The implementation uses only ``urllib`` so the optional ``llm`` extra carries
no mandatory provider SDK. The token is held in a private attribute and never
appears in ``describe()``, ``repr``, logs, traces, or exceptions.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from time import perf_counter
from typing import Any, Iterable, Mapping

from nexteval.agent.contracts import (
    ModelConfigurationError,
    ModelRequest,
    ModelResponse,
    ModelToolCall,
    TokenUsage,
    provider_unparsed_arguments,
)
from nexteval.agent.tool_export import tool_projection_receipt

_ENV_BASE_URL = "ANTHROPIC_BASE_URL"
_ENV_AUTH_TOKEN = "ANTHROPIC_AUTH_TOKEN"
_ENV_API_KEY = "ANTHROPIC_API_KEY"
_ENV_MODEL = "ANTHROPIC_MODEL"
_ENV_THINKING = "NEXTEVAL_THINKING"
_ENV_THINKING_BUDGET = "NEXTEVAL_THINKING_BUDGET_TOKENS"
_ENV_THINKING_PURPOSES = "NEXTEVAL_THINKING_PURPOSES"
_ENV_OUTPUT_RESERVE = "NEXTEVAL_OUTPUT_RESERVE_TOKENS"
_THINKING_MODES = {"enabled", "disabled", "auto"}

#: Reasoning turns. A repair turn is a formatting correction, not a reasoning
#: task, so it does not get extended thinking and is left at the caller's
#: temperature instead of the 1.0 that extended thinking forces.
#:
#: This set is the *only* hard control this client has over thinking: the
#: budget steers depth but cannot bound it, so the sole way to guarantee that a
#: turn's whole ``max_tokens`` is available for its answer is not to enable
#: thinking on that turn. Corrective turns are exactly the turns that need the
#: guarantee, since they exist to recover from an answer that never arrived.
DEFAULT_THINKING_PURPOSES: tuple[str, ...] = ("attempt", "session")
CORRECTIVE_PURPOSES = frozenset(("repair", "session_repair"))

#: What this endpoint lets us do about reasoning. A frozen declaration made
#: by the caller, never sniffed from the model name -- the next model with
#: this behavior will be called something else.
#:
#: ``controllable``  thinking can be turned off, so a corrective turn can be
#:                   sent with it off (the Anthropic adapter's recovery).
#: ``mandatory``     thinking cannot be disabled. The corrective turn must
#:                   instead be given room to answer AFTER reasoning, and the
#:                   run record must not claim thinking was off.
#: ``unknown``       not established. Budgeted like ``mandatory`` -- assume
#:                   reasoning may consume the ceiling -- but nothing is
#:                   asserted about it, and no disable directive is sent.
REASONING_CAPABILITIES = ("controllable", "mandatory", "unknown")

#: Default response allocation is deliberately larger than 1024 tokens of
#: arithmetic headroom, so that the known-bad 1024/2048 configuration
#: fails explicitly. Equality is valid: this is a minimum reserve.
DEFAULT_OUTPUT_RESERVE_TOKENS = 1536


class ProviderConfigurationError(ModelConfigurationError):
    pass


class ProviderRequestError(RuntimeError):
    """Sanitized provider failure with an explicit, fail-closed retry category."""

    def __init__(
        self, message: str, *, category: str = "unknown", status_code: int | None = None
    ) -> None:
        super().__init__(message)
        self.category = category
        self.status_code = status_code

    @property
    def retryable(self) -> bool:
        return self.category in {"transport", "server", "rate_limit"}


_QUOTA_ERROR_CODES = frozenset({
    "insufficient_quota", "quota_exceeded", "billing_hard_limit_reached",
})
_RATE_LIMIT_ERROR_CODES = frozenset({
    "rate_limit", "rate_limit_exceeded", "rate_limit_error",
})


def _classify_http_error(status_code: int, body: str) -> str:
    """Classify raw HTTP error JSON, never human prose or truncated log text."""

    if status_code in {401, 403}:
        return "auth"
    if 500 <= status_code <= 599:
        return "server"
    if status_code in {400, 404, 422}:
        return "bad_request"
    if status_code != 429:
        return "unknown"
    try:
        data = json.loads(body)
    except (ValueError, RecursionError):
        return "unknown"
    error = data.get("error") if isinstance(data, Mapping) else None
    if not isinstance(error, Mapping):
        return "unknown"
    codes = {
        value.lower()
        for key in ("code", "type")
        if isinstance(value := error.get(key), str)
    }
    # Quota exhaustion wins over a generic throttling type in the same error.
    if codes & _QUOTA_ERROR_CODES:
        return "quota"
    if codes & _RATE_LIMIT_ERROR_CODES:
        return "rate_limit"
    return "unknown"


def _safe_url(url: str) -> str:
    """A URL with any userinfo and query stripped, for logs and artifacts.

    Credentials belong in a header, but nothing stops an operator putting them
    in the URL, and this string reaches the run manifest through ``describe()``
    and the trace through provider error text.
    """

    try:
        parts = urllib.parse.urlsplit(url)
    except ValueError:  # pragma: no cover - defensive
        return "<unparseable url>"
    host = parts.hostname or ""
    if parts.port:
        host = f"{host}:{parts.port}"
    return urllib.parse.urlunsplit((parts.scheme, host, parts.path, "", ""))


def _reported_int(source: Mapping[str, Any] | None, key: str) -> int | None:
    """A provider-reported integer, or ``None`` when it was not reported.

    ``None`` and ``0`` are different facts here — "the endpoint said nothing"
    versus "the endpoint said none" — so a missing key, a null, or a
    non-numeric value all come back as ``None`` rather than being coerced to a
    number. ``bool`` is excluded on purpose: it is an ``int`` subclass in
    Python, and a provider sending ``true`` means a flag, not a count.
    """

    if not isinstance(source, Mapping):
        return None
    value = source.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value)


def _parse_purposes(value: str | Iterable[str]) -> frozenset[str]:
    """``"attempt, session"`` or ``("attempt", "session")`` -> a purpose set."""

    names = value.split(",") if isinstance(value, str) else list(value)
    return frozenset(str(name).strip() for name in names if str(name).strip())


def _messages_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/v1"):
        return base + "/messages"
    return base + "/v1/messages"


def _sanitize_error_detail(detail: str, secrets: tuple[str | None, ...]) -> str:
    """Provider error text, made safe for exceptions.

    A provider or intermediary proxy can echo request headers back in an
    error body, so any configured secret is redacted before the text can
    reach logs or traces, and the detail is capped.
    """

    for secret in secrets:
        if secret and secret in detail:
            detail = detail.replace(secret, "<redacted-credential>")
    return detail[:300]


def _read_tool_calls(
    content: list[Any], request: ModelRequest, stop_reason: Any
) -> tuple[ModelToolCall, ...]:
    """``tool_use`` blocks -> provider-neutral calls, never guessing arguments.

    Three shapes are undispatchable. Each keeps an empty ``arguments`` and
    explains itself in ``arguments_error`` / ``arguments_error_kind``, so the
    runner returns a structured error instead of spending evaluations on
    parameters the model never finished choosing:

    - ``input`` is not an object (``"unreadable"``): most tools default every
      parameter, so ``{}`` would be a *valid* call;
    - ``input`` is a gateway's wrapper around text it could not parse, such as
      ``{"raw_arguments": "<partial JSON>"}`` (``"provider_unparsed"``);
    - the reply stopped at ``max_tokens`` and this block is its last content
      block (``"truncated"``): output ended while the call was being written.
      A gateway may still parse the fragment into an object, so an object
      here proves nothing. Blocks before it were closed before the next one
      began and stay dispatchable.
    """

    declared = {
        spec.name: tuple((spec.input_schema or {}).get("properties", {}) or ())
        for spec in (request.tools or ())
    }
    blocks = [block for block in content if isinstance(block, Mapping)]
    cut_off = stop_reason == "max_tokens" and bool(blocks) and blocks[-1].get("type") == "tool_use"
    calls: list[ModelToolCall] = []
    for position, block in enumerate(blocks):
        if block.get("type") != "tool_use":
            continue
        name = str(block.get("name", ""))
        raw = block.get("input")
        arguments: dict[str, Any] = {}
        error: str | None = None
        kind: str | None = None
        if cut_off and position == len(blocks) - 1:
            kind = "truncated"
            error = ("the reply reached its output limit (max_tokens) while this "
                     "tool call was being written, so its arguments are incomplete")
        elif not isinstance(raw, Mapping):
            kind = "unreadable"
            error = "the tool_use block carried no 'input' object"
        elif provider_unparsed_arguments(raw, declared.get(name)):
            kind = "provider_unparsed"
            error = ("the provider could not parse this tool call's arguments as a "
                     "JSON object and forwarded the raw text instead")
        else:
            arguments = dict(raw)
        calls.append(ModelToolCall(
            id=str(block.get("id", "")), name=name, arguments=arguments,
            arguments_error=error, arguments_error_kind=kind,
        ))
    return tuple(calls)


def _thinking_record(
    body: Mapping[str, Any], *, reasoning_blocks: int, reasoning_chars: int,
    thinking_tokens: int | None,
) -> dict[str, Any]:
    """Sent versus observed reasoning, kept apart and honest about gaps.

    ``thinking_sent`` is the control this request carried (``None`` when the
    field was omitted, which leaves the provider's own default in force).
    ``thinking_observed`` is what came back: ``"returned"`` (reasoning blocks,
    text or a positive reported count), ``"none_returned"`` (none, and the
    provider reported zero reasoning tokens), or ``"none_returned_unreported"``
    (none returned, but the provider reports no reasoning count -- hidden
    reasoning cannot be ruled out). Counts only; never reasoning text.
    """

    control = body.get("thinking")
    sent = control.get("type") if isinstance(control, Mapping) else None
    if reasoning_blocks or reasoning_chars or (thinking_tokens or 0) > 0:
        observed = "returned"
    elif thinking_tokens == 0:
        observed = "none_returned"
    else:
        observed = "none_returned_unreported"
    return {
        "thinking_sent": sent,
        "thinking_observed": observed,
        "thinking_tokens_reported": thinking_tokens,
    }


def _tool_call_counts(calls: Iterable[ModelToolCall]) -> dict[str, Any]:
    """Content-free tool-call counts for ``provider_meta`` (and so the trace)."""

    calls = tuple(calls)
    kinds: dict[str, int] = {}
    for call in calls:
        if call.arguments_error is not None:
            kind = call.arguments_error_kind or "unreadable"
            kinds[kind] = kinds.get(kind, 0) + 1
    return {
        "tool_calls_returned": len(calls),
        "tool_calls_undispatchable": sum(kinds.values()),
        "tool_call_argument_errors": dict(sorted(kinds.items())),
    }


class AnthropicCompatClient:
    def __init__(
        self,
        *,
        base_url: str | None = None,
        model: str | None = None,
        auth_token: str | None = None,
        timeout_s: float = 120.0,
        thinking: str | None = None,
        thinking_budget_tokens: int | None = None,
        thinking_purposes: Iterable[str] | str | None = None,
        reasoning_capability: str = "controllable",
        corrective_max_tokens: int | None = None,
        output_reserve_tokens: int | None = None,
    ) -> None:
        self._base_url = base_url or os.environ.get(_ENV_BASE_URL, "")
        self._model = model or os.environ.get(_ENV_MODEL, "")
        token = auth_token or os.environ.get(_ENV_AUTH_TOKEN) or os.environ.get(_ENV_API_KEY)
        missing = []
        if not self._base_url:
            missing.append(_ENV_BASE_URL)
        if not self._model:
            missing.append(_ENV_MODEL)
        if not token:
            missing.append(f"{_ENV_AUTH_TOKEN} (or {_ENV_API_KEY})")
        if missing:
            raise ProviderConfigurationError(
                "Missing provider configuration: " + ", ".join(missing)
            )
        self._token = token
        self._url = _messages_url(self._base_url)
        self._timeout_s = timeout_s
        configured_thinking = (
            thinking
            or os.environ.get(_ENV_THINKING, "")
        )
        self._thinking = configured_thinking.strip().lower() or None
        if self._thinking is not None and self._thinking not in _THINKING_MODES:
            raise ProviderConfigurationError(
                f"{_ENV_THINKING} must be one of {sorted(_THINKING_MODES)}"
            )
        configured_budget = thinking_budget_tokens
        budget_text = os.environ.get(_ENV_THINKING_BUDGET)
        if configured_budget is None and budget_text:
            try:
                configured_budget = int(budget_text)
            except ValueError as exc:
                raise ProviderConfigurationError(
                    f"{_ENV_THINKING_BUDGET} must be an integer"
                ) from exc
        self._thinking_budget_tokens = configured_budget or 512
        if self._thinking_budget_tokens < 1:
            raise ProviderConfigurationError(
                f"{_ENV_THINKING_BUDGET} must be positive"
            )
        if thinking_purposes is not None:
            # An explicit empty collection is honoured: it means "never spend
            # thinking budget", which is a legitimate thing to configure.
            self._thinking_purposes = _parse_purposes(thinking_purposes)
        else:
            env_purposes = (
                os.environ.get(_ENV_THINKING_PURPOSES)
                or ""
            ).strip()
            # A blank variable is "unset", not "no purposes": a typo that
            # silently disabled reasoning everywhere would be the same class of
            # bug this client is being fixed for.
            self._thinking_purposes = (
                _parse_purposes(env_purposes)
                if env_purposes
                else frozenset(DEFAULT_THINKING_PURPOSES)
            )
        if reasoning_capability not in REASONING_CAPABILITIES:
            raise ProviderConfigurationError(
                "Unknown reasoning_capability %r; choose one of %s."
                % (reasoning_capability, ", ".join(REASONING_CAPABILITIES))
            )
        self._reasoning_capability = reasoning_capability
        self._corrective_max_tokens = (
            None if corrective_max_tokens is None else int(corrective_max_tokens))
        if (self._corrective_max_tokens is not None
                and self._corrective_max_tokens < 1):
            raise ProviderConfigurationError(
                "corrective_max_tokens must be a positive number of tokens, "
                f"got {corrective_max_tokens!r}")
        forbidden_purposes = self._thinking_purposes & CORRECTIVE_PURPOSES
        if forbidden_purposes:
            raise ProviderConfigurationError(
                "Corrective purposes cannot enable thinking: "
                + ", ".join(sorted(forbidden_purposes))
            )
        configured_reserve = output_reserve_tokens
        reserve_text = os.environ.get(_ENV_OUTPUT_RESERVE)
        if configured_reserve is None and reserve_text:
            try:
                configured_reserve = int(reserve_text)
            except ValueError as exc:
                raise ProviderConfigurationError(
                    f"{_ENV_OUTPUT_RESERVE} must be an integer"
                ) from exc
        self._output_reserve_tokens = (
            DEFAULT_OUTPUT_RESERVE_TOKENS
            if configured_reserve is None
            else int(configured_reserve)
        )
        if self._output_reserve_tokens < 1:
            raise ProviderConfigurationError(
                f"{_ENV_OUTPUT_RESERVE} must be positive"
            )
        self._check_corrective_ceiling()

    def _check_corrective_ceiling(self) -> None:
        """Startup refusal for a corrective ceiling with no room to answer.

        Runs AFTER the reserve is resolved, so an omitted reserve is compared
        as resolved, not as zero; otherwise a ceiling accepted at construction
        could be rejected on the FIRST CORRECTION -- mid-run, which is the
        failure a startup check exists to prevent.

        The floor depends on what the mode actually declares:

        ``enabled``   thinking_budget_tokens + reserve. Both are known.
        ``auto``      the reserve alone. Auto sends no ``budget_tokens`` -- the
                      provider decides whether and how much to think -- so
                      adding a budget here would invent a number. The ceiling
                      must still hold the answer reserve, and that much is
                      checkable, so it is checked rather than skipped.
        ``disabled``  nothing to check; reasoning is off.

        This is a configuration guard only. It does not make provider
        reasoning stop, and no finite reserve can.
        """

        if self._corrective_max_tokens is None:
            return
        if self._thinking == "enabled":
            floor = (self._thinking_budget_tokens or 0) + self._output_reserve_tokens
            basis = (f"thinking budget {self._thinking_budget_tokens} plus "
                     f"reserve {self._output_reserve_tokens}")
        elif self._thinking == "auto":
            floor = self._output_reserve_tokens
            basis = (f"reserve {self._output_reserve_tokens} (auto mode declares "
                     "no thinking budget, so none is assumed)")
        else:
            return
        if self._corrective_max_tokens < floor:
            raise ProviderConfigurationError(
                "corrective_max_tokens leaves no room for the answer: "
                f"{self._corrective_max_tokens} is below {basis}, i.e. below "
                f"{floor}. Raise corrective_max_tokens or lower the reserve. "
                "This is a startup configuration check only -- it does not "
                "make provider reasoning stop."
            )

    def __repr__(self) -> str:  # Keep the token out of accidental logging.
        return f"AnthropicCompatClient(model={self._model!r})"

    def _thinking_mode(self, purpose: str) -> str | None:
        """The thinking mode this particular request gets, or None to omit it.

        This is the load-bearing control in this module. Thinking shares one
        ceiling with the answer and is emitted first, and its budget is a
        target rather than a cap, so the only way to guarantee a turn can
        answer at all is to send it with thinking off. Corrective turns
        ("repair", "session_repair") are therefore excluded by default: they
        are formatting corrections, they follow a reply that already failed —
        usually by being cut off — and they must not fail the same way.

        ``purpose`` has been on every :class:`ModelRequest` from the start and
        this client never read it. Which purposes are worth extended thinking
        is client configuration rather than a request field on purpose: a
        request field would fail open, because a third-party client that
        ignored it would keep thinking while the caller believed otherwise.
        """

        if self._thinking is None:
            return None
        # Corrective turns are a protocol invariant, not a preference. This
        # check deliberately precedes both auto mode and the configurable set.
        #
        # It holds only where thinking CAN be disabled. A mandatory-thinking
        # endpoint rejects thinking={"type": "disabled"} outright:
        #
        #     HTTP 400 InvalidParameter: thinking.type `disabled` ...
        #
        # So on such an endpoint this "recovery" does not merely fail to
        # help -- it turns every corrective call into a provider error, and
        # the decision is lost to a transport failure rather than to the
        # formatting problem the repair existed to fix. A mandatory endpoint
        # keeps its configured mode and relies on the corrective ceiling
        # instead; see docs/reasoning-capability.md.
        if purpose in CORRECTIVE_PURPOSES:
            if self._reasoning_capability == "controllable":
                return "disabled"
            return self._thinking
        if self._thinking == "enabled" and purpose not in self._thinking_purposes:
            return "disabled"
        return self._thinking

    def _reasoning_metadata(self, request: ModelRequest) -> dict[str, Any]:
        """Normalized per-call reasoning fields, identical in both adapters.

        Absent here until now: the docs said both adapters recorded purpose,
        capability and the requested/effective ceilings, and this one did not,
        so a trace could not say which ceiling a corrective turn actually ran
        under. Counts and names only.
        """

        return {
            "purpose": str(request.purpose),
            "reasoning_capability": self._reasoning_capability,
            "max_tokens_requested": int(request.max_tokens),
            "max_tokens_effective": self.effective_max_tokens(request),
        }

    def _response_metadata(self, request, body, data) -> dict[str, Any]:
        """Provider metadata for one response. Split out so it is testable."""

        return dict(self._reasoning_metadata(request))

    def effective_max_tokens(self, request: ModelRequest) -> int:
        """The ceiling this request will actually be sent with.

        A corrective turn on a mandatory-thinking endpoint cannot be helped by
        disabling thinking -- the endpoint rejects that outright -- so the only
        remaining lever is room to answer AFTER reasoning. Without this the
        corrective turn repeated the very ceiling that starved the attempt,
        which is what the docs already claimed it did not.

        Applies to corrective purposes only, so an experiment's per-decision
        budget is not inflated: the correction is a separately metered call and
        its effective ceiling is recorded alongside the requested one.
        """

        if (request.purpose in CORRECTIVE_PURPOSES
                and self._corrective_max_tokens is not None):
            return int(self._corrective_max_tokens)
        return int(request.max_tokens)

    def _check_thinking_budget(self, max_tokens: int) -> None:
        """Refuse invalid or under-reserved pairings before the wire.

        ``thinking.budget_tokens`` must be strictly less than ``max_tokens``.
        A request violating that is rejected by the provider, so a run
        configured that way fails identically on every single call; raising
        here names both numbers once, at the moment the body is built, instead
        of arriving as a remote 400 mid-run.

        The configured reserve also makes an experiment's intended split
        explicit and catches a 1024/2048 pairing at startup. It is
        deliberately not described as a provider guarantee: the budget is a
        target rather than a cap, so a request that passes can still be billed
        the full ``max_tokens`` with no text returned. The recovery path exists
        because it can.

        The provider's other documented constraint — a 1024-token minimum on
        first-party Claude models — is left to the provider. This client exists
        to speak to *compatible* endpoints whose model-specific minima are
        theirs to state, and refusing locally a budget that a live gateway
        accepts would be the same class of error as promising headroom that
        cannot be promised.
        """

        minimum_max_tokens = self._thinking_budget_tokens + self._output_reserve_tokens
        if self._thinking_budget_tokens >= max_tokens:
            raise ProviderConfigurationError(
                "thinking.budget_tokens must be smaller than max_tokens: "
                f"budget_tokens={self._thinking_budget_tokens}, "
                f"max_tokens={max_tokens}. Lower the budget or raise "
                "max_tokens. This only makes the request valid: budget_tokens "
                "is a target, not a cap, so it holds nothing back for the "
                "response text."
            )
        if max_tokens < minimum_max_tokens:
            remaining = max_tokens - self._thinking_budget_tokens
            raise ProviderConfigurationError(
                "Extended thinking leaves too little configured headroom for "
                "the response: "
                f"max_tokens={max_tokens} minus thinking.budget_tokens="
                f"{self._thinking_budget_tokens} leaves {remaining}, below "
                f"output_reserve_tokens={self._output_reserve_tokens}. Raise "
                f"max_tokens to at least {minimum_max_tokens}, lower the "
                "thinking budget, or lower the reserve. The reserve is a "
                "startup configuration guard, not a cap on provider thinking."
            )

    def _build_body(self, request: ModelRequest) -> dict[str, Any]:
        system_parts: list[str] = []
        messages: list[dict[str, Any]] = []
        for message in request.messages:
            role = str(message.get("role", "user"))
            content = str(message.get("content", ""))
            if role == "system":
                system_parts.append(content)
            elif role == "tool":
                # Provider-neutral tool-result turn -> a tool_result block in a
                # user message. Consecutive tool turns fold into one user turn:
                # the Messages API wants strictly alternating roles and allows
                # several tool_result blocks per user message.
                block = {
                    "type": "tool_result",
                    "tool_use_id": str(message.get("tool_call_id", "")),
                    "content": content,
                }
                if (
                    messages
                    and messages[-1]["role"] == "user"
                    and isinstance(messages[-1]["content"], list)
                ):
                    messages[-1]["content"].append(block)
                else:
                    messages.append({"role": "user", "content": [block]})
            elif role == "assistant" and message.get("raw_content"):
                # VERBATIM REPLAY. The provider returned these blocks and
                # requires them back unmodified — extended thinking signs
                # them, and a rebuilt turn drops the signature and loses
                # reasoning continuity. Nothing here inspects, filters,
                # reorders or re-serializes: the blocks go out as they came
                # in. Reconstruction below stays the path for every turn that
                # carries no raw content, so non-replay bodies are unchanged.
                messages.append(
                    {
                        "role": "assistant",
                        "content": [
                            dict(block)
                            for block in message["raw_content"]  # type: ignore[index]
                            if isinstance(block, Mapping)
                        ],
                    }
                )
            elif role == "assistant" and message.get("tool_calls"):
                blocks: list[dict[str, Any]] = []
                if content:
                    blocks.append({"type": "text", "text": content})
                for call in message.get("tool_calls", ()):  # type: ignore[union-attr]
                    call = dict(call)
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": str(call.get("id", "")),
                            "name": str(call.get("name", "")),
                            "input": dict(call.get("arguments", {}) or {}),
                        }
                    )
                messages.append({"role": "assistant", "content": blocks})
            else:
                messages.append({"role": role, "content": content})
        if not messages:
            messages.append({"role": "user", "content": ""})
        body: dict[str, Any] = {
            "model": self._model,
            "max_tokens": self.effective_max_tokens(request),
            "temperature": float(request.temperature),
            "messages": messages,
        }
        if request.tools:
            body["tools"] = [tool.to_dict() for tool in request.tools]
            if request.tool_choice == "auto":
                body["tool_choice"] = {"type": "auto"}
            elif request.tool_choice == "required":
                body["tool_choice"] = {"type": "any"}
            else:
                body["tool_choice"] = {"type": "tool", "name": str(request.tool_choice)}
        if system_parts:
            body["system"] = "\n\n".join(system_parts)
        mode = self._thinking_mode(str(request.purpose))
        if mode is not None:
            body["thinking"] = {"type": mode}
            if mode == "enabled":
                # Validate against the ceiling THIS call will use: a
                # corrective turn may carry a different one.
                self._check_thinking_budget(self.effective_max_tokens(request))
                body["thinking"]["budget_tokens"] = self._thinking_budget_tokens
                # Anthropic-style extended thinking requires temperature 1.
                body["temperature"] = 1.0
        return body

    def complete(self, request: ModelRequest) -> ModelResponse:
        """Perform exactly one provider HTTP request; never retries internally."""

        body = self._build_body(request)
        payload = json.dumps(body).encode("utf-8")
        http_request = urllib.request.Request(
            self._url,
            data=payload,
            method="POST",
            headers={
                "content-type": "application/json",
                "anthropic-version": "2023-06-01",
                "authorization": f"Bearer {self._token}",
                "x-api-key": self._token,
            },
        )
        start = perf_counter()
        try:
            with urllib.request.urlopen(http_request, timeout=self._timeout_s) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            raise ProviderRequestError(
                _sanitize_error_detail(
                    f"HTTP {exc.code} from {_safe_url(self._url)}: {detail}", (self._token,)
                ),
                category=_classify_http_error(exc.code, detail),
                status_code=exc.code,
            ) from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ProviderRequestError(
                _sanitize_error_detail(
                    f"Transport error for {_safe_url(self._url)}: {exc}", (self._token,)
                ),
                category="transport",
            ) from None
        except (ValueError, RecursionError) as exc:
            raise ProviderRequestError(
                _sanitize_error_detail(
                    f"Non-JSON response from {_safe_url(self._url)}: {exc}", (self._token,)
                ),
                category="bad_response",
            ) from None

        if not isinstance(data, Mapping):
            raise ProviderRequestError(
                _sanitize_error_detail(
                    f"Non-object JSON response from {_safe_url(self._url)}", (self._token,)
                ),
                category="bad_response",
            )
        latency = perf_counter() - start
        content = data.get("content", [])
        if not isinstance(content, list):
            content = []
        text = "".join(
            str(block.get("text", ""))
            for block in content
            if isinstance(block, Mapping) and block.get("type") == "text"
        )
        reasoning_parts: list[str] = []
        reasoning_blocks = 0
        for block in content:
            if not isinstance(block, Mapping):
                continue
            if block.get("type") not in {"thinking", "reasoning", "analysis"}:
                continue
            reasoning_blocks += 1
            for key in ("thinking", "reasoning", "reasoning_content", "text"):
                value = block.get(key)
                if isinstance(value, str) and value:
                    reasoning_parts.append(value)
                    break
        top_level_reasoning = data.get("reasoning_content")
        if isinstance(top_level_reasoning, str) and top_level_reasoning:
            reasoning_parts.append(top_level_reasoning)
        reasoning = "\n".join(reasoning_parts)
        usage = data.get("usage", {}) if isinstance(data.get("usage"), Mapping) else {}
        stop_reason = data.get("stop_reason")
        tool_calls = _read_tool_calls(content, request, stop_reason)
        # The provider's blocks, captured verbatim BEFORE any normalization,
        # so a later turn can replay them unmodified. Extended thinking signs
        # its blocks and requires the signature back; `reasoning` above is the
        # readable projection, this is the wire object. Deep-copied into
        # immutable-by-convention dicts so a caller cannot mutate the replay
        # buffer by editing what it was handed.
        raw_content = tuple(
            dict(block) for block in content if isinstance(block, Mapping)
        )
        return ModelResponse(
            text=text,
            tool_calls=tool_calls,
            reasoning=reasoning,
            raw_content=raw_content,
            usage=TokenUsage(
                prompt=int(usage.get("input_tokens", 0) or 0),
                completion=int(usage.get("output_tokens", 0) or 0),
                # The only quantitative handle on reasoning there is. It cannot
                # be constrained from the request, so it is measured after the
                # fact -- and an endpoint that does not report it leaves None,
                # never 0: "did not say" is not "did not think".
                thinking=_reported_int(
                    usage.get("output_tokens_details"), "thinking_tokens"
                ),
            ),
            latency_s=latency,
            # Normalized for control flow; the raw string stays below for
            # audit. This is the detection half of the pair: reaching the
            # ceiling cannot be prevented from here, so a caller has to be able
            # to recognize it afterwards without knowing which provider it was
            # talking to. A payload without a stop_reason says nothing either
            # way, so the signal is None (unknown) rather than False.
            truncated=None if stop_reason is None else stop_reason == "max_tokens",
            provider_meta={
                "provider": "anthropic-compatible",
                "model": data.get("model", self._model),
                "stop_reason": stop_reason,
                "response_id": data.get("id"),
                "thinking_requested": self._thinking,
                # Kept for existing readers: the control this call was SENT
                # with (identical to thinking_sent below). It is not a
                # provider-confirmed effective state; see thinking_observed.
                "thinking_effective": (body.get("thinking") or {}).get("type"),
                **_thinking_record(
                    body, reasoning_blocks=reasoning_blocks,
                    reasoning_chars=len(reasoning),
                    thinking_tokens=_reported_int(
                        usage.get("output_tokens_details"), "thinking_tokens")),
                # What this call was actually sent with, which is not always
                # what was asked for: extended thinking requires temperature 1,
                # so a run configured at 0.0 was in fact sampled at 1.0 and the
                # record said 0.0. The override is correct; its invisibility
                # was the defect. Both values are kept so either can be read.
                "temperature_requested": float(request.temperature),
                "temperature_effective": float(body["temperature"]),
                **self._response_metadata(request, body, data),
                "reasoning_blocks": reasoning_blocks,
                "reasoning_chars": len(reasoning),
                **_tool_call_counts(tool_calls),
                # The exact tool list this request carried, as a content hash
                # comparable with the task's tool_schema_sha256.
                **({"tools_sent": tool_projection_receipt(
                    "anthropic-messages", body["tools"])} if body.get("tools") else {}),
            },
        )

    def describe(self) -> Mapping[str, Any]:
        return {
            "provider": "anthropic-compatible",
            "base_url": _safe_url(self._base_url),
            "model": self._model,
            "timeout_s": self._timeout_s,
            "thinking": self._thinking,
            "reasoning_capability": self._reasoning_capability,
            "corrective_max_tokens": self._corrective_max_tokens,
            "thinking_budget_tokens": (
                self._thinking_budget_tokens if self._thinking == "enabled" else None
            ),
            "thinking_purposes": (
                sorted(self._thinking_purposes) if self._thinking == "enabled" else None
            ),
            "output_reserve_tokens": (
                self._output_reserve_tokens if self._thinking == "enabled" else None
            ),
            # DECLARED capability, so a caller can preflight instead of
            # discovering mid-episode that its tool calls went nowhere. A
            # text-compatible client is not automatically a native-tool
            # client; this adapter maps both directions of the Messages
            # tool-use protocol.
            "native_tool_calls": True,
            "requests_per_complete": 1,
        }
