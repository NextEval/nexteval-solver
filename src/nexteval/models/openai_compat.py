"""OpenAI-compatible chat-completions client over the standard library.

Targets any endpoint that speaks the OpenAI ``/chat/completions`` protocol —
DeepSeek's native API (``https://api.deepseek.com``), other hosted
OpenAI-compatible gateways, and self-hosted gateways — configured through:

- ``NEXTEVAL_OPENAI_BASE_URL`` (``OPENAI_BASE_URL`` accepted as a fallback)
- ``NEXTEVAL_OPENAI_MODEL``    (``OPENAI_MODEL`` accepted as a fallback)
- ``NEXTEVAL_OPENAI_API_KEY``  (``OPENAI_API_KEY`` accepted as a fallback)

Provider-specific request extensions (DeepSeek's ``thinking`` switch, other
gateways' deep-thinking toggles) go through the ``extra_body`` constructor argument;
NextEval defines no environment variable for them because a JSON-in-env
setting is exactly the kind of configuration that silently drifts.

The same wire guarantees as :class:`AnthropicCompatClient`: one ``complete()``
call performs **exactly one HTTP POST**, there are no internal retries, and
the token is held privately and never appears in ``describe()``, ``repr``,
logs, traces, or exceptions. Reasoning returned in the OpenAI-style
``reasoning_content`` field (DeepSeek and similar gateways) is preserved verbatim on
``ModelResponse.reasoning``, ``finish_reason == "length"`` is reported as
``ModelResponse.truncated``, and
``usage.completion_tokens_details.reasoning_tokens`` as
``TokenUsage.thinking`` — so a policy or a metrics script never has to know
which provider-specific key it is reading.

``AzureOpenAICompatClient`` is a separate adapter for Azure OpenAI's REST
contract. It sends ``api-key`` authentication, selects a deployment in the URL,
and requires an explicit ``api-version``; it must not be treated as a regular
Bearer-authenticated OpenAI-compatible endpoint.
"""
from __future__ import annotations

import json
import os
import urllib.parse
import urllib.error
import urllib.request
from time import perf_counter
from typing import Any, Mapping

from nexteval.agent.contracts import (
    ModelRequest,
    ModelResponse,
    ModelToolCall,
    TokenUsage,
    provider_unparsed_arguments,
)
from nexteval.agent.tool_export import tool_projection_receipt

from .anthropic_compat import (
    CORRECTIVE_PURPOSES,
    REASONING_CAPABILITIES,
    ProviderConfigurationError,
    ProviderRequestError,
    _classify_http_error,
    _reported_int,
    _safe_url,
    _sanitize_error_detail,
    _thinking_record,
    _tool_call_counts,
)

_ENV_BASE_URL = "NEXTEVAL_OPENAI_BASE_URL"
_ENV_BASE_URL_FALLBACK = "OPENAI_BASE_URL"
_ENV_MODEL = "NEXTEVAL_OPENAI_MODEL"
_ENV_MODEL_FALLBACK = "OPENAI_MODEL"
_ENV_API_KEY = "NEXTEVAL_OPENAI_API_KEY"
_ENV_API_KEY_FALLBACK = "OPENAI_API_KEY"


#: The only completion-ceiling field names this client will put on the wire.
#: An arbitrary string here is not a flexibility -- ``max_tokens_field="model"``
#: built a body whose ``model`` value was the integer 2048, replacing the model
#: id with a token count. A typo like ``max_token`` would silently send no
#: ceiling at all.
MAX_TOKENS_FIELDS = ("max_tokens", "max_completion_tokens")


def _positive_or_none(value: int | None, name: str) -> int | None:
    """A token ceiling is a positive int or absent. Zero is a configuration bug."""

    if value is None:
        return None
    number = int(value)
    if number < 1:
        raise ProviderConfigurationError(
            f"{name} must be a positive number of tokens, got {value!r}")
    return number


def _parse_tool_calls(
    raw: Any,
    *,
    finish_reason: Any = None,
    declared: Mapping[str, Any] | None = None,
) -> tuple[tuple[ModelToolCall, ...], int]:
    """``choices[0].message.tool_calls`` -> provider-neutral calls.

    Returns the calls and how many had unusable ``arguments``. OpenAI sends
    arguments as a JSON string; some gateways send an object, so both are
    accepted. Malformed JSON yields an empty-argument call marked with
    ``arguments_error`` rather than an exception -- the runner turns it into a
    structured error costing no evaluation -- and the count is traced so it is
    not mistaken for a model sending no parameters.

    With ``finish_reason == "length"`` the output ended during the reply, so
    the LAST call is dispatchable only when its completeness is provable: its
    arguments arrived as the JSON *string* the model generated and that string
    parsed, in full, as one object (a cut-off serialization cannot). An
    unreadable string is reported as ``"truncated"``. Arguments a gateway
    already decoded into an object carry no serialized text to check -- a
    coercing gateway may have repaired a fragment, and ``{}`` looks exactly like
    a cut-off call -- so that last call is also ``"truncated"`` and the runner
    recovers by asking again with more room. Calls before the last one were
    closed before the next began and keep their normal handling, whatever
    their representation. ``declared`` maps tool names to their
    declared parameter names, so a gateway's ``{"raw_arguments": ...}``
    wrapper is not mistaken for a parameter a tool never declared.
    """

    if not isinstance(raw, list):
        return (), 0
    entries = [entry for entry in raw if isinstance(entry, Mapping)]
    calls: list[ModelToolCall] = []
    unparsed = 0
    for position, entry in enumerate(entries):
        function = entry.get("function")
        function = function if isinstance(function, Mapping) else {}
        name = str(function.get("name", ""))
        arguments, error = _decode_arguments(function)
        kind = None if error is None else "unreadable"
        if error is None and provider_unparsed_arguments(
            arguments, None if declared is None else declared.get(name)
        ):
            arguments = {}
            kind = "provider_unparsed"
            error = ("the provider could not parse this tool call's arguments as a "
                     "JSON object and forwarded the raw text instead")
        last_of_cut_reply = finish_reason == "length" and position == len(entries) - 1
        if last_of_cut_reply and error is None and _argument_source(function) == "mapping":
            arguments = {}
            error = ("its arguments arrived as an already-decoded object, whose "
                     "completeness cannot be verified")
        if error is not None and last_of_cut_reply:
            kind = "truncated"
            error = ("the reply reached its output limit (finish_reason length) while "
                     f"this tool call was being written: {error}")
        if error is not None:
            unparsed += 1
        calls.append(
            ModelToolCall(
                id=str(entry.get("id", "")),
                name=name,
                arguments=arguments,
                arguments_error=error,
                arguments_error_kind=kind,
            )
        )
    return tuple(calls), unparsed


def _argument_source(function: Mapping[str, Any]) -> str:
    """How a call's arguments arrived: the model's JSON text or a decoded object."""

    raw = function.get("arguments")
    if isinstance(raw, str):
        return "json_string"
    if isinstance(raw, Mapping):
        return "mapping"
    return "missing" if "arguments" not in function else "other"


def _argument_source_counts(raw: Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    for entry in raw if isinstance(raw, list) else ():
        if isinstance(entry, Mapping):
            function = entry.get("function")
            source = _argument_source(function if isinstance(function, Mapping) else {})
            counts[source] = counts.get(source, 0) + 1
    return dict(sorted(counts.items()))


def _decode_arguments(function: Mapping[str, Any]) -> tuple[dict[str, Any], str | None]:
    """Wire arguments -> a mapping, or a reason they could not be read.

    Never guesses. An unreadable argument object must not become ``{}``:
    most tools default every parameter, so ``{}`` is a *valid* call that
    would spend the objective budget on parameters the model never chose.

    A blank or whitespace string is unreadable like any other: it is not a
    JSON object, treating it as one would assert an undocumented protocol
    equivalence, and it is also what a truncated completion produces. Only an
    explicit empty object is an empty argument list.
    """

    if "arguments" not in function:
        return {}, "the tool call carried no 'arguments' field"
    raw = function["arguments"]
    if isinstance(raw, Mapping):
        return dict(raw), None
    if raw is None:
        return {}, "the tool call's 'arguments' was null"
    if not isinstance(raw, str):
        return {}, f"the tool call's 'arguments' was a {type(raw).__name__}, not an object"
    if not raw.strip():
        return {}, (
            "the tool call's 'arguments' was blank, which is not a JSON "
            "object; send {} for a call that takes no arguments"
        )
    try:
        decoded = json.loads(raw)
    except json.JSONDecodeError as exc:
        return {}, f"the tool call's 'arguments' was not valid JSON: {exc.msg}"
    if not isinstance(decoded, Mapping):
        return {}, (
            "the tool call's 'arguments' decoded to a "
            f"{type(decoded).__name__}, not an object"
        )
    return dict(decoded), None


def _chat_completions_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return base + "/chat/completions"


class OpenAICompatClient:
    """Chat-completions client with strict single-request semantics."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 120.0,
        extra_body: Mapping[str, Any] | None = None,
        reasoning_capability: str = "unknown",
        corrective_max_tokens: int | None = None,
        output_reserve_tokens: int | None = None,
        corrective_extra_body: Mapping[str, Any] | None = None,
        max_tokens_field: str = "max_tokens",
    ) -> None:
        self._base_url = (
            base_url
            or os.environ.get(_ENV_BASE_URL)
            or os.environ.get(_ENV_BASE_URL_FALLBACK, "")
        )
        self._model = (
            model
            or os.environ.get(_ENV_MODEL)
            or os.environ.get(_ENV_MODEL_FALLBACK, "")
        )
        token = (
            api_key
            or os.environ.get(_ENV_API_KEY)
            or os.environ.get(_ENV_API_KEY_FALLBACK)
        )
        missing = []
        if not self._base_url:
            missing.append(f"{_ENV_BASE_URL} (or {_ENV_BASE_URL_FALLBACK})")
        if not self._model:
            missing.append(f"{_ENV_MODEL} (or {_ENV_MODEL_FALLBACK})")
        if not token:
            missing.append(f"{_ENV_API_KEY} (or {_ENV_API_KEY_FALLBACK})")
        if missing:
            raise ProviderConfigurationError(
                "Missing provider configuration: " + ", ".join(missing)
            )
        self._token = token
        self._url = _chat_completions_url(self._base_url)
        self._timeout_s = timeout_s
        self._provider_name = "openai-compatible"
        if reasoning_capability not in REASONING_CAPABILITIES:
            raise ProviderConfigurationError(
                "Unknown reasoning_capability %r. This is a declared provider "
                "capability, not a guess: choose one of %s."
                % (reasoning_capability, ", ".join(REASONING_CAPABILITIES))
            )
        self._reasoning_capability = reasoning_capability
        if max_tokens_field not in MAX_TOKENS_FIELDS:
            raise ProviderConfigurationError(
                "Unsupported max_tokens_field %r; choose one of %s. Most "
                "OpenAI-compatible endpoints use 'max_tokens'; OpenAI's "
                "own reasoning models use 'max_completion_tokens'."
                % (max_tokens_field, ", ".join(MAX_TOKENS_FIELDS))
            )
        self._max_tokens_field = max_tokens_field
        self._corrective_max_tokens = _positive_or_none(
            corrective_max_tokens, "corrective_max_tokens")
        self._output_reserve_tokens = _positive_or_none(
            output_reserve_tokens, "output_reserve_tokens")

        # Startup refusal. A declared mandatory-thinking endpoint whose
        # corrective ceiling cannot even hold the reserve is misconfigured
        # before any call is made, and failing here costs nothing.
        if (self._reasoning_capability == "mandatory"
                and self._output_reserve_tokens is not None
                and self._corrective_max_tokens is not None
                and self._corrective_max_tokens < self._output_reserve_tokens):
            raise ProviderConfigurationError(
                "Reasoning cannot be disabled on this endpoint and the "
                "corrective ceiling is below the reserve: "
                f"corrective_max_tokens={self._corrective_max_tokens} < "
                f"output_reserve_tokens={self._output_reserve_tokens}. Raise "
                "the corrective ceiling or lower the reserve. This is a "
                "startup configuration check only -- a finite reserve does "
                "not make provider reasoning stop, it only refuses a request "
                "that has no room to answer even in principle."
            )

        self._extra_body = dict(extra_body) if extra_body else {}
        self._corrective_extra_body = (
            dict(corrective_extra_body) if corrective_extra_body else {})
        # `tools`/`tool_choice` are reserved for the same reason as `messages`:
        # the kernel offers the tool set, and an extra_body copy would decide
        # what the model may call while the run recorded the kernel's set.
        reserved_fields = ("model", "messages", "max_tokens", "temperature",
                           "tools", "tool_choice", self._max_tokens_field)
        for body_name, body in (("extra_body", self._extra_body),
                                ("corrective_extra_body", self._corrective_extra_body)):
            for reserved in reserved_fields:
                if reserved in body:
                    raise ProviderConfigurationError(
                        f"{body_name} must not override the reserved field "
                        f"{reserved!r}"
                    )

    def __repr__(self) -> str:  # Keep the token out of accidental logging.
        return f"OpenAICompatClient(model={self._model!r})"

    @staticmethod
    def _wire_tool_calls(message: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Assistant tool calls in OpenAI's shape.

        The one asymmetry with the Anthropic protocol: OpenAI carries the
        arguments as a JSON **string**, not an object. Sending the object
        makes the endpoint reject the turn, so a replayed call history has to
        be re-encoded rather than passed through.
        """

        wire: list[dict[str, Any]] = []
        for call in message.get("tool_calls", ()) or ():
            call = dict(call)
            arguments = dict(call.get("arguments", {}) or {})
            wire.append(
                {
                    "id": str(call.get("id", "")),
                    "type": "function",
                    "function": {
                        "name": str(call.get("name", "")),
                        "arguments": json.dumps(arguments, ensure_ascii=False),
                    },
                }
            )
        return wire

    def _build_body(self, request: ModelRequest) -> dict[str, Any]:
        messages: list[dict[str, Any]] = []
        for message in request.messages:
            role = str(message.get("role", "user"))
            raw_content = message.get("content", "")
            content = "" if raw_content is None else str(raw_content)
            if role == "tool":
                # Provider-neutral tool-result turn -> OpenAI's dedicated
                # `tool` role, matched to its call by tool_call_id. Without
                # this the result was flattened to an ordinary message with
                # the id dropped, so the model never learned which call the
                # result answered.
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(message.get("tool_call_id", "")),
                        "content": content,
                    }
                )
            elif role == "assistant" and message.get("tool_calls"):
                # The assistant turn that MADE the calls has to be replayed
                # with them: an endpoint that receives a tool result whose
                # preceding assistant turn carries no matching id rejects the
                # conversation. `content` is null rather than "" when the
                # reply was tool calls only, which is what the API expects.
                messages.append(
                    {
                        "role": "assistant",
                        "content": content or None,
                        "tool_calls": self._wire_tool_calls(message),
                    }
                )
            else:
                messages.append({"role": role, "content": content})
        if not messages:
            messages.append({"role": "user", "content": ""})
        corrective = request.purpose in CORRECTIVE_PURPOSES
        ceiling = self.effective_max_tokens(request)

        # The reserve is checked against the ceiling this call will actually
        # use. A request that cannot hold the reserve is refused rather than
        # sent: it has no room to answer even before the model reasons.
        if (self._output_reserve_tokens is not None
                and ceiling < self._output_reserve_tokens):
            raise ProviderConfigurationError(
                "Completion ceiling leaves no room for the answer: "
                f"max_tokens={ceiling} is below output_reserve_tokens="
                f"{self._output_reserve_tokens} for purpose "
                f"{request.purpose!r}. Raise the ceiling (or "
                "corrective_max_tokens) or lower the reserve. This is a "
                "configuration check only -- it does not make provider "
                "reasoning stop."
            )

        body: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            self._max_tokens_field: ceiling,
            "temperature": float(request.temperature),
        }
        body.update(self._extra_body)

        # Offered AFTER extra_body so the kernel's tool set can never be
        # replaced by a configured one; `tools`/`tool_choice` are also
        # reserved at construction, so a caller is told rather than silently
        # overridden.
        if request.tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": dict(tool.input_schema),
                    },
                }
                for tool in request.tools
            ]
            if request.tool_choice in ("auto", "required"):
                body["tool_choice"] = request.tool_choice
            else:
                body["tool_choice"] = {
                    "type": "function",
                    "function": {"name": str(request.tool_choice)},
                }

        if corrective:
            # A corrective turn follows a reply that already failed, usually by
            # being cut off. It must not fail the same way.
            if self._reasoning_capability == "controllable" and "thinking" in body:
                # Only neutralize a control the caller actually configured;
                # inventing the field for an endpoint that never saw it would
                # be a different request than the caller asked for.
                body["thinking"] = {"type": "disabled"}
            # For "mandatory" and "unknown" the thinking control is left
            # exactly as configured. Sending a disable directive to an
            # endpoint that refuses it would either be rejected or ignored,
            # and would let the run record claim thinking was off when it was
            # not. The corrective ceiling is the only lever that remains.
            body.update(self._corrective_extra_body)
        return body

    def _reasoning_metadata(self, request: ModelRequest) -> dict[str, Any]:
        """Normalized per-call reasoning fields, identical in both adapters.

        The docs promise these on every call from either adapter, so they are
        built in one shape rather than assembled twice. Counts and names only:
        nothing here can carry reasoning text or a credential.
        """

        return {
            "purpose": str(request.purpose),
            "reasoning_capability": self._reasoning_capability,
            "max_tokens_requested": int(request.max_tokens),
            "max_tokens_effective": self.effective_max_tokens(request),
        }

    def _response_metadata(self, request, body, data) -> dict[str, Any]:
        """Provider metadata for one response. Split out so it is testable."""

        meta = dict(self._reasoning_metadata(request))
        meta["max_tokens_field"] = self._max_tokens_field
        return meta

    def effective_max_tokens(self, request: ModelRequest) -> int:
        """The ceiling this request will actually be sent with.

        Public so a caller can record what a retry really cost instead of
        assuming it matched the attempt. Every corrective call is a separately
        metered model call, and its effective parameters are traced.
        """

        if (request.purpose in CORRECTIVE_PURPOSES
                and self._corrective_max_tokens is not None):
            return int(self._corrective_max_tokens)
        return int(request.max_tokens)

    def _request_headers(self) -> dict[str, str]:
        """Return the authentication headers for the configured wire protocol."""

        return {
            "content-type": "application/json",
            "authorization": f"Bearer {self._token}",
        }

    def complete(self, request: ModelRequest) -> ModelResponse:
        """Perform exactly one provider HTTP request; never retries internally."""

        body = self._build_body(request)
        payload = json.dumps(body).encode("utf-8")
        http_request = urllib.request.Request(
            self._url,
            data=payload,
            method="POST",
            headers=self._request_headers(),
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
        choices = data.get("choices", [])
        message: Mapping[str, Any] = {}
        finish_reason = None
        if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
            finish_reason = choices[0].get("finish_reason")
            candidate = choices[0].get("message")
            if isinstance(candidate, Mapping):
                message = candidate
        text = message.get("content")
        reasoning = message.get("reasoning_content")
        tool_calls, unparsed_arguments = _parse_tool_calls(
            message.get("tool_calls"),
            finish_reason=finish_reason,
            declared={
                spec.name: tuple((spec.input_schema or {}).get("properties", {}) or ())
                for spec in (request.tools or ())
            },
        )
        usage = data.get("usage", {}) if isinstance(data.get("usage"), Mapping) else {}
        return ModelResponse(
            text=text if isinstance(text, str) else "",
            tool_calls=tool_calls,
            reasoning=reasoning if isinstance(reasoning, str) else "",
            usage=TokenUsage(
                prompt=int(usage.get("prompt_tokens", 0) or 0),
                completion=int(usage.get("completion_tokens", 0) or 0),
                # This protocol's spelling of the same quantity, onto the same
                # normalized field, so "how much of this spend was reasoning"
                # is answerable without knowing which adapter ran.
                thinking=_reported_int(
                    usage.get("completion_tokens_details"), "reasoning_tokens"
                ),
            ),
            latency_s=latency,
            # Same normalized signal the Anthropic adapter reports, from this
            # protocol's own spelling of it; the raw string stays below. A
            # payload without a finish_reason says nothing either way, so the
            # signal is None (unknown) rather than False.
            truncated=None if finish_reason is None else finish_reason == "length",
            provider_meta={
                "provider": self._provider_name,
                "model": data.get("model", self._model),
                "finish_reason": finish_reason,
                "response_id": data.get("id"),
                # Recorded for the same reason as in the Anthropic adapter, so
                # that "what temperature did this call run at" is answerable
                # from the trace without knowing which adapter produced it.
                # This client sends the request's temperature unchanged --
                # extra_body may not override it -- so the two always agree.
                "temperature_requested": float(request.temperature),
                "temperature_effective": float(body["temperature"]),
                "reasoning_chars": len(reasoning) if isinstance(reasoning, str) else 0,
                # The thinking control this request carried (through
                # extra_body or a corrective override) versus what came back.
                **_thinking_record(
                    body, reasoning_blocks=0,
                    reasoning_chars=len(reasoning) if isinstance(reasoning, str) else 0,
                    thinking_tokens=_reported_int(
                        usage.get("completion_tokens_details"), "reasoning_tokens")),
                # How many calls arrived and how many carried argument JSON
                # this client could not parse. A malformed-arguments call
                # becomes an empty-argument call, which the kernel rejects
                # with a structured error costing no evaluation -- but the
                # cause belongs in the trace rather than looking like the
                # model sending no parameters.
                "tool_call_arguments_unparsed": unparsed_arguments,
                # Provenance of the argument representation: only a JSON
                # string can prove a length-limited last call complete.
                "tool_call_argument_sources": _argument_source_counts(
                    message.get("tool_calls")),
                **_tool_call_counts(tool_calls),
                **({"tools_sent": tool_projection_receipt(
                    "openai-functions", body["tools"])} if body.get("tools") else {}),
                # Which call this was and what it was actually sent with. A
                # corrective turn may carry a different ceiling than the
                # attempt, so "the request ceiling" is no longer a single
                # number per run and the trace has to say which one applied.
                # Lengths and counts only -- never the reasoning text.
                **self._response_metadata(request, body, data),
            },
        )

    def describe(self) -> Mapping[str, Any]:
        return {
            "provider": self._provider_name,
            "base_url": _safe_url(self._base_url),
            "model": self._model,
            "timeout_s": self._timeout_s,
            "extra_body_keys": sorted(self._extra_body),
            "corrective_extra_body_keys": sorted(self._corrective_extra_body),
            # Declared, never sniffed. Part of the frozen configuration: two
            # runs whose endpoints differ here are not the same condition.
            "reasoning_capability": self._reasoning_capability,
            "corrective_max_tokens": self._corrective_max_tokens,
            "output_reserve_tokens": self._output_reserve_tokens,
            "max_tokens_field": self._max_tokens_field,
            # DECLARED capability, so a caller can preflight instead of
            # discovering mid-episode that its tool calls went nowhere. A
            # text-compatible client is not automatically a native-tool
            # client; this adapter maps both directions of the OpenAI
            # function-calling protocol.
            "native_tool_calls": True,
            "requests_per_complete": 1,
        }


def _azure_chat_completions_url(
    endpoint: str, deployment: str, api_version: str
) -> str:
    """Build the Azure deployment URL without guessing an API version."""

    parsed_endpoint = urllib.parse.urlsplit(endpoint.rstrip("/"))
    path = parsed_endpoint.path.rstrip("/")
    if path.endswith("/chat/completions"):
        path = path
    elif "/openai/deployments/" in path:
        path = path + "/chat/completions"
    else:
        path = (
            f"{path}/openai/deployments/"
            f"{urllib.parse.quote(deployment, safe='')}/chat/completions"
        )
    query = dict(
        urllib.parse.parse_qsl(parsed_endpoint.query, keep_blank_values=True)
    )
    query["api-version"] = api_version
    return urllib.parse.urlunsplit(
        parsed_endpoint._replace(path=path, query=urllib.parse.urlencode(query))
    )


class AzureOpenAICompatClient(OpenAICompatClient):
    """Azure OpenAI chat-completions client using the Azure REST contract.

    This is intentionally separate from :class:`OpenAICompatClient`: Azure
    authenticates with ``api-key`` rather than ``Authorization: Bearer`` and
    addresses a deployment in the URL rather than selecting it only in the
    JSON body. Credentials are read from ``AZURE_OPENAI_API_KEY`` by default;
    the endpoint, deployment, and API version are read from the corresponding
    ``AZURE_OPENAI_*`` variables when omitted.
    """

    def __init__(
        self,
        *,
        endpoint: str | None = None,
        deployment: str | None = None,
        api_version: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 120.0,
        extra_body: Mapping[str, Any] | None = None,
        reasoning_capability: str = "unknown",
        corrective_max_tokens: int | None = None,
        output_reserve_tokens: int | None = None,
        corrective_extra_body: Mapping[str, Any] | None = None,
        max_tokens_field: str = "max_tokens",
    ) -> None:
        endpoint = endpoint or os.environ.get("AZURE_OPENAI_ENDPOINT", "")
        deployment = deployment or os.environ.get("AZURE_OPENAI_DEPLOYMENT", "")
        deployment = deployment or os.environ.get("AZURE_OPENAI_MODEL", "")
        api_version = api_version or os.environ.get("AZURE_OPENAI_API_VERSION", "")
        token = api_key or os.environ.get("AZURE_OPENAI_API_KEY", "")
        missing = []
        if not endpoint:
            missing.append("AZURE_OPENAI_ENDPOINT")
        if not deployment:
            missing.append("AZURE_OPENAI_DEPLOYMENT")
        if not api_version:
            missing.append("AZURE_OPENAI_API_VERSION")
        if not token:
            missing.append("AZURE_OPENAI_API_KEY")
        if missing:
            raise ProviderConfigurationError(
                "Missing Azure OpenAI configuration: " + ", ".join(missing)
            )
        super().__init__(
            base_url=endpoint,
            model=deployment,
            api_key=token,
            timeout_s=timeout_s,
            extra_body=extra_body,
            reasoning_capability=reasoning_capability,
            corrective_max_tokens=corrective_max_tokens,
            output_reserve_tokens=output_reserve_tokens,
            corrective_extra_body=corrective_extra_body,
            max_tokens_field=max_tokens_field,
        )
        self._provider_name = "azure-openai"
        self._deployment = deployment
        self._api_version = api_version
        self._url = _azure_chat_completions_url(endpoint, deployment, api_version)

    def _build_body(self, request: ModelRequest) -> dict[str, Any]:
        body = super()._build_body(request)
        # Azure selects the model by deployment path. Omitting this field keeps
        # the request valid for both current and older Azure REST versions.
        body.pop("model", None)
        return body

    def _request_headers(self) -> dict[str, str]:
        return {"content-type": "application/json", "api-key": self._token}

    def describe(self) -> Mapping[str, Any]:
        description = dict(super().describe())
        description.update(
            {
                "provider": "azure-openai",
                "deployment": self._deployment,
                "api_version": self._api_version,
                "auth_scheme": "api-key",
            }
        )
        return description
