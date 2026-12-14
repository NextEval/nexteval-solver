"""Sanitize a model exchange before it is ever written to disk.

Capturing prompts is a debugging affordance, and it is the one trace feature
that can turn a trace file into a disclosure. Three things must never reach
the filesystem, and each is handled here rather than left to the caller:

**Hidden chain-of-thought.** Reasoning a provider emits as a separate,
non-answer channel is dropped, never redacted-in-place, never summarised. A
block whose type is thinking-like is removed entirely and only its presence
and size are recorded. Nothing downstream can reconstruct it.

**Credentials.** Provider tokens have recognisable shapes and are redacted by
anchored patterns. The anchors matter: a bare scan for ``sk-`` matches
``task-agent`` and ``task-instructions`` and would corrupt a
trace, so each pattern requires its full vendor prefix and a realistic
length.

**Objective identity.** The solver never learns which problem it is solving,
so it cannot scan for a name it does not have. The caller supplies
``deny_tokens`` -- the evaluator knows the identity and is the only party that
can. Any match redacts the whole record rather than the token, because a
prompt that mentions the problem is compromised as a whole.

Fingerprint mode records a stable digest and no content at all, which is the
right default when the question is "did the prompt change?" rather than "what
did it say?".
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Iterable, Mapping, Sequence

__all__ = [
    "CREDENTIAL_KEY_NAMES",
    "PROMPT_MODES",
    "argument_shapes",
    "credential_key_paths",
    "is_credential_env_name",
    "is_credential_key",
    "without_credential_keys",
    "REDACTED",
    "fingerprint",
    "redact_credentials",
    "redact_metadata",
    "sanitize_exchange",
    "strip_reasoning",
]

#: ``off`` records nothing, ``fingerprint`` records a digest, ``body`` records
#: sanitized text. ``off`` is the default everywhere.
PROMPT_MODES = ("off", "fingerprint", "body")

REDACTED = "<redacted>"
_IDENTITY_REDACTED = "<redacted: matched a caller-supplied identity token>"

#: Anchored on the full vendor prefix AND a realistic length. A looser
#: pattern matches ordinary words and produces both false alarms and
#: corrupted output.
_CREDENTIALS = (
    re.compile(r"(?<![A-Za-z0-9])sk-ant-[A-Za-z0-9_\-]{16,}"),
    re.compile(r"(?<![A-Za-z0-9])sk-proj-[A-Za-z0-9_\-]{16,}"),
    re.compile(r"(?<![A-Za-z0-9])ark-[A-Za-z0-9]{24,}"),
    re.compile(r"(?<![A-Za-z0-9])ark-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}"
               r"-[0-9a-fA-F]{12}(?:-[A-Za-z0-9]+)?(?![A-Za-z0-9])"),
    re.compile(r"(?<![A-Za-z0-9])gsk_[A-Za-z0-9]{24,}"),
    re.compile(r"(?<![A-Za-z0-9])AKIA[0-9A-Z]{16}(?![0-9A-Z])"),
    # To END OF LINE, not \S+: "Authorization: Bearer abc123" has whitespace
    # inside the value, and stopping at it redacts the word "Bearer" while
    # leaving the token. Over-redacting a line is the safe direction here.
    #
    # Header-shaped labels: never ordinary prose here, so no separator is
    # required and a bare occurrence still takes the line.
    re.compile(r"(?i)(?<![A-Za-z0-9])(authorization|x-api-key|bearer)\b\s*[:=]?\s*[^\r\n]+"),
    # Assignment-shaped labels: an explicit `=` or `:` IS required, so
    # "the secret sauce" and "credentials are read from the environment"
    # stay intact while `SECRET=...` does not.
    #
    # The left anchor is (?<![A-Za-z0-9]) rather than \b, which fails after
    # an underscore and so missed `ANTHROPIC_API_KEY=...` -- the form an
    # environment variable actually has.
    #
    # Vocabulary shared with CREDENTIAL_KEY_NAMES below: both redactors act on
    # the same trace event, so a word worth removing from a dict key is worth
    # removing from an error string. Bare `token` and `key` are deliberately
    # excluded: in free text they match ordinary content like "tokens: 500".
    re.compile(
        r"(?i)(?<![A-Za-z0-9])("
        r"api[_-]?key|auth[_-]?token|access[_-]?token|refresh[_-]?token"
        r"|client[_-]?secret|private[_-]?key|passwords?|credentials?|secret"
        r")\b\s*[:=]\s*[^\r\n]+"
    ),
)

#: Content-block types that carry reasoning rather than the answer. Matched on
#: a substring because providers spell this differently and a new spelling
#: must fail CLOSED -- an unrecognised reasoning block that slipped through as
#: ordinary text is the failure this list exists to prevent.
_REASONING_MARKERS = ("thinking", "reasoning", "redacted_thinking")


#: Field names that carry a credential rather than a setting. ONE list, used
#: by every boundary that decides whether a *name* is secret-bearing:
#: ``engine.metering`` drops these from provider metadata, ``harness`` refuses
#: them in a committed model spec, and the trace manifest removes them before
#: writing. Duplicating the vocabulary is how two boundaries come to disagree.
CREDENTIAL_KEY_NAMES = frozenset(
    {
        "api_key",
        "apikey",
        "auth_token",
        "authtoken",
        "access_token",
        "refresh_token",
        "authorization",
        "bearer",
        "client_secret",
        "private_key",
        "secret",
        "secret_key",
        "password",
        "passwd",
        "credential",
        "credentials",
        "token",
        "key",
        "x-api-key",
    }
)


def is_credential_key(name: Any) -> bool:
    """Whether a mapping key names a credential.

    Normalized on separators so ``api-key``, ``API_KEY`` and ``apiKey`` are
    the same name. Deliberately matches the WHOLE name: ``api_key_id`` and
    ``keys_checked`` are settings, and a substring rule would refuse them.
    """

    text = str(name).strip().lower().replace("-", "_").replace(" ", "_")
    if text in CREDENTIAL_KEY_NAMES:
        return True
    # camelCase -> snake_case, so apiKey / authToken normalize too.
    snake = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(name)).lower()
    snake = snake.replace("-", "_").replace(" ", "_")
    return snake in CREDENTIAL_KEY_NAMES


#: Name tokens that mark an ENVIRONMENT VARIABLE as credential-bearing.
#: Matched on whole ``_``-separated tokens, never as substrings: a substring
#: rule classified ``TOKENIZERS_PARALLELISM=false`` as a credential and then
#: rewrote every ``false`` in an error message. ``password``/``passwd`` are
#: also accepted as token suffixes (``PGPASSWORD``).
_CREDENTIAL_ENV_TOKENS = frozenset(
    {"key", "token", "secret", "secrets", "password", "passwd", "credential",
     "credentials", "apikey", "authtoken"}
)


def is_credential_env_name(name: Any) -> bool:
    """Whether an environment variable NAME denotes a credential value.

    Environment names are prefixed (``ANTHROPIC_API_KEY``, ``GITHUB_TOKEN``,
    ``AWS_SECRET_ACCESS_KEY``), so the whole-name rule of
    :func:`is_credential_key` is too strict for them; a substring rule is too
    loose (``TOKENIZERS_PARALLELISM``, ``MAX_TOKENS``, ``KEYRING_BACKEND``
    are settings). The rule here is token-based: a name is a credential when
    the whole name is a known credential key or any ``_``/``-``/``.``
    separated token is one of the credential words.
    """

    text = str(name).strip().lower()
    if not text:
        return False
    if is_credential_key(text):
        return True
    tokens = [token for token in re.split(r"[_\-.]+", text) if token]
    return any(
        token in _CREDENTIAL_ENV_TOKENS or token.endswith(("password", "passwd"))
        for token in tokens
    )


def credential_key_paths(value: Any, prefix: str = "") -> list[str]:
    """Every path in a nested structure whose KEY names a credential.

    Recursive: "a committed spec never carries a secret" has to hold below
    the top level, where allowed keys hold arbitrary provider mappings.
    """

    found: list[str] = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if is_credential_key(key):
                found.append(path)
            else:
                found.extend(credential_key_paths(item, path))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            found.extend(credential_key_paths(item, f"{prefix}[{index}]"))
    return found


def without_credential_keys(value: Any) -> Any:
    """The same structure with credential-named keys removed at every depth.

    Values are kept: a provider extension such as ``{"thinking": {"type":
    "enabled"}}`` is behaviour-bearing provenance and losing it would make
    two different run configurations look identical in the manifest. Only the
    fields whose NAME says "credential" are dropped, and the caller records
    which paths went (see :func:`credential_key_paths`).
    """

    if isinstance(value, Mapping):
        return {
            str(key): without_credential_keys(item)
            for key, item in value.items()
            if not is_credential_key(key)
        }
    if isinstance(value, (list, tuple)):
        return [without_credential_keys(item) for item in value]
    return value


def argument_shapes(arguments: Any) -> dict[str, Any]:
    """The JSON TYPE of each argument, never its value.

    Types, not values, because a value can carry the objective's identity or
    a coordinate and a trace is written to disk. Types are what was actually
    needed: an episode spent 50 rejected actions on "parameter must have type
    integer" while the agent insisted it had sent an integer, and no trace
    recorded what the provider actually emitted, so the question could not be
    settled from the run at all.

    ``numeric_string`` is called out separately from ``string``. That is the
    whole diagnosis in one field: a provider that serialises 1 as "1" produces
    a call that is well-formed JSON, reads correctly in a log, and fails a
    closed schema.
    """

    def shape(value: Any) -> str:
        if isinstance(value, bool):
            return "boolean"
        if isinstance(value, int):
            return "integer"
        if isinstance(value, float):
            return "number"
        if isinstance(value, str):
            try:
                float(value)
            except (TypeError, ValueError):
                return "string"
            return "numeric_string"
        if isinstance(value, list):
            inner = sorted({shape(item) for item in value})
            return "array[%s]" % ("|".join(inner) if inner else "")
        if isinstance(value, Mapping):
            # KEYS, not values: a key is a field name, a value can be a
            # coordinate. Captured because "object" alone was not enough to
            # diagnose an array arriving as a mapping -- index-keyed
            # ({"0": ..., "1": ...}) and single-key-wrapped ({"direction":
            # [...]}) are different provider bugs with different repairs.
            keys = sorted(str(key) for key in value)[:6]
            return "object{%s}" % ",".join(keys)
        return "null" if value is None else type(value).__name__

    if not isinstance(arguments, Mapping):
        return {"__shape__": shape(arguments)}
    shapes = {str(key): shape(value) for key, value in arguments.items()}
    nested = arguments.get("parameters")
    if isinstance(nested, Mapping):
        shapes["parameters"] = {str(k): shape(v) for k, v in nested.items()}
    return shapes


def _is_reasoning(block: Any) -> bool:
    if not isinstance(block, Mapping):
        return False
    kind = str(block.get("type", "")).lower()
    return any(marker in kind for marker in _REASONING_MARKERS)


def redact_credentials(text: str) -> str:
    """Replace anything shaped like a provider credential."""

    if not isinstance(text, str):
        return ""
    for pattern in _CREDENTIALS:
        text = pattern.sub(REDACTED, text)
    return text


def redact_metadata(value: Any) -> Any:
    """Copy runner diagnostics, dropping secret fields and redacting token text.

    This is not an arbitrary-secret detector: integrations must still avoid
    returning credentials under unrecognized names or in opaque objects.
    """
    if isinstance(value, str):
        return redact_credentials(value)
    if isinstance(value, Mapping):
        return {redact_credentials(str(key)): redact_metadata(item)
                for key, item in value.items() if not is_credential_key(key)}
    if isinstance(value, (list, tuple)):
        return [redact_metadata(item) for item in value]
    return value


def fingerprint(text: str) -> str:
    """A stable digest. Short enough to read, long enough not to collide."""

    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:16]


def strip_reasoning(content: Any) -> tuple[Any, int]:
    """Remove reasoning blocks. Returns the content and how many were dropped.

    A string is returned unchanged: reasoning arrives as a typed block, and
    treating plain text as suspect would delete the answer.
    """

    if isinstance(content, str) or content is None:
        return content, 0
    if isinstance(content, Sequence):
        kept = [block for block in content if not _is_reasoning(block)]
        return kept, len(list(content)) - len(kept)
    return content, 0


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence):
        return " ".join(
            block.get("text", "") if isinstance(block, Mapping) else str(block)
            for block in content
        )
    return "" if content is None else str(content)


def _mentions(text: str, deny_tokens: Iterable[str]) -> bool:
    lowered = text.lower()
    return any(token and token.lower() in lowered for token in deny_tokens)


def _call_fields(call: Any) -> tuple[Any, Any]:
    """(name, arguments) from a mapping OR a ModelToolCall-like object.

    Both reach here. An `isinstance(call, Mapping)` guard silently dropped
    every response-side call, so those were not recorded at all while
    request-side ones were recorded in full -- the worst of both.
    """

    if isinstance(call, Mapping):
        return call.get("name"), call.get("arguments")
    return getattr(call, "name", None), getattr(call, "arguments", None)


def _redact_deep(value: Any, deny_tokens: Iterable[str]) -> Any:
    """Credential-redact every string in a nested structure.

    Arguments are structured, so redacting only the top-level rendering would
    leave a secret nested one level down untouched.
    """

    if isinstance(value, str):
        return redact_credentials(value)
    if isinstance(value, Mapping):
        return {key: _redact_deep(item, deny_tokens) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact_deep(item, deny_tokens) for item in value]
    return value


def _sanitize_calls(calls: Any, deny_tokens: Iterable[str],
                    mode: str) -> list[dict[str, Any]]:
    """Tool calls, at the same disclosure level as the rest of the exchange.

    Arguments are their own disclosure surface, and a bigger one than it
    looks: a call carries the point the agent chose, the direction it picked,
    and its free-text `rationale`. A live fingerprint-mode trace was found
    holding all of it verbatim -- the message content was correctly reduced to
    a digest while `tool_calls[].arguments` was written in full, including a
    330-character rationale. Fingerprint mode now records a digest, a
    type-only shape and a length; it never records a value.
    """

    sanitized: list[dict[str, Any]] = []
    for call in calls or ():
        name, arguments = _call_fields(call)
        if name is None and arguments is None:
            continue
        record: dict[str, Any] = {"name": name}
        redacted = _redact_deep(arguments, deny_tokens)
        rendered = (redacted if isinstance(redacted, str)
                    else json.dumps(redacted, sort_keys=True, default=str))

        if mode == "fingerprint":
            # Types and a digest only. argument_shapes is kept separately on
            # the tool_call event and is unaffected by this.
            record["arguments_fingerprint"] = fingerprint(rendered)
            record["arguments_chars"] = len(rendered)
            record["arguments_shape"] = argument_shapes(
                redacted if isinstance(redacted, Mapping) else {})
            sanitized.append(record)
            continue

        if _mentions(rendered, deny_tokens):
            record["arguments"] = _IDENTITY_REDACTED
            record["identity_redacted"] = True
        else:
            record["arguments"] = rendered
        sanitized.append(record)
    return sanitized


def _sanitize_turn(turn: Mapping[str, Any], mode: str,
                   deny_tokens: Iterable[str]) -> dict[str, Any]:
    content, dropped = strip_reasoning(turn.get("content"))
    text = redact_credentials(_text_of(content))
    record: dict[str, Any] = {"role": turn.get("role")}
    if dropped:
        record["reasoning_blocks_dropped"] = dropped
    if _mentions(text, deny_tokens):
        record["content"] = _IDENTITY_REDACTED
        record["identity_redacted"] = True
        return record
    if mode == "fingerprint":
        record["fingerprint"] = fingerprint(text)
        record["chars"] = len(text)
    else:
        record["content"] = text
    calls = turn.get("tool_calls")
    if calls:
        record["tool_calls"] = _sanitize_calls(calls, deny_tokens, mode)
    return record


def sanitize_exchange(
    *,
    messages: Iterable[Mapping[str, Any]] | None,
    response_text: str | None = None,
    response_content: Any = None,
    tool_calls: Iterable[Mapping[str, Any]] | None = None,
    mode: str = "off",
    deny_tokens: Iterable[str] = (),
) -> dict[str, Any]:
    """The whole observable exchange, safe to persist.

    Raises on an unknown mode rather than silently recording nothing: a
    misspelled mode that quietly disabled capture would be discovered only
    when the trace was needed.
    """

    if mode not in PROMPT_MODES:
        raise ValueError(f"Unknown prompt mode {mode!r}; known: {PROMPT_MODES}")
    if mode == "off":
        return {}

    deny = tuple(deny_tokens or ())
    record: dict[str, Any] = {
        "prompt_mode": mode,
        "request": [_sanitize_turn(turn, mode, deny) for turn in (messages or ())],
    }

    content, dropped = strip_reasoning(response_content)
    text = response_text if response_text is not None else _text_of(content)
    text = redact_credentials(text or "")
    response: dict[str, Any] = {}
    if dropped:
        response["reasoning_blocks_dropped"] = dropped
    if _mentions(text, deny):
        response["content"] = _IDENTITY_REDACTED
        response["identity_redacted"] = True
    elif mode == "fingerprint":
        response["fingerprint"] = fingerprint(text)
        response["chars"] = len(text)
    else:
        response["content"] = text
    if tool_calls:
        response["tool_calls"] = _sanitize_calls(tool_calls, deny, mode)
    record["response"] = response
    return record
