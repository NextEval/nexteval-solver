"""Deterministic in-package text model for CI. No network, no dependencies."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from nexteval.agent.contracts import (
    ModelRequest,
    ModelResponse,
    ModelToolCall,
    TokenUsage,
)


class FakeTextModel:
    """Replays scripted outputs in order.

    Each script entry is one of

    - a response text (``str``), returned with derived token usage;
    - an ``Exception`` instance, raised to simulate a provider error;
    - a ready-made :class:`ModelResponse`, returned **verbatim** — including
      its ``usage`` and its ``truncated`` flag. That is what makes provider
      truncation reproducible offline: a real cut-off reply is a normal text
      body plus ``truncated=True``, and no other component needs to know the
      response came from a script.

    When the script is exhausted the last entry repeats (or, with
    ``cycle=True``, the script loops), keeping behavior deterministic for
    arbitrarily long runs.
    """

    def __init__(
        self,
        outputs: Sequence[str | Exception | ModelResponse],
        *,
        cycle: bool = False,
    ) -> None:
        if not outputs:
            raise ValueError("FakeTextModel requires at least one scripted output")
        self._outputs = list(outputs)
        self._cycle = cycle
        self._cursor = 0
        self.requests: list[ModelRequest] = []

    def complete(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        if self._cursor >= len(self._outputs):
            index = (self._cursor % len(self._outputs)) if self._cycle else len(self._outputs) - 1
        else:
            index = self._cursor
        self._cursor += 1
        item = self._outputs[index]
        if isinstance(item, Exception):
            raise item
        if isinstance(item, ModelResponse):
            return item
        prompt_chars = sum(len(message.get("content", "")) for message in request.messages)
        return ModelResponse(
            text=item,
            usage=TokenUsage(prompt=max(1, prompt_chars // 4), completion=max(1, len(item) // 4)),
            latency_s=0.0,
            provider_meta={"provider": "fake", "script_index": index},
        )

    def describe(self) -> Mapping[str, Any]:
        return {
            "provider": "fake",
            "outputs": len(self._outputs),
            "cycle": self._cycle,
            # Scripted replies can carry native tool calls (tool_call_reply),
            # so this client meets the same contract the real adapters do.
            "native_tool_calls": True,
        }


def tool_call_reply(
    *calls: ModelToolCall, text: str = "", script_index: int | None = None
) -> ModelResponse:
    """A scripted reply that carries native tool calls.

    What a tool-calling provider returns: optional text plus one or more
    tool_use invocations. Used to exercise the native session loop offline.
    """

    meta: dict[str, Any] = {"provider": "fake", "stop_reason": "tool_use"}
    if script_index is not None:
        meta["script_index"] = script_index
    return ModelResponse(
        text=text,
        usage=TokenUsage(prompt=1, completion=1),
        provider_meta=meta,
        tool_calls=tuple(calls),
    )


def truncated_reply(text: str, *, script_index: int | None = None) -> ModelResponse:
    """A scripted reply that the provider cut off at the completion ceiling.

    The provider-specific string is set to the Anthropic spelling so that a
    test reading ``provider_meta`` sees a realistic pair, but the flag policies
    actually branch on is :attr:`ModelResponse.truncated`.
    """

    meta: dict[str, Any] = {"provider": "fake", "stop_reason": "max_tokens"}
    if script_index is not None:
        meta["script_index"] = script_index
    return ModelResponse(
        text=text,
        usage=TokenUsage(prompt=1, completion=max(1, len(text) // 4)),
        provider_meta=meta,
        truncated=True,
    )
