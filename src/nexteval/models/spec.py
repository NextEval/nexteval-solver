"""Model clients from plain-data provider specifications.

A spec is a committed artifact that is written to the run manifest, so it
never carries a secret: credential-bearing keys are refused at every depth, and
providers read their credentials from the environment or from constructor
arguments on a client you build yourself.
"""
from __future__ import annotations

from typing import Any, Mapping

from nexteval.agent.contracts import TextModel
from nexteval.trace.sanitize import credential_key_paths

from .anthropic_compat import AnthropicCompatClient
from .fake import FakeTextModel
from .openai_compat import AzureOpenAICompatClient, OpenAICompatClient

_MODEL_SPEC_KEYS = {
    "fake": {"provider", "replies"},
    "anthropic-compat": {
        "provider",
        "base_url",
        "model",
        "timeout_s",
        "thinking",
        "thinking_budget_tokens",
        "thinking_purposes",
        "output_reserve_tokens",
        # Reasoning-capability settings. Safe to commit: they name a declared
        # provider behaviour and two token ceilings, never a credential.
        # Omitting them here made the fix unreachable from the documented
        # configuration path -- the constructor accepted them and the spec
        # refused them.
        "reasoning_capability",
        "corrective_max_tokens",
    },
    "openai-compat": {
        "provider",
        "base_url",
        "model",
        "timeout_s",
        "extra_body",
        "reasoning_capability",
        "corrective_max_tokens",
        "output_reserve_tokens",
        "corrective_extra_body",
        "max_tokens_field",
    },
    "azure-openai": {
        "provider",
        "endpoint",
        "base_url",
        "deployment",
        "model",
        "api_version",
        "timeout_s",
        "extra_body",
        "reasoning_capability",
        "corrective_max_tokens",
        "output_reserve_tokens",
        "corrective_extra_body",
        "max_tokens_field",
    },
    "azure-openai-compat": {
        "provider",
        "endpoint",
        "base_url",
        "deployment",
        "model",
        "api_version",
        "timeout_s",
        "extra_body",
        "reasoning_capability",
        "corrective_max_tokens",
        "output_reserve_tokens",
        "corrective_extra_body",
        "max_tokens_field",
    },
}


def build_model(spec: Mapping[str, Any] | None) -> TextModel | None:
    """A model client from a committed, credential-free provider specification."""

    if not spec:
        return None
    provider = str(spec.get("provider", ""))
    if provider in ("", "none"):
        return None
    allowed = _MODEL_SPEC_KEYS.get(provider)
    if allowed is None:
        raise ValueError(f"Unknown model provider: {provider!r}")
    unknown = set(spec) - allowed
    if unknown:
        # Pointed refusal for the obvious mistake: specs are committed
        # artifacts, so credentials must come from the environment or
        # constructor arguments, never from a spec.
        raise ValueError(
            f"Unknown model spec key(s) for {provider}: {', '.join(sorted(unknown))} "
            "(credentials are read from the environment, never from a spec)"
        )
    # RECURSIVE. The check above is a top-level allowlist, and `extra_body`
    # is an allowed key holding an arbitrary provider mapping. "A spec never
    # carries a secret" has to hold at every depth or it is not a contract.
    nested = credential_key_paths(spec)
    if nested:
        raise ValueError(
            f"Credential-shaped key(s) in the {provider} model spec: "
            f"{', '.join(sorted(nested))}. A spec is a committed artifact and "
            "is written to the run manifest; pass secrets through the "
            "environment (the provider clients read it) or as a constructor "
            "argument on a client you build yourself."
        )
    if provider == "fake":
        replies = list(spec.get("replies", ())) or ['{"tool": "poll_set"}']
        return FakeTextModel(replies)
    kwargs = {key: spec[key] for key in allowed - {"provider"} if key in spec}
    if provider == "anthropic-compat":
        return AnthropicCompatClient(**kwargs)
    if provider in ("azure-openai", "azure-openai-compat"):
        endpoint = kwargs.pop("endpoint", None)
        base_url = kwargs.pop("base_url", None)
        if endpoint is not None and base_url is not None and endpoint != base_url:
            raise ValueError("azure-openai model spec cannot set both endpoint and base_url")
        kwargs["endpoint"] = endpoint if endpoint is not None else base_url
        deployment = kwargs.get("deployment")
        model_name = kwargs.pop("model", None)
        if deployment is not None and model_name is not None and deployment != model_name:
            raise ValueError(
                "azure-openai model spec cannot set conflicting deployment and model"
            )
        kwargs["deployment"] = deployment if deployment is not None else model_name
        return AzureOpenAICompatClient(**kwargs)
    return OpenAICompatClient(**kwargs)
