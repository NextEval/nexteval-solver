"""Internal recovery decisions, independent of the engine and providers.

This classifies events; it neither selects optimization steps nor spends
evaluations. A provider retry must remain separately bounded and metered.
"""
from __future__ import annotations

from dataclasses import dataclass

from .contracts import ModelBudgetExhausted, ModelConfigurationError


@dataclass(frozen=True)
class RecoveryDecision:
    kind: str
    allow_fallback: bool = False
    retryable: bool = False


_PROVIDER_CATEGORIES = {
    "auth", "quota", "rate_limit", "transport", "server", "bad_request", "unknown",
}
_RETRYABLE_CATEGORIES = {"transport", "server", "rate_limit"}


def recovery_policy(event: str, error: Exception | None = None) -> RecoveryDecision:
    """Fail closed for hard limits and model failures, including wrapped ones.

    Provider metadata is consumed structurally to preserve agent isolation.
    Neither error text nor an HTTP status is sufficient to authorize retries:
    in particular an unclassified 429 may mean an exhausted weekly quota.
"""
    if event in {"wall_time_limit", "model_budget_exhausted", "external_budget_exhausted"}:
        return RecoveryDecision(event)
    if event not in {"policy_error", "invalid_action", "provider_error"}:
        raise ValueError(f"Unknown recovery event {event!r}")

    seen: set[int] = set()
    current = error
    provider: RecoveryDecision | None = None
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, ModelBudgetExhausted):
            return RecoveryDecision("model_budget_exhausted")
        if isinstance(current, ModelConfigurationError):
            return RecoveryDecision("model_configuration_error")
        names = {cls.__name__ for cls in type(current).__mro__}
        if "ProviderRequestError" in names or hasattr(current, "category"):
            category = getattr(current, "category", "unknown")
            if not isinstance(category, str) or category not in _PROVIDER_CATEGORIES:
                category = "unknown"
            classified = RecoveryDecision(
                f"provider_{category}",
                retryable=category in _RETRYABLE_CATEGORIES
                and getattr(current, "retryable", False) is True)
            if provider is None or not classified.retryable:
                provider = classified
        current = current.__cause__ or current.__context__
    if provider is not None:
        return provider
    if event == "provider_error":
        return RecoveryDecision("provider_unknown")
    return RecoveryDecision(event, allow_fallback=True)


def is_transient_provider_error(error: Exception) -> bool:
    return recovery_policy("provider_error", error).retryable
