"""Autonomy-tier resolution and immutable runner capability contracts (Solver 2.0).

Decision sovereignty belongs to the agent. The trusted kernel always owns
accounting, budget enforcement, and monitoring; the autonomy tier controls how
much operational freedom (shell, Python, persistent workspace, campaigns) is
granted to the agent runtime.

Runner capability ALWAYS takes precedence over model identity: a model name
cannot grant shell isolation or IPC transport to a restricted task runner.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

Autonomy = Literal["auto", "guided", "hybrid", "full"]
EffectiveAutonomy = Literal["guided", "hybrid", "full"]
WorkspaceAssistance = Literal["ledger", "monitor", "primitives"]

AUTONOMY_VALUES: tuple[str, ...] = ("auto", "guided", "hybrid", "full")
EFFECTIVE_AUTONOMY_VALUES: tuple[str, ...] = ("guided", "hybrid", "full")
WORKSPACE_ASSISTANCE_VALUES: tuple[str, ...] = ("ledger", "monitor", "primitives")
AUTONOMY_POLICY_VERSION = "auto/1"

# Exact normalized model-id calibration table (never substring matching).
# Frontier coding/reasoning models get unrestricted "full" workspace access by
# default; strong mid-tier models get "hybrid" (shell + optional campaigns);
# smaller/budget or uncalibrated models default to "guided" guardrails unless
# explicitly overridden by the caller.
FULL_TIER_MODELS: frozenset[str] = frozenset({
    "gpt-6.3-astra",
    "gpt-6.2-astra",
    "gpt-6.2-sol",
    "claude-fable-5.2",
    "claude-fable-5-2",
    "claude-opus-5.5",
    "claude-opus-5-5",
    "gemini-4-hydrogen",
})

HYBRID_TIER_MODELS: frozenset[str] = frozenset({
    "gpt-6.1-sol",
    "gpt-6.1-terra",
    "gpt-6-astra",
    "gpt-6-sol",
    "deepseek-v4.1-flash",
    "qwen-4-max",
    "qwen4-max",
    "claude-fable-5.1",
    "claude-fable-5-1",
})

GUIDED_TIER_MODELS: frozenset[str] = frozenset({
    "gpt-5.6-luna",
    "gpt-6-luna",
    "gpt-5.6-terra",
    "claude-haiku-5.5",
    "claude-haiku-5-5",
    "mimo-v2.6-flash",
})


@dataclass(frozen=True)
class RunnerCapabilities:
    """Explicit operational modes a runner implementation can safely provide."""

    supports_guided: bool = True
    supports_hybrid: bool = False
    supports_full: bool = False
    supports_shell: bool = False

    def supports(self, level: EffectiveAutonomy) -> bool:
        if level == "guided":
            return self.supports_guided
        if level == "hybrid":
            return self.supports_hybrid
        if level == "full":
            return self.supports_full
        return False

    def to_dict(self) -> dict[str, bool]:
        return {
            "supports_guided": bool(self.supports_guided),
            "supports_hybrid": bool(self.supports_hybrid),
            "supports_full": bool(self.supports_full),
            "supports_shell": bool(self.supports_shell),
        }


LEGACY_GUIDED_CAPABILITIES = RunnerCapabilities(
    supports_guided=True,
    supports_hybrid=False,
    supports_full=False,
    supports_shell=False,
)


@dataclass(frozen=True)
class ResolvedAutonomy:
    """Auditable autonomy decision recorded on manifests and results."""

    requested: Autonomy
    effective: EffectiveAutonomy
    reason: str
    model_id: str | None
    policy_version: str = AUTONOMY_POLICY_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested": self.requested,
            "effective": self.effective,
            "reason": self.reason,
            "model_id": self.model_id,
            "policy_version": self.policy_version,
        }


def normalize_model_id(model_id: str | None) -> str | None:
    """Strip optional provider routing prefix (e.g. ``openai/``) without guessing."""
    if not isinstance(model_id, str):
        return None
    text = model_id.strip().lower()
    if not text:
        return None
    if "/" in text:
        text = text.rsplit("/", 1)[-1].strip()
    return text or None


def runner_capabilities(runner: Any) -> RunnerCapabilities:
    """Read declared capabilities from a runner, defaulting legacy runners to guided."""
    caps = getattr(runner, "capabilities", None)
    if isinstance(caps, RunnerCapabilities):
        return caps
    return LEGACY_GUIDED_CAPABILITIES


def runner_model_id(runner: Any, text_model: Any = None) -> str | None:
    """Extract an auditable model identifier from a runner or text model."""
    for candidate in (
        getattr(runner, "model", None),
        getattr(getattr(runner, "wrapped_runner", None), "model", None),
    ):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    describe = getattr(runner, "describe", None)
    if callable(describe):
        try:
            info = describe()
            if isinstance(info, dict):
                for key in ("model_requested", "model"):
                    val = info.get(key)
                    if isinstance(val, str) and val.strip():
                        return val.strip()
        except Exception:
            pass
    if text_model is not None and callable(getattr(text_model, "describe", None)):
        try:
            info = text_model.describe()
            if isinstance(info, dict):
                val = info.get("model")
                if isinstance(val, str) and val.strip():
                    return val.strip()
        except Exception:
            pass
    return None


def resolve_autonomy(
    requested: Autonomy,
    *,
    capabilities: RunnerCapabilities,
    model_id: str | None = None,
    policy_version: str = AUTONOMY_POLICY_VERSION,
) -> ResolvedAutonomy:
    """Resolve requested autonomy against runner capabilities and calibrated policy.

    Raises ``ValueError`` before any objective evaluation if an explicitly
    requested autonomy level is unsupported by the runner.
    """
    if requested not in AUTONOMY_VALUES:
        raise ValueError(
            f"Unknown autonomy {requested!r}; known: {', '.join(AUTONOMY_VALUES)}"
        )
    norm_model = normalize_model_id(model_id)

    if requested != "auto":
        effective: EffectiveAutonomy = requested  # type: ignore[assignment]
        if not capabilities.supports(effective):
            raise ValueError(
                f"Runner does not support autonomy={effective!r} "
                f"(capabilities={capabilities.to_dict()})"
            )
        return ResolvedAutonomy(
            requested=requested,
            effective=effective,
            reason="explicit-request",
            model_id=norm_model,
            policy_version=policy_version,
        )

    # Automatic selection: runner capability always gates what is eligible.
    if not (capabilities.supports_full or capabilities.supports_hybrid):
        if not capabilities.supports_guided:
            raise ValueError("Runner declares no supported autonomy levels")
        return ResolvedAutonomy(
            requested="auto",
            effective="guided",
            reason="runner-guided-only",
            model_id=norm_model,
            policy_version=policy_version,
        )

    if norm_model in FULL_TIER_MODELS and capabilities.supports_full:
        return ResolvedAutonomy(
            requested="auto",
            effective="full",
            reason="calibrated-full-tier-model",
            model_id=norm_model,
            policy_version=policy_version,
        )
    if norm_model in HYBRID_TIER_MODELS and capabilities.supports_hybrid:
        return ResolvedAutonomy(
            requested="auto",
            effective="hybrid",
            reason="calibrated-hybrid-tier-model",
            model_id=norm_model,
            policy_version=policy_version,
        )
    if norm_model in GUIDED_TIER_MODELS and capabilities.supports_guided:
        return ResolvedAutonomy(
            requested="auto",
            effective="guided",
            reason="calibrated-guided-tier-model",
            model_id=norm_model,
            policy_version=policy_version,
        )
    if capabilities.supports_guided:
        return ResolvedAutonomy(
            requested="auto",
            effective="guided",
            reason="uncalibrated-model-safe-default",
            model_id=norm_model,
            policy_version=policy_version,
        )
    if capabilities.supports_hybrid:
        return ResolvedAutonomy(
            requested="auto",
            effective="hybrid",
            reason="runner-fallback-hybrid",
            model_id=norm_model,
            policy_version=policy_version,
        )
    return ResolvedAutonomy(
        requested="auto",
        effective="full",
        reason="runner-full-only",
        model_id=norm_model,
        policy_version=policy_version,
    )
