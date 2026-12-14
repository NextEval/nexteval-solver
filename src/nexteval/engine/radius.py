"""Kernel-owned radius transitions with kernel-side move classification.

Whether a step counts as a geometry move is decided from the validated tool
identity, never from tool-authored annotations. The one structured
exception is the poll-sweep note: TRUSTED tool code (never agent input —
agent parameters are schema-validated separately) hands the kernel the
frozen basis/center/length of an in-progress poll, and the kernel alone
decides sweep advancement, invalidation, and the resulting radius hold.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RadiusUpdate:
    old: float
    new: float
    reason: str
    geometry_move: bool
    ratio: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "old": self.old,
            "new": self.new,
            "reason": self.reason,
            "geometry_move": self.geometry_move,
            "ratio": self.ratio,
        }


class TrustRegionRadiusPolicy:
    """The standard ratio test, with Powell's thresholds.

    A bare improvement flag cannot distinguish "the model was right and the
    step was good" from "the model was wrong and we got lucky". The ratio test
    does:

        rho = (f(x) - f(x+s)) / (m(x) - m(x+s))

    Below ``eta_low`` the model over-promised, so the region shrinks. Above
    ``eta_high`` the model was reliable, and the region expands *only if the step
    actually reached the boundary* — otherwise the region was not the binding
    constraint and widening it buys nothing.

    Thresholds 0.1 and 0.7 are the ones Powell's NEWUOA/BOBYQA family implements
    (DAMTP 2009/NA06 Section 6), not the 1/4 and 3/4 of the textbook statement.
    The halve/double update is the standard trust-region framework.

    ``rho`` is computed by the kernel from the kernel's own fitted model. Tools
    never supply it.
    """

    name = "trust-region"
    eta_low = 0.1
    eta_high = 0.7
    shrink = 0.5
    expand = 2.0
    invalid_shrink = 0.5
    max_multiplier = 100.0
    geometry_tools = frozenset({"geometry_repair", "design_batch"})
    model_tools = frozenset({"model_step"})
    poll_tools = frozenset({"poll_set"})
    restart_tools = frozenset({"scale_restart"})

    def is_geometry_move(self, source_tool: str) -> bool:
        return source_tool in self.geometry_tools

    def is_model_move(self, source_tool: str) -> bool:
        return source_tool in self.model_tools

    def update(
        self,
        *,
        radius: float,
        initial_radius: float,
        rhoend: float,
        improved: bool,
        evaluation_valid: bool,
        source_tool: str,
        cache_hit: bool,
        ratio: float | None = None,
        hit_boundary: bool = False,
        model_certified: bool = True,
        poll_sweep_incomplete: bool = False,
        poll_plan_rejected: bool = False,
        poll_complete_no_descent: bool = False,
        poll_nonspanning_complete: bool = False,
        poll_blocked_by_invalid: bool = False,
        step_norm: float | None = None,
    ) -> RadiusUpdate:
        geometry_move = self.is_geometry_move(source_tool)
        cap = self.max_multiplier * initial_radius

        # Poll-sweep semantics take PRIORITY over the generic invalid-value
        # shrink: an invalid or budget-truncated evaluation inside a sweep
        # merely leaves that direction uncovered — shrinking there would
        # abandon the frozen scale the continuation depends on. Radius
        # movement on polls is wholly kernel-derived: shrink ONLY on a
        # complete unsuccessful KERNEL-VERIFIED positive-spanning sweep;
        # anything else (rejected plan, incomplete sweep, complete but
        # non-spanning basis) holds with an audited reason.
        if source_tool in self.poll_tools and not improved:
            if poll_plan_rejected:
                reason = "poll_plan_rejected"
            elif poll_complete_no_descent:
                return RadiusUpdate(
                    old=radius,
                    new=max(rhoend, self.shrink * radius),
                    reason="poll_complete_no_descent",
                    geometry_move=False,
                    ratio=ratio,
                )
            elif poll_blocked_by_invalid:
                # The sweep can never complete validly (invalid-blocked
                # directions are permanent under a deterministic objective):
                # audited hold; the agent changes length or strategy.
                reason = "poll_blocked_by_invalid_hold"
            elif poll_sweep_incomplete:
                reason = "poll_sweep_incomplete_hold"
            elif poll_nonspanning_complete:
                reason = "poll_nonspanning_hold"
            else:
                reason = None
            if reason is not None:
                return RadiusUpdate(
                    old=radius,
                    new=radius,
                    reason=reason,
                    geometry_move=False,
                    ratio=ratio,
                )

        if not evaluation_valid and not cache_hit:
            return RadiusUpdate(
                old=radius,
                new=max(rhoend, self.invalid_shrink * radius),
                reason="invalid_evaluation",
                geometry_move=geometry_move,
                ratio=ratio,
            )

        if cache_hit:
            return RadiusUpdate(
                old=radius,
                new=radius,
                reason="cache_no_progress",
                geometry_move=geometry_move,
                ratio=ratio,
            )

        if self.is_model_move(source_tool) and ratio is not None:
            if ratio < self.eta_low and not model_certified:
                # Derivative-free correction to the classical rule: a bad step
                # from an uncertified model is evidence about the MODEL, not
                # about the region. Shrinking here is what collapses the radius
                # while the sample set stays where it was.
                new, reason = radius, "ratio_low_uncertified_hold"
            elif ratio < self.eta_low:
                new, reason = max(rhoend, self.shrink * radius), "ratio_low"
            elif ratio > self.eta_high and hit_boundary:
                new, reason = min(self.expand * radius, cap), "ratio_high_boundary"
            elif ratio > self.eta_high:
                new, reason = radius, "ratio_high_interior"
            else:
                new, reason = radius, "ratio_acceptable"
            return RadiusUpdate(
                old=radius, new=new, reason=reason, geometry_move=False, ratio=ratio
            )

        if source_tool in self.restart_tools:
            # Deliberate, recorded escape from a collapsed region: the new
            # scale is the distance of the restart step actually executed,
            # bounded exactly like every other radius. An engineering escape
            # inspired by enlarged-scale restarts (Auger & Hansen 2005 IPOP)
            # and multistart re-seeding (Audet & Hare 2017); no convergence
            # guarantee is borrowed.
            target = (
                float(step_norm)
                if step_norm is not None
                and math.isfinite(step_norm)
                and step_norm > 0
                else radius
            )
            return RadiusUpdate(
                old=radius,
                new=min(max(rhoend, target), cap),
                reason="scale_restart",
                geometry_move=False,
                ratio=ratio,
            )

        if geometry_move:
            return RadiusUpdate(
                old=radius,
                new=radius,
                reason="geometry_hold",
                geometry_move=True,
                ratio=ratio,
            )
        if improved:
            return RadiusUpdate(
                old=radius,
                new=min(self.expand * radius, cap),
                reason="improved",
                geometry_move=False,
                ratio=ratio,
            )
        return RadiusUpdate(
            old=radius,
            new=max(rhoend, self.shrink * radius),
            reason="no_improvement",
            geometry_move=False,
            ratio=ratio,
        )

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "eta_low": self.eta_low,
            "eta_high": self.eta_high,
            "shrink": self.shrink,
            "expand": self.expand,
            "invalid_shrink": self.invalid_shrink,
            "max_multiplier": self.max_multiplier,
            "geometry_tools": sorted(self.geometry_tools),
            "model_tools": sorted(self.model_tools),
            "poll_tools": sorted(self.poll_tools),
            "restart_tools": sorted(self.restart_tools),
            "poll_sweep_hold": True,
            "shrink_requires_certified_model": True,
        }


class HypothesisHoldRadiusPolicy(TrustRegionRadiusPolicy):
    """The ratio test above, plus a hold for explicit hypothesis points.

    A point named by the agent tests a hypothesis about where the objective
    is low; its outcome, valid or not, says nothing about the scale the
    trust region has learned, so the radius neither grows nor shrinks.
    """

    name = "trust-region-hypothesis-hold"
    hold_tools = frozenset({"explicit_points"})

    def update(self, **kwargs: Any) -> RadiusUpdate:
        if kwargs["source_tool"] in self.hold_tools and not kwargs["cache_hit"]:
            radius = kwargs["radius"]
            return RadiusUpdate(old=radius, new=radius, reason="hypothesis_hold",
                                geometry_move=False, ratio=kwargs.get("ratio"))
        return super().update(**kwargs)

    def describe(self) -> dict[str, Any]:
        return {**super().describe(), "hold_tools": sorted(self.hold_tools)}


RADIUS_POLICIES = {
    HypothesisHoldRadiusPolicy.name: HypothesisHoldRadiusPolicy,
}


def resolve_radius_policy(name: str, toolset_source: str = "nexteval.toolset/1"):
    """``auto`` is the ratio test with the hold for explicit hypothesis points."""

    if name == "auto":
        name = HypothesisHoldRadiusPolicy.name
    try:
        return RADIUS_POLICIES[name]()
    except KeyError:
        known = ", ".join(sorted(RADIUS_POLICIES))
        raise ValueError(f"Unknown radius policy: {name!r}; known: {known}") from None
