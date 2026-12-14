"""Direct-search capabilities: a chosen direction, and structured poll sets."""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from nexteval.catalog.manuals import DIRECTION_STEP, POLL_SET
from nexteval.engine.snapshot import SolverSnapshot
from nexteval.numerics.bases import (
    coordinate_basis,
    maximal_positive_basis,
    minimal_positive_basis,
    model_aligned_basis,
    orthogonal_random_basis,
)
from nexteval.tools.types import BatchProposal

from .base import CatalogTool
from .model import _weak_direction


def last_successful_step(snapshot: SolverSnapshot) -> np.ndarray | None:
    """The displacement of the step that most recently improved the incumbent.

    Public because the readiness surface reports whether it exists, and a
    cross-package import of a leading-underscore name is a coupling nobody can
    see. Pure: it reads the ledger and allocates, so a caller needs no
    defensive wrapper.
    """

    records = snapshot.history.records()
    best_so_far = float("inf")
    previous_best: np.ndarray | None = None
    improvement: np.ndarray | None = None
    for view in records:
        if not view.valid:
            continue
        value = float(view.value)
        if value < best_so_far:
            if previous_best is not None:
                improvement = np.asarray(view.x, dtype=float) - previous_best
            best_so_far = value
            previous_best = np.asarray(view.x, dtype=float)
    return improvement


#: Retained so existing internal callers keep working.
_last_successful_step = last_successful_step


class DirectionStepTool(CatalogTool):
    """Move along a direction the policy names or supplies, at a chosen length."""

    def __init__(self) -> None:
        super().__init__(DIRECTION_STEP)

    def _direction(
        self, snapshot: SolverSnapshot, resolved: Mapping[str, Any]
    ) -> np.ndarray:
        reference = resolved["reference"]
        dimension = snapshot.dimension
        if reference == "custom":
            if "direction" not in resolved:
                raise ValueError("reference='custom' requires a 'direction' vector")
            return self.unit(resolved["direction"], dimension)
        if reference == "model_descent":
            fit = snapshot.model_fit("auto")
            if not fit.usable or fit.model is None:
                raise ValueError("No usable local model for reference='model_descent'")
            # Already the DOWNHILL direction; sign='negative' reverses into
            # ascent, which the manual documents as almost never wanted.
            return self.unit(-fit.model.gradient, dimension, what="model descent")
        if reference == "last_successful_step":
            step = last_successful_step(snapshot)
            if step is None:
                raise ValueError("No improving step exists yet")
            return self.unit(step, dimension, what="last successful step")
        if reference == "principal_axis":
            estimate = snapshot.covariance()
            return self.unit(estimate.axes[:, -1], dimension, what="principal axis")
        if reference == "weak_geometry_axis":
            return _weak_direction(snapshot)
        # Never a silent fallthrough: an unrecognized reference is a
        # schema/execution drift bug and must surface, not misroute.
        raise ValueError(f"Unknown direction reference: {reference!r}")

    def propose_batch(
        self,
        snapshot: SolverSnapshot,
        parameters: Mapping[str, Any],
        rng: np.random.Generator,
    ) -> BatchProposal:
        resolved = self.resolve(parameters)
        direction = self._direction(snapshot, resolved)
        direction = self.sign_of(resolved["sign"]) * direction
        length = float(resolved["length"]) * snapshot.radius
        return BatchProposal(
            candidates=(snapshot.x_best + length * direction,),
            source_tool=self.name,
            annotations={
                "reference": resolved["reference"],
                "sign": resolved["sign"],
                "length": length,
                "direction_norm": 1.0,
            },
        )


class PollSetTool(CatalogTool):
    """Evaluate an ordered slice of a poll basis."""

    def __init__(self) -> None:
        super().__init__(POLL_SET)

    def _basis(
        self, snapshot: SolverSnapshot, name: str, rng: np.random.Generator
    ) -> tuple[np.ndarray, str]:
        dimension = snapshot.dimension
        if name == "coordinate":
            return coordinate_basis(dimension), "coordinate"
        if name == "minimal_positive":
            return minimal_positive_basis(dimension), "minimal_positive"
        if name == "orthogonal_random":
            frame = orthogonal_random_basis(dimension, rng)
            return np.vstack([frame, -frame]), "orthogonal_random"
        if name == "model_aligned":
            fit = snapshot.model_fit("auto")
            if fit.usable and fit.model is not None and np.any(fit.model.hessian):
                frame = model_aligned_basis(fit.model.hessian, dimension)
                return np.vstack([frame, -frame]), "model_aligned"
            # Documented degradation, reported truthfully in the result.
            return maximal_positive_basis(dimension), "maximal_positive"
        if name == "maximal_positive":
            return maximal_positive_basis(dimension), "maximal_positive"
        raise ValueError(f"Unknown poll basis: {name!r}")

    def propose_batch(
        self,
        snapshot: SolverSnapshot,
        parameters: Mapping[str, Any],
        rng: np.random.Generator,
    ) -> BatchProposal:
        resolved = self.resolve(parameters)
        basis_name = resolved["basis"]
        length_multiplier = float(resolved["length"])

        # A poll is only convergence-valid at ONE center and radius. The
        # kernel freezes them in trust_region_state["poll_sweep"] while a
        # sweep is incomplete; a consecutive poll_set call with the same
        # basis and length CONTINUES that sweep at the frozen center/scale
        # (partial slices at moving centers/radii are not a positive-
        # spanning poll — Audet & Dennis 2006; Torczon 1997).
        sweep = None
        state = snapshot.trust_region_state or {}
        stored = state.get("poll_sweep") if isinstance(state, Mapping) else None
        if (
            isinstance(stored, Mapping)
            and stored.get("basis_name") == basis_name
            and float(stored.get("length_multiplier", -1.0)) == length_multiplier
        ):
            sweep = stored

        if sweep is not None:
            basis = np.asarray(
                [list(row) for row in sweep["basis"]], dtype=float
            )
            realized_name = str(sweep["basis_realized"])
            center = np.asarray(list(sweep["center"]), dtype=float)
            length = float(sweep["length"])
            evaluated = [int(i) for i in sweep["evaluated"]]
            # Deterministic rule: a direction that returned an invalid value
            # at this frozen center/length will return it again — never
            # re-propose it (the kernel ends a sweep whose only remaining
            # directions are invalid-blocked).
            invalid = [int(i) for i in sweep.get("invalid", ())]
            blocked = set(evaluated) | set(invalid)
            remaining = [i for i in range(len(basis)) if i not in blocked]
            continuing = True
        else:
            basis, realized_name = self._basis(snapshot, basis_name, rng)
            center = snapshot.x_best
            length = length_multiplier * snapshot.radius
            evaluated = []
            invalid = []
            start = int(resolved["start_index"]) % len(basis)
            remaining = [
                (start + offset) % len(basis) for offset in range(len(basis))
            ]
            continuing = False

        if not remaining:  # pragma: no cover - the kernel ends such sweeps
            raise ValueError(
                "poll sweep has no un-blocked directions left; change the "
                "length or strategy"
            )
        count = min(self.batch_size(resolved), len(remaining))
        order = remaining[:count]
        candidates = tuple(center + length * basis[index] for index in order)
        # All coverage views are in UNBLOCKED terms: invalid-blocked
        # directions are neither remaining nor completable — a sweep with
        # any blocked direction can never complete validly.
        unblocked_remaining_after = len(remaining) - len(order)
        completes = not invalid and (
            len(evaluated) + len(order) >= len(basis)
        )
        return BatchProposal(
            candidates=candidates,
            source_tool=self.name,
            annotations={
                "basis": basis_name,
                "basis_realized": realized_name,
                "basis_size": int(len(basis)),
                "count": len(candidates),
                "length": length,
                "directions_this_call": [int(index) for index in order],
                "directions_remaining_after": int(unblocked_remaining_after),
                "invalid_count": int(len(invalid)),
                "sweep_continuation": continuing,
                "completes_sweep_if_all_evaluated": completes,
                # Asserted only for a COMPLETE positive basis at one frozen
                # center and radius; the kernel's post-evaluation sweep state
                # in the result is the final word.
                "positive_spanning": bool(
                    completes
                    and realized_name
                    in (
                        "maximal_positive",
                        "minimal_positive",
                        "orthogonal_random",
                        "model_aligned",
                    )
                ),
                # Everything the kernel needs to freeze/advance the sweep.
                "sweep": {
                    "basis_name": basis_name,
                    "basis_realized": realized_name,
                    "basis": [[float(v) for v in row] for row in basis],
                    "center": [float(v) for v in center],
                    "length": float(length),
                    "length_multiplier": length_multiplier,
                    "size": int(len(basis)),
                    "evaluated": [int(i) for i in evaluated],
                    "invalid": [int(i) for i in invalid],
                    "proposed": [int(i) for i in order],
                },
            },
        )
