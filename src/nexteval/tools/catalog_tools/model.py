"""Local-model capabilities: the trust-region step and geometry repair."""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from nexteval.catalog.manuals import GEOMETRY_REPAIR, MODEL_STEP
from nexteval.engine.snapshot import SolverSnapshot
from nexteval.numerics.bases import maximal_positive_basis, orthogonal_random_basis
from nexteval.numerics.model import _features, parameter_count
from nexteval.numerics.trust_region import cauchy_step, trust_region_step
from nexteval.tools.types import BatchProposal

from .base import CatalogTool


class ModelStepTool(CatalogTool):
    """Minimise the kernel-fitted local model inside the trust region."""

    def __init__(self) -> None:
        super().__init__(MODEL_STEP)

    def propose_batch(
        self,
        snapshot: SolverSnapshot,
        parameters: Mapping[str, Any],
        rng: np.random.Generator,
    ) -> BatchProposal:
        resolved = self.resolve(parameters)
        fit = snapshot.model_fit(
            resolved["model"],
            sample=resolved["sample"],
            ridge=resolved["ridge"],
        )
        if not fit.usable or fit.model is None:
            raise ValueError(
                f"No usable {resolved['model']} model: "
                f"rank {fit.report.rank}/{fit.report.parameter_count} from "
                f"{fit.points_used} points"
            )

        model = fit.model
        delta = float(resolved["radius_fraction"]) * snapshot.radius
        style = resolved["step"]
        if style == "trust_region":
            step = trust_region_step(model.gradient, model.hessian, delta)
        elif style == "cauchy":
            step = cauchy_step(model.gradient, model.hessian, delta)
        else:
            gradient_norm = float(np.linalg.norm(model.gradient))
            if gradient_norm <= 1e-14:
                raise ValueError("The local model gradient is numerically zero")
            step = -delta * model.gradient / gradient_norm

        norm = float(np.linalg.norm(step))
        if not np.all(np.isfinite(step)) or norm <= 1e-14:
            gradient_norm = float(np.linalg.norm(model.gradient))
            if gradient_norm <= 1e-14:
                raise ValueError("The local model produced no usable step")
            step = -delta * model.gradient / gradient_norm
            norm = float(np.linalg.norm(step))

        return BatchProposal(
            candidates=(snapshot.x_best + step,),
            source_tool=self.name,
            annotations={
                "model_class": model.model_class,
                "step_style": style,
                "step_norm": norm,
                "hit_boundary": bool(norm >= 0.99 * delta),
                "points_used": fit.points_used,
                "predicted_reduction": model.predicted_reduction(step),
                "loo_rmse": fit.report.loo_rmse,
            },
        )


def _weak_direction(snapshot: SolverSnapshot) -> np.ndarray:
    raw = snapshot.diagnostic("geometry").get("weak_direction")
    fallback = np.zeros(snapshot.dimension)
    fallback[snapshot.decision_id % snapshot.dimension] = 1.0
    if raw is None:
        return fallback
    direction = np.asarray(raw, dtype=float)
    norm = float(np.linalg.norm(direction))
    if direction.shape != (snapshot.dimension,) or not np.isfinite(norm) or norm <= 1e-14:
        return fallback
    return direction / norm


def _candidate_directions(
    snapshot: SolverSnapshot, rng: np.random.Generator
) -> np.ndarray:
    directions = [row for row in maximal_positive_basis(snapshot.dimension)]
    frame = orthogonal_random_basis(snapshot.dimension, rng)
    directions.extend(row for row in frame)
    directions.extend(-row for row in frame)
    return np.array(directions, dtype=float)


class GeometryRepairTool(CatalogTool):
    """Buy model credibility with an evaluation placed where the sample is blind."""

    def __init__(self) -> None:
        super().__init__(GEOMETRY_REPAIR)

    def _lagrange_directions(
        self,
        snapshot: SolverSnapshot,
        model_class: str,
        rng: np.random.Generator,
        count: int,
        length: float,
    ) -> tuple[np.ndarray, bool]:
        """Directions whose model-basis row is most independent of the sample.

        This is a discretised maximisation of the Lagrange polynomial magnitude
        over the trust region: the candidate whose feature row has the largest
        component orthogonal to the span of the existing rows is the one that
        adds the most new information to the interpolation system.

        The span is measured on the NEAREST FIT SAMPLE — the exact subset the
        kernel's fit of ``model_class`` will use — not on the global distinct
        set. Scored against the global set, far-away points would saturate the global span, every candidate scored
        ~zero, and repairs degenerated to noise while the fit stayed
        rank-deficient. Against the fit sample, any candidate with a
        residual above tolerance PROVABLY raises the fit design's rank by
        one; only when that subset is already full-rank does scoring fall
        back to the global set (for spread). Returns the
        chosen directions and whether they are rank-gaining for the fit
        sample — returned, not stored, because tools stay pure functions of
        the snapshot.
        """

        scale = max(snapshot.radius, np.finfo(float).eps)
        candidates = _candidate_directions(snapshot, rng)

        # RANK-REPAIR PATH: greedily pick directions whose *resulting* nearest
        # fit sample — post-insertion, eviction and distance ties included,
        # simulated by the kernel's own selection rule — strictly gains rank.
        # Scoring rows in isolation is not enough: a repair placed among
        # distance ties can evict the very point that carried a direction, so
        # the realized rank oscillates while every candidate "looks"
        # informative (reproduced in tests).
        debt = snapshot.numerics.fit_sample_debt(model_class)
        if debt["deficit"] > 0:
            signed_candidates = np.vstack([candidates, -candidates])
            chosen_dirs: list[np.ndarray] = []
            accepted_points: list[np.ndarray] = []
            current_rank = int(debt["rank"])
            for _ in range(count):
                best_gain, best_index = 0, -1
                for index, direction in enumerate(signed_candidates):
                    if any(float(direction @ d) > 0.999 for d in chosen_dirs):
                        continue
                    point = snapshot.x_best + length * direction
                    rank_after = snapshot.numerics.fit_sample_rank_with(
                        accepted_points + [point], model_class
                    )
                    gain = rank_after - current_rank
                    if gain > best_gain:
                        best_gain, best_index = gain, index
                if best_index < 0:
                    break
                direction = signed_candidates[best_index]
                chosen_dirs.append(direction)
                accepted_points.append(snapshot.x_best + length * direction)
                current_rank += best_gain
            if chosen_dirs:
                return np.array(chosen_dirs, dtype=float), True

        # SPREAD PATH: the fit sample is already full-rank (or no candidate
        # can reach it at this length): score row-space residuals against the
        # global distinct sample, so repair buys spread.
        features = _features(candidates, model_class)
        points, _ = snapshot.numerics.sample()
        residual = self._residual_against(
            features, points, snapshot.x_best, scale, model_class
        )
        scores = np.linalg.norm(residual, axis=1)
        order = np.argsort(-scores)
        chosen: list[np.ndarray] = []
        for index in order:
            direction = candidates[index]
            if any(float(direction @ taken) > 0.999 for taken in chosen):
                continue
            chosen.append(direction)
            if len(chosen) >= count:
                break
        if not chosen:
            chosen = [candidates[int(order[0])]]
        return np.array(chosen, dtype=float), False

    @staticmethod
    def _residual_against(
        features: np.ndarray,
        points: np.ndarray,
        x_best: np.ndarray,
        scale: float,
        model_class: str,
    ) -> np.ndarray:
        """Components of candidate feature rows outside the sample's row space.

        The basis is the rank-TRUNCATED right-singular subspace. The previous
        ``qr(design.T)`` produced a full orthonormal square factor even when
        the sample was rank-deficient — its spurious columns absorbed exactly
        the missing directions, every candidate scored ~zero, and the repair
        choice degenerated to noise ordering; this is the silent degeneracy the
        nearest-sample scoring prevents.
        """

        if not len(points):
            return features
        offsets = (points - x_best) / scale
        design = _features(offsets, model_class)
        _, singular, v_rows = np.linalg.svd(design, full_matrices=False)
        tolerance = (
            np.finfo(float).eps
            * max(design.shape)
            * (singular[0] if singular.size else 0.0)
        )
        rank = int(np.sum(singular > tolerance))
        if rank == 0:
            return features
        basis = v_rows[:rank].T
        return features - (features @ basis) @ basis.T

    def _max_min_distance_directions(
        self, snapshot: SolverSnapshot, rng: np.random.Generator, count: int
    ) -> np.ndarray:
        points, _ = snapshot.numerics.sample()
        scale = max(snapshot.radius, np.finfo(float).eps)
        candidates = _candidate_directions(snapshot, rng)
        if not len(points):
            return candidates[:count]
        offsets = (points - snapshot.x_best) / scale
        distances = np.linalg.norm(
            candidates[:, None, :] - offsets[None, :, :], axis=-1
        ).min(axis=1)
        order = np.argsort(-distances)
        return candidates[order[:count]]

    def propose_batch(
        self,
        snapshot: SolverSnapshot,
        parameters: Mapping[str, Any],
        rng: np.random.Generator,
    ) -> BatchProposal:
        resolved = self.resolve(parameters)
        count = self.batch_size(resolved)
        length = float(resolved["length"]) * snapshot.radius
        strategy = resolved["strategy"]

        model_class = resolved["model"]
        if model_class == "auto":
            supported = snapshot.numerics.supported_classes()
            model_class = supported[-1] if supported else "linear"

        rank_gaining = None
        presigned = False
        if strategy == "weak_direction":
            directions = np.array([_weak_direction(snapshot)])
        elif strategy == "max_min_distance":
            directions = self._max_min_distance_directions(snapshot, rng, count)
        else:
            directions, rank_gaining = self._lagrange_directions(
                snapshot, model_class, rng, count, length
            )
            # The rank-repair path already simulated SIGNED points at this
            # exact length; re-signing or mirror-padding them would evaluate
            # points the simulation never scored.
            presigned = bool(rank_gaining)

        if presigned:
            signed = [np.asarray(direction, dtype=float) for direction in directions]
        else:
            sign = resolved["sign"]
            signed = []
            for direction in directions:
                if sign == "both":
                    signed.extend([direction, -direction])
                else:
                    signed.append(self.sign_of(sign) * direction)
            if len(signed) < count and signed:
                # Fewer distinct directions than requested points: mirror the
                # best one rather than returning a short batch.
                signed.append(-signed[0])
            signed = signed[:count]

        candidates = tuple(snapshot.x_best + length * d for d in signed)
        debt = snapshot.numerics.fit_sample_debt(model_class)
        return BatchProposal(
            candidates=candidates,
            source_tool=self.name,
            annotations={
                "strategy": strategy,
                "model_class": model_class,
                "count": len(candidates),
                "length": length,
                "parameter_count": parameter_count(model_class, snapshot.dimension),
                "distinct_points": snapshot.numerics.distinct_count(),
                "fit_sample_deficit": debt["deficit"],
                "rank_gaining": rank_gaining,
            },
        )
