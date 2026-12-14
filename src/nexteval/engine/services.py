"""Kernel-owned numerical services exposed on the snapshot.

The point of this module is that there is exactly *one* local-model fit per
(class, sample width, ridge) per decision, computed by the kernel, memoised, and
handed to every consumer:

- the ``local_model`` observation tool reports it to the policy,
- the ``model_step`` proposal tool steps on it,
- the kernel's radius policy scores the resulting step against it.

Because all three read the same object, the predicted reduction used in the
ratio test is the prediction of the model the policy was actually shown. A tool
cannot substitute its own model, and there is no second implementation to drift.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from nexteval.numerics.covariance import CovarianceEstimate, estimate_covariance
from nexteval.numerics.model import (
    MODEL_CLASSES,
    FitReport,
    PolynomialModel,
    fit_model,
    parameter_count,
    readonly,
    select_model_class,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .snapshot import SolverSnapshot

#: How many points each sample width asks for, as a multiple of the parameter count.
SAMPLE_WIDTHS: dict[str, float] = {"minimal": 1.0, "balanced": 1.5, "wide": 2.5}


#: A model is only "certified" on the current region when the points it was
#: fitted from actually lie in that region. Beyond this multiple of the radius
#: the fit describes somewhere else.
CERTIFICATION_RADIUS_FACTOR = 2.0


@dataclass(frozen=True)
class ModelFit:
    model: PolynomialModel | None
    report: FitReport
    points_used: int
    requested_class: str
    region_ratio: float = float("inf")

    @property
    def usable(self) -> bool:
        return self.model is not None and self.report.usable

    @property
    def certified(self) -> bool:
        """Fully determined, numerically credible, and fitted *inside* the region.

        This is the derivative-free analogue of a fully-linear model. It matters
        for control flow, not just reporting: a trust region may only be shrunk
        on a bad step when the model was certified, otherwise the right response
        is to improve the model. Shrinking on an uncertified model collapses the
        radius while the sample stays where it was.
        """

        return bool(
            self.usable
            and self.report.determined
            and self.region_ratio <= CERTIFICATION_RADIUS_FACTOR
        )

    def to_dict(self, *, payload_vector_limit: int = 12) -> dict[str, Any]:
        payload = self.report.to_dict()
        payload["points_used"] = self.points_used
        payload["region_ratio"] = (
            None if not np.isfinite(self.region_ratio) else float(self.region_ratio)
        )
        payload["certified"] = self.certified
        if self.model is not None:
            payload.update(self.model.to_dict(payload_vector_limit=payload_vector_limit))
        return payload


class NumericsProvider:
    """Memoised model and covariance fits over one frozen snapshot."""

    def __init__(self) -> None:
        self._snapshot: "SolverSnapshot | None" = None
        self._fits: dict[tuple[str, str, float], ModelFit] = {}
        self._debts: dict[tuple[str, str, str], dict[str, Any]] = {}
        self._covariance: CovarianceEstimate | None = None
        self._sample: tuple[np.ndarray, np.ndarray] | None = None

    def bind(self, snapshot: "SolverSnapshot") -> None:
        if self._snapshot is not None:
            raise RuntimeError("NumericsProvider is already bound")
        self._snapshot = snapshot

    def _require(self) -> "SolverSnapshot":
        if self._snapshot is None:
            raise RuntimeError("NumericsProvider is not bound to a snapshot")
        return self._snapshot

    # -- shared sample ------------------------------------------------------
    def sample(self) -> tuple[np.ndarray, np.ndarray]:
        """Distinct valid points sorted by distance from the incumbent.

        The incumbent represents its own point, so the value at ``x_best`` is
        ``f_best`` even when the incumbent re-measured a known point.
        """

        if self._sample is None:
            snapshot = self._require()
            views = list(snapshot.history.distinct())
            if not views:
                self._sample = (
                    readonly(np.empty((0, snapshot.dimension))),
                    readonly(np.empty(0)),
                )
            else:
                points = np.array([view.x for view in views], dtype=float)
                values = np.array([float(view.value) for view in views], dtype=float)
                order = np.argsort(np.linalg.norm(points - snapshot.x_best, axis=1))
                # Shared with every tool and with the kernel; nobody writes it.
                self._sample = (readonly(points[order]), readonly(values[order]))
        return self._sample

    def distinct_count(self) -> int:
        return int(self.sample()[0].shape[0])

    def fit_sample(
        self, model_class: str = "linear", *, sample: str = "minimal"
    ) -> tuple[np.ndarray, np.ndarray]:
        """The EXACT subset a fit of ``model_class`` would use — nearest first.

        This is the same selection ``_points_for`` applies before fitting, so
        anything measured on it (rank, deficit, poisedness) is a fact about
        the model the kernel will actually build, not about the global sample.
        """

        return self._points_for(model_class, sample)

    def fit_sample_rank_with(
        self,
        extra_points: "np.ndarray | list[np.ndarray]",
        model_class: str = "linear",
        *,
        sample: str = "minimal",
    ) -> int:
        """Rank of the fit design AFTER hypothetically evaluating new points.

        The fit sample is the nearest ``wanted`` points, so adding a point can
        also EVICT one — a repair placed among distance ties can lower the
        realized rank while looking informative in isolation. This simulates
        the exact post-insertion selection (same distance sort, same take
        count) so a repair tool can choose points whose *resulting* subset
        provably gains rank. Read-only over kernel state; nothing here is
        memoised because callers sweep many hypotheticals per decision.
        """

        from nexteval.numerics.model import _features

        snapshot = self._require()
        points, _ = self.sample()
        extras = np.atleast_2d(np.asarray(extra_points, dtype=float))
        # Mirror the realized pipeline exactly: existing distinct points keep
        # their order, byte-exact duplicates of them (or of each other) are
        # dropped — a duplicate answers from cache and never enters the
        # ledger — and the same default argsort that sample() applies decides
        # distance ties.
        seen = {p.tobytes() for p in np.asarray(points, dtype=float)}
        fresh: list[np.ndarray] = []
        for extra in extras:
            key = np.ascontiguousarray(extra, dtype=float).tobytes()
            if key in seen:
                continue
            seen.add(key)
            fresh.append(np.asarray(extra, dtype=float))
        if len(points) and fresh:
            pool = np.vstack([points, *fresh])
        elif len(points):
            pool = np.asarray(points, dtype=float)
        elif fresh:
            pool = np.vstack(fresh)
        else:
            return 0
        order = np.argsort(np.linalg.norm(pool - snapshot.x_best, axis=1))
        pool = pool[order]
        width = SAMPLE_WIDTHS.get(sample, 1.0)
        wanted = int(round(width * parameter_count(model_class, snapshot.dimension)))
        wanted = max(wanted, snapshot.dimension + 2)
        subset = pool[: min(len(pool), wanted)]
        scale = max(snapshot.radius, np.finfo(float).eps)
        design = _features((subset - snapshot.x_best) / scale, model_class)
        singular = np.linalg.svd(design, compute_uv=False)
        tolerance = (
            np.finfo(float).eps
            * max(design.shape)
            * (singular[0] if singular.size else 0.0)
        )
        return int(np.sum(singular > tolerance))

    def fit_sample_debt(
        self, model_class: str = "linear", *, sample: str = "minimal"
    ) -> dict[str, Any]:
        """Geometry debt of the nearest fit sample, in model-basis terms.

        ``rank`` is the numerical rank of the design matrix the fit will see
        (radius-normalised feature rows of the nearest points); ``deficit`` is
        how many independent rows are still missing before the class is fully
        determined (``parameter_count - rank``, never negative); ``well_poised``
        additionally demands a usable condition number. A sample can satisfy
        every COUNT threshold and still carry a positive deficit, so
        this is computed from kernel-owned state and memoised like every other
        shared fit product.
        """

        from nexteval.numerics.model import _features

        key = ("__debt__", model_class, sample)
        cached = self._debts.get(key)
        if cached is not None:
            return dict(cached)
        snapshot = self._require()
        points, _ = self._points_for(model_class, sample)
        count = parameter_count(model_class, snapshot.dimension)
        if not len(points):
            payload: dict[str, Any] = {
                "model_class": model_class,
                "points_used": 0,
                "parameter_count": count,
                "rank": 0,
                "deficit": count,
                "condition": None,
                "well_poised": False,
            }
            self._debts[key] = payload
            return dict(payload)
        scale = max(snapshot.radius, np.finfo(float).eps)
        offsets = (points - snapshot.x_best) / scale
        design = _features(offsets, model_class)
        singular = np.linalg.svd(design, compute_uv=False)
        tolerance = (
            np.finfo(float).eps
            * max(design.shape)
            * (singular[0] if singular.size else 0.0)
        )
        rank = int(np.sum(singular > tolerance))
        condition = (
            float(singular[0] / singular[rank - 1])
            if rank and singular[rank - 1] > 0
            else None
        )
        deficit = max(0, count - rank)
        payload = {
            "model_class": model_class,
            "points_used": int(len(points)),
            "parameter_count": count,
            "rank": rank,
            "deficit": deficit,
            "condition": condition,
            "well_poised": bool(
                deficit == 0 and condition is not None and condition < 1e10
            ),
        }
        self._debts[key] = payload
        return dict(payload)

    def supported_classes(self) -> tuple[str, ...]:
        count = self.distinct_count()
        dimension = self._require().dimension
        return tuple(
            name for name in MODEL_CLASSES if count >= parameter_count(name, dimension)
        )

    # -- model fits ---------------------------------------------------------
    def fit(
        self,
        model_class: str = "auto",
        *,
        sample: str = "minimal",
        ridge: float = 1e-8,
    ) -> ModelFit:
        key = (model_class, sample, float(ridge))
        if key not in self._fits:
            self._fits[key] = self._compute(model_class, sample, float(ridge))
        return self._fits[key]

    def _points_for(self, model_class: str, sample: str) -> tuple[np.ndarray, np.ndarray]:
        snapshot = self._require()
        points, values = self.sample()
        width = SAMPLE_WIDTHS.get(sample, 1.0)
        wanted = int(round(width * parameter_count(model_class, snapshot.dimension)))
        wanted = max(wanted, snapshot.dimension + 2)
        take = min(len(points), wanted)
        return points[:take], values[:take]

    def _fit_class(self, model_class: str, sample: str, ridge: float) -> ModelFit:
        snapshot = self._require()
        points, values = self._points_for(model_class, sample)
        model, report = fit_model(
            points,
            values,
            snapshot.x_best,
            max(snapshot.radius, np.finfo(float).eps),
            model_class,
            ridge=ridge,
        )
        radius = max(snapshot.radius, np.finfo(float).eps)
        if len(points):
            region_ratio = float(
                np.max(np.linalg.norm(points - snapshot.x_best, axis=1)) / radius
            )
        else:
            region_ratio = float("inf")
        return ModelFit(
            model=model,
            report=report,
            points_used=int(len(points)),
            requested_class=model_class,
            region_ratio=region_ratio,
        )

    def _compute(self, model_class: str, sample: str, ridge: float) -> ModelFit:
        snapshot = self._require()
        if model_class != "auto":
            return self._fit_class(model_class, sample, ridge)

        supported = self.supported_classes() or ("linear",)
        reports: dict[str, FitReport] = {}
        fits: dict[str, ModelFit] = {}
        for name in supported:
            fits[name] = self._fit_class(name, sample, ridge)
            reports[name] = fits[name].report
        chosen = select_model_class(
            snapshot.dimension,
            max(fits[name].points_used for name in supported),
            reports,
        )
        return fits.get(chosen, self._fit_class("linear", sample, ridge))

    def class_reports(self, *, sample: str = "minimal", ridge: float = 1e-8) -> dict[str, ModelFit]:
        return {
            name: self.fit(name, sample=sample, ridge=ridge)
            for name in MODEL_CLASSES
            if name in self.supported_classes()
        }

    # -- covariance ---------------------------------------------------------
    def covariance(self) -> CovarianceEstimate:
        if self._covariance is None:
            snapshot = self._require()
            points, values = self.sample()
            self._covariance = estimate_covariance(
                points,
                values,
                snapshot.dimension,
                center=snapshot.x_best,
            )
        return self._covariance
