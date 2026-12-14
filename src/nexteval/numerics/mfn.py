"""Minimum-Frobenius-norm quadratic interpolation and Lagrange polynomials.

The NEWUOA/COBYQA model update (Powell 2004): given ``m`` interpolation points
with ``m <= (n+1)(n+2)/2`` and a previous Hessian ``H_prev``, the quadratic

    q(x) = c + g^T d + 1/2 d^T H d,        d = (x - center) / scale

that interpolates every value and minimises ``||H - H_prev||_F`` is the
solution of the KKT system

    [ A   X ] [ lambda ]   [ f - 1/2 diag(D H_prev D^T) ]
    [ X^T 0 ] [ (c, g) ] = [ 0                          ]

with ``A_ij = 1/2 (d_i . d_j)^2`` and ``X = [1, d_i]``, and then
``H = H_prev + sum_i lambda_i d_i d_i^T``. Carrying ``H_prev`` from one
iteration to the next is what lets curvature accumulate across a whole
campaign instead of being refit from the nearest handful of points every
time -- the property that makes the Powell family converge fast on smooth
problems under small budgets.

The same matrix yields the Lagrange polynomials of the set: solving with the
right-hand side ``[e_j; 0]`` gives ``l_j``, and ``l_j(x) = phi(x)^T z_j`` with
``phi(x) = [1/2 (d_i . d)^2, 1, d]``. They drive geometry improvement (evaluate
where ``|l_j|`` is largest over the trust region, then drop ``y_j``) and a
poisedness estimate over the region. Everything here is a pure function of
explicit arguments; the kernel owns the state that feeds it.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot
from typing import Any, Sequence

import numpy as np

from .model import PolynomialModel, parameter_count, readonly

_CONDITION_LIMIT = 1e12


@dataclass(frozen=True)
class MFNReport:
    sample_count: int
    parameter_count: int
    affine_rank: int
    determined_affine: bool
    condition: float | None
    usable: bool
    residual_rmse: float
    hessian_change_frobenius: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_class": "mfn_quadratic",
            "sample_count": self.sample_count,
            "parameter_count": self.parameter_count,
            "affine_rank": self.affine_rank,
            "determined_affine": self.determined_affine,
            "condition": self.condition,
            "usable": self.usable,
            "residual_rmse": self.residual_rmse,
            "hessian_change_frobenius": self.hessian_change_frobenius,
        }


class MFNSystem:
    """The KKT system of one interpolation set, factored once.

    ``points`` are true coordinates; ``center`` and ``scale`` define the
    normalised offsets. The object is immutable after construction and holds
    no reference to the ledger.
    """

    def __init__(self, points: Sequence[np.ndarray], center: np.ndarray, scale: float) -> None:
        self.center = np.asarray(center, dtype=float)
        self.scale = float(max(scale, np.finfo(float).tiny))
        sample = np.atleast_2d(np.asarray(points, dtype=float))
        if sample.size == 0:
            raise ValueError("an interpolation set needs at least one point")
        self.offsets = (sample - self.center) / self.scale
        self.m, self.n = self.offsets.shape
        inner = self.offsets @ self.offsets.T
        self._a = 0.5 * inner**2
        self._x = np.column_stack([np.ones(self.m), self.offsets])
        size = self.m + self.n + 1
        w = np.zeros((size, size))
        w[: self.m, : self.m] = self._a
        w[: self.m, self.m:] = self._x
        w[self.m:, : self.m] = self._x.T
        self._w = w
        singular = np.linalg.svd(self._x, compute_uv=False)
        tolerance = np.finfo(float).eps * max(self._x.shape) * (singular[0] if singular.size else 0.0)
        self.affine_rank = int(np.sum(singular > tolerance))
        self.determined_affine = self.affine_rank == self.n + 1
        w_singular = np.linalg.svd(w, compute_uv=False)
        smallest = float(w_singular[-1]) if w_singular.size else 0.0
        self.condition = float(w_singular[0] / smallest) if smallest > 0 else None
        self.singular = not (self.determined_affine and self.condition is not None
                             and self.condition < _CONDITION_LIMIT)
        self._lagrange: np.ndarray | None = None

    # ------------------------------------------------------------ solving
    def solve(self, rhs: np.ndarray) -> np.ndarray:
        """Solve ``W z = rhs`` (least-squares when the set is degenerate)."""

        if not self.singular:
            try:
                return np.linalg.solve(self._w, rhs)
            except np.linalg.LinAlgError:
                pass
        solution, *_ = np.linalg.lstsq(self._w, rhs, rcond=None)
        return solution

    def features(self, x: np.ndarray) -> np.ndarray:
        """``phi(x) = [1/2 (d_i . d)^2, 1, d]`` for one true-coordinate point."""

        d = (np.asarray(x, dtype=float) - self.center) / self.scale
        return np.concatenate([0.5 * (self.offsets @ d) ** 2, [1.0], d])

    def lagrange_coefficients(self) -> np.ndarray:
        """Columns ``z_j`` with ``l_j(x) = phi(x)^T z_j``; shape (m+n+1, m)."""

        if self._lagrange is None:
            rhs = np.zeros((self.m + self.n + 1, self.m))
            rhs[: self.m, : self.m] = np.eye(self.m)
            self._lagrange = self.solve(rhs)
        return self._lagrange

    def lagrange_values(self, x: np.ndarray) -> np.ndarray:
        """``(l_1(x), ..., l_m(x))`` for one point."""

        return self.features(x) @ self.lagrange_coefficients()

    def lagrange_values_many(self, xs: np.ndarray) -> np.ndarray:
        """Rows are points, columns are ``l_j``."""

        xs = np.atleast_2d(np.asarray(xs, dtype=float))
        phi = np.vstack([self.features(x) for x in xs])
        return phi @ self.lagrange_coefficients()

    # ------------------------------------------------------------ model
    def fit(
        self,
        values: Sequence[float],
        *,
        hessian_prev: np.ndarray | None = None,
    ) -> tuple[PolynomialModel | None, MFNReport]:
        """The minimum-Frobenius-norm-change interpolant in true coordinates."""

        f = np.asarray(values, dtype=float)
        if f.shape != (self.m,):
            raise ValueError("values must match the interpolation set")
        p = parameter_count("quadratic", self.n)
        def unavailable():
            return None, MFNReport(self.m, p, self.affine_rank, self.determined_affine,
                                   self.condition, False, float("inf"), float("inf"))

        scale_squared = self.scale * self.scale
        ordinary_scale = np.isfinite(scale_squared) and scale_squared > 0.0
        with np.errstate(over="ignore", invalid="ignore"):
            h_prev_scaled = (
                np.zeros((self.n, self.n))
                if hessian_prev is None
                else (np.asarray(hessian_prev, dtype=float) * scale_squared if ordinary_scale
                      else np.asarray(hessian_prev, dtype=float) * self.scale * self.scale)
            )
            h_prev_scaled = 0.5 * h_prev_scaled + 0.5 * h_prev_scaled.T
        if not (np.all(np.isfinite(f)) and np.all(np.isfinite(h_prev_scaled))):
            return unavailable()
        # Scale objective units, not the observations in the ledger. Solve
        # and form curvature before restoring physical units.
        amplitude = max(float(np.max(np.abs(f))), float(np.max(np.abs(h_prev_scaled))))
        amplitude = amplitude if amplitude and not 1e-100 < amplitude < 1e100 else 1.0
        f_scaled = f / amplitude
        h_prev_scaled = h_prev_scaled / amplitude
        rhs = np.zeros(self.m + self.n + 1)
        rhs[: self.m] = f_scaled - 0.5 * np.einsum("ij,jk,ik->i", self.offsets, h_prev_scaled, self.offsets)
        try:
            z = self.solve(rhs)
        except np.linalg.LinAlgError:
            return unavailable()
        lam = z[: self.m]
        constant = float(z[self.m])
        gradient_scaled = z[self.m + 1:]
        hessian_scaled = h_prev_scaled + (self.offsets.T * lam) @ self.offsets
        hessian_scaled = 0.5 * hessian_scaled + 0.5 * hessian_scaled.T
        prediction = (
            constant
            + self.offsets @ gradient_scaled
            + 0.5 * np.einsum("ij,jk,ik->i", self.offsets, hessian_scaled, self.offsets)
        )
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            residual = hypot(*(prediction - f_scaled)) / np.sqrt(self.m) * amplitude
            change_scaled = (hessian_scaled - h_prev_scaled) * amplitude
            change_matrix = (change_scaled / scale_squared if ordinary_scale
                             else change_scaled / self.scale / self.scale)
            change = hypot(*change_matrix.ravel())
            gradient = gradient_scaled * amplitude / self.scale
            hessian = (hessian_scaled * amplitude / scale_squared if ordinary_scale
                       else hessian_scaled * amplitude / self.scale / self.scale)
            constant = constant * amplitude
        finite = bool(np.isfinite(constant) and np.all(np.isfinite(gradient))
                      and np.all(np.isfinite(hessian)))
        # Reserve headroom for downstream dense curvature algebra. Merely
        # finite coefficients near float.max can overflow a matrix sum or
        # eigendecomposition before a consumer can diagnose the model.
        headroom = np.finfo(float).max / (8.0 * max(1, self.n))
        finite = finite and bool(np.max(np.abs(gradient)) <= headroom
                                 and np.max(np.abs(hessian)) <= headroom)
        usable = bool(finite and self.determined_affine and not self.singular)
        report = MFNReport(
            sample_count=self.m,
            parameter_count=p,
            affine_rank=self.affine_rank,
            determined_affine=self.determined_affine,
            condition=self.condition,
            usable=usable,
            residual_rmse=residual,
            hessian_change_frobenius=change,
        )
        if not finite:
            return None, report
        model = PolynomialModel(
            center=readonly(self.center),
            constant=constant,
            gradient=readonly(gradient),
            hessian=readonly(hessian),
            model_class="mfn_quadratic",
        )
        return model, report


def poisedness_over_ball(
    system: MFNSystem,
    center: np.ndarray,
    radius: float,
    rng: np.random.Generator | None = None,
    *,
    protected: Sequence[int] = (),
    extra_directions: int = 2,
) -> tuple[float, int, np.ndarray]:
    """Approximate ``max_j max_{||x-center||<=radius} |l_j(x)|``.

    The maximum of a quadratic over a ball is searched on a candidate set:
    the coordinate directions, a scoped random orthonormal frame, and for
    every Lagrange polynomial its own gradient direction at ``center`` and the
    eigenvector of its Hessian with the largest curvature magnitude -- both
    signs, all at the boundary, plus the interior stationary point when it
    lies inside. Returns ``(estimate, index_of_worst_point, maximiser)``.
    Points in ``protected`` (the incumbent) are never the worst point.
    """

    center = np.asarray(center, dtype=float)
    n = system.n
    radius = float(max(radius, np.finfo(float).tiny))
    frames = [np.eye(n)]
    if rng is not None:
        for _ in range(max(0, int(extra_directions))):
            draw = rng.normal(size=(n, n))
            q, _ = np.linalg.qr(draw)
            frames.append(q.T)
    directions = [row for frame in frames for row in frame]
    coefficients = system.lagrange_coefficients()
    # Gradient and Hessian of each Lagrange polynomial in SCALED coordinates.
    lam = coefficients[: system.m, :]                       # (m, m)
    grad = coefficients[system.m + 1:, :]                   # (n, m)
    for j in range(system.m):
        g = grad[:, j]
        h = (system.offsets.T * lam[:, j]) @ system.offsets
        norm = float(np.linalg.norm(g))
        if norm > 1e-14:
            directions.append(g / norm)
        if np.any(h):
            eigenvalues, vectors = np.linalg.eigh(0.5 * (h + h.T))
            directions.append(vectors[:, int(np.argmax(np.abs(eigenvalues)))])
            # Interior stationary point of |l_j| when the Hessian is definite.
            try:
                stationary = -np.linalg.solve(0.5 * (h + h.T), g)
                length = float(np.linalg.norm(stationary))
                if 0.0 < length * system.scale < radius:
                    directions.append(stationary * system.scale / radius)
            except np.linalg.LinAlgError:
                pass
    stack = np.array(directions, dtype=float)
    stack = np.vstack([stack, -stack])
    candidates = center[None, :] + radius * stack
    values = np.abs(system.lagrange_values_many(candidates))       # (k, m)
    if protected:
        values[:, list(protected)] = -np.inf
    flat = int(np.argmax(values))
    row, col = divmod(flat, values.shape[1])
    return float(values[row, col]), int(col), candidates[row]
