"""Four optional, rotation-equivariant, never-call-fun numerical primitives (Solver 2.0 RC2).

1. ``replicates(snapshot)``: exact within-site replicate statistics, absolute
   pooled sigma, AND scale-normalized relative sigma ``sigma_rel``.
2. ``fit(snapshot, ...)``: history-reusing local model with honest curvature
   identifiability, sparse-neighborhood discipline, and automatic ``asinh`` +
   Huber-IRLS robustness under extreme dynamic ranges (D >= 1e3).
3. ``geometry(snapshot, ...)``: rotation-equivariant SVD + missing-curvature
   point proposer (no axis bias; resolves affine then quadratic/cross deficit).
4. ``TrustRegion(snapshot, ...)``: stateful one-step ``ask()`` / ``tell()``
   proposer with ``state_dict()`` / ``from_state()``, zero hidden evaluations,
   and strict-improvement radius protection (never halves radius on strict gain).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from nexteval.numerics.mfn import MFNSystem
from nexteval.numerics.trust_region import trust_region_step
from nexteval.runtime.ledger import LedgerSnapshot
from nexteval.runtime.telemetry import enter_internal, exit_internal, record_call

__all__ = ["TrustRegion", "fit", "geometry", "replicates"]


def __dir__() -> list[str]:
    return list(__all__)

EXTREME_SCALE_THRESHOLD = 1e3


@dataclass(frozen=True)
class ReplicateStats:
    """Pooled replicate statistics over exact distinct valid sites."""

    X: np.ndarray
    mean: np.ndarray
    count: np.ndarray
    stderr: np.ndarray
    pooled_sigma: float | None
    sigma_rel: float | None
    degrees_of_freedom: int
    replicated_sites: int


def replicates(snapshot: LedgerSnapshot) -> ReplicateStats:
    """Group valid observations by exact coordinate and compute absolute + relative sigma."""
    record_call("primitives.replicates")
    ok = snapshot.valid & np.isfinite(snapshot.F)
    n = snapshot.dimension
    if not np.any(ok):
        z = np.zeros(0, dtype=float)
        return ReplicateStats(
            X=np.zeros((0, n), dtype=float),
            mean=z,
            count=np.zeros(0, dtype=int),
            stderr=z,
            pooled_sigma=None,
            sigma_rel=None,
            degrees_of_freedom=0,
            replicated_sites=0,
        )
    X_ok = snapshot.X[ok]
    F_ok = snapshot.F[ok]
    groups: dict[bytes, list[int]] = {}
    order: list[bytes] = []
    for i in range(X_ok.shape[0]):
        key = np.ascontiguousarray(X_ok[i], dtype=np.float64).tobytes()
        if key not in groups:
            groups[key] = [i]
            order.append(key)
        else:
            groups[key].append(i)
    m = len(order)
    Xu = np.empty((m, n), dtype=float)
    means = np.empty(m, dtype=float)
    counts = np.empty(m, dtype=int)
    stderrs = np.full(m, math.nan, dtype=float)
    ss_abs = 0.0
    ss_rel = 0.0
    df_total = 0
    rep_sites = 0
    for row, key in enumerate(order):
        idxs = groups[key]
        vals = F_ok[idxs]
        Xu[row] = X_ok[idxs[0]]
        mu = float(np.mean(vals))
        means[row] = mu
        cnt = len(idxs)
        counts[row] = cnt
        if cnt >= 2:
            rep_sites += 1
            diffs = vals - mu
            ss = float(np.sum(diffs ** 2))
            aj = max(1.0, abs(mu))
            ss_abs += ss
            ss_rel += ss / (aj * aj)
            df_total += cnt - 1
            stderrs[row] = math.sqrt(ss / (cnt - 1)) / math.sqrt(cnt)
    pooled_abs = math.sqrt(ss_abs / df_total) if df_total >= 1 else None
    pooled_rel = math.sqrt(ss_rel / df_total) if df_total >= 1 else None
    return ReplicateStats(
        X=Xu,
        mean=means,
        count=counts,
        stderr=stderrs,
        pooled_sigma=pooled_abs,
        sigma_rel=pooled_rel,
        degrees_of_freedom=df_total,
        replicated_sites=rep_sites,
    )


def local_dynamic_range(values: np.ndarray) -> float:
    """Scale ratio D = max(max(1, |f|)) / min(max(1, |f|)) over finite values."""
    fin = values[np.isfinite(values)]
    if fin.size < 2:
        return 1.0
    amps = np.maximum(1.0, np.abs(fin))
    lo = float(np.min(amps))
    hi = float(np.max(amps))
    return float(hi / max(lo, 1e-300))


def _robust_iqr(values: np.ndarray) -> float:
    fin = values[np.isfinite(values)]
    if fin.size < 2:
        return 0.0
    q75, q25 = np.percentile(fin, [75, 25])
    iqr = float(q75 - q25)
    if iqr > 0.0:
        return iqr
    return float(np.max(fin) - np.min(fin))


def _quadratic_design_blocks(Z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m, n = Z.shape
    aff = np.column_stack([np.ones(m, dtype=float), Z]) if m else np.zeros((0, n + 1), dtype=float)
    diag = 0.5 * (Z ** 2)
    cross_cols = []
    for i in range(n):
        for j in range(i + 1, n):
            cross_cols.append(Z[:, i] * Z[:, j])
    cross = np.column_stack(cross_cols) if cross_cols else np.zeros((m, 0), dtype=float)
    return aff, diag, cross


def _numerical_rank(A: np.ndarray) -> tuple[int, float]:
    if A.size == 0 or A.shape[0] == 0 or A.shape[1] == 0:
        return 0, math.inf
    s = np.linalg.svd(A, compute_uv=False)
    if s.size == 0 or s[0] <= 0.0:
        return 0, math.inf
    tol = max(A.shape) * np.finfo(float).eps * s[0] * 1e3
    rank = int(np.sum(s > tol))
    cond = float(s[0] / s[rank - 1]) if rank >= 1 and s[rank - 1] > 0.0 else math.inf
    return rank, cond


def analyze_identifiability(offsets: np.ndarray, scale: float) -> dict[str, Any]:
    """Honest identifiability analysis of centered offsets ``X - center``."""
    m, n = offsets.shape
    p_quad = n * (n + 1) // 2
    p_cross = n * (n - 1) // 2
    if m == 0 or scale <= 0.0:
        return {
            "affine_rank": 0,
            "affine_cond": math.inf,
            "curvature_rank": 0,
            "curvature_total": p_quad,
            "cross_rank": 0,
            "cross_total": p_cross,
            "cross_terms_identified": p_cross == 0,
            "quad_cond": math.inf,
        }
    Z = offsets / scale
    aff_rank, aff_cond = _numerical_rank(Z)
    aff, diag, cross = _quadratic_design_blocks(Z)
    quad_full = np.hstack([aff, diag, cross])
    full_rank, quad_cond = _numerical_rank(quad_full)
    aff_full_rank, _ = _numerical_rank(aff)
    curv_rank = max(0, min(p_quad, full_rank - aff_full_rank))

    if p_cross == 0:
        cross_rank = 0
        cross_identified = True
    else:
        base_mat = np.hstack([aff, diag])
        base_rank, _ = _numerical_rank(base_mat)
        cross_rank = max(0, min(p_cross, full_rank - base_rank))
        cross_identified = (curv_rank >= p_quad) or (cross_rank >= p_cross)

    return {
        "affine_rank": int(aff_rank),
        "affine_cond": float(aff_cond),
        "curvature_rank": int(curv_rank),
        "curvature_total": int(p_quad),
        "cross_rank": int(cross_rank),
        "cross_total": int(p_cross),
        "cross_terms_identified": bool(cross_identified),
        "quad_cond": float(quad_cond),
    }


def _select_local_points(
    Xu: np.ndarray,
    Fu: np.ndarray,
    center: np.ndarray,
    radius: float | None,
    *,
    max_points: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Select local points around ``center`` without pulling in distant outliers.

    When fewer than ``n+1`` sites lie inside the initial ball, expands ONLY to
    the nearest ``n+1`` sites (never ``max_points``) and recomputes local scale.
    """
    m, n = Xu.shape
    if m == 0:
        return Xu, Fu, float(radius if radius is not None and radius > 0 else 1.0)
    dists = np.linalg.norm(Xu - center, axis=1)
    order = np.argsort(dists, kind="stable")
    if radius is None:
        nonzero = dists[order][dists[order] > 1e-14 * (1.0 + float(np.linalg.norm(center)))]
        if nonzero.size == 0:
            scale = max(1.0, 0.1 * float(np.linalg.norm(center)))
        else:
            k_scale = min(nonzero.size, max(n + 1, min(2 * n, nonzero.size)))
            scale = float(np.median(nonzero[:k_scale]))
            if not math.isfinite(scale) or scale <= 1e-14:
                scale = 1.0
    else:
        scale = float(radius)

    in_ball = order[dists[order] <= 3.5 * scale]
    if in_ball.size < min(m, n + 1):
        take = order[: min(m, n + 1)]
        sel_dists = dists[take]
        nz = sel_dists[sel_dists > 1e-14 * (1.0 + float(np.linalg.norm(center)))]
        if nz.size > 0 and radius is None:
            scale = float(np.median(nz))
    else:
        take = in_ball[:max_points]
    return Xu[take], Fu[take], max(scale, 1e-12)


@dataclass
class LocalModel:
    """History-reusing local quadratic/linear model in physical coordinates."""

    center: np.ndarray
    c: float
    g: np.ndarray
    H: np.ndarray
    scale: float
    kind: str
    points_used: int
    rank: int
    curvature_rank: int
    curvature_total: int
    cross_terms_identified: bool
    condition: float
    validation_error: float | None
    evidence_label: str
    response_transform: str = "raw"  # "raw" | "asinh"
    transform_scale: float = 1.0
    dynamic_range: float = 1.0

    def _model_eval_internal(self, x: Any) -> float | np.ndarray:
        arr = np.asarray(x, dtype=float)
        if arr.ndim == 1:
            d = arr - self.center
            return float(self.c + self.g @ d + 0.5 * (d @ (self.H @ d)))
        D = arr - self.center[None, :]
        return self.c + D @ self.g + 0.5 * np.sum((D @ self.H) * D, axis=1)

    def transform_value(self, y: float) -> float:
        if self.response_transform == "asinh":
            return math.asinh(float(y) / self.transform_scale)
        return float(y)

    def predict(self, x: Any) -> float | np.ndarray:
        raw = self._model_eval_internal(x)
        if self.response_transform == "asinh":
            if np.ndim(raw) == 0:
                clipped = max(-700.0, min(700.0, float(raw)))
                return float(self.transform_scale * math.sinh(clipped))
            return self.transform_scale * np.sinh(np.clip(raw, -700.0, 700.0))
        return raw

    def predicted_reduction(self, step: np.ndarray) -> float:
        """Predicted reduction in the model's native (raw or asinh) working units."""
        s = np.asarray(step, dtype=float)
        return float(-(self.g @ s + 0.5 * (s @ (self.H @ s))))

    def step(self, radius: float | None = None) -> np.ndarray:
        """Return displacement ``s`` minimizing the model inside ``||s|| <= radius``."""
        r = float(self.scale if radius is None else radius)
        if r <= 0.0:
            return np.zeros_like(self.center)
        if float(np.linalg.norm(self.g)) <= 1e-30 and float(np.linalg.norm(self.H)) <= 1e-30:
            return np.zeros_like(self.center)
        s = trust_region_step(self.g, self.H, r)
        return np.asarray(s, dtype=float)


def _symmetric_quad_matrix(Z: np.ndarray) -> np.ndarray:
    m, n = Z.shape
    cols = [np.ones(m, dtype=float)]
    for i in range(n):
        cols.append(Z[:, i])
    for i in range(n):
        cols.append(0.5 * (Z[:, i] ** 2))
    rt2 = math.sqrt(2.0)
    for i in range(n):
        for j in range(i + 1, n):
            cols.append(0.5 * rt2 * Z[:, i] * Z[:, j])
    return np.column_stack(cols)


def _unpack_quad_theta(theta: np.ndarray, n: int) -> tuple[float, np.ndarray, np.ndarray]:
    c = float(theta[0])
    g = theta[1 : 1 + n].copy()
    H = np.zeros((n, n), dtype=float)
    idx = 1 + n
    for i in range(n):
        H[i, i] = theta[idx]
        idx += 1
    rt2 = math.sqrt(2.0)
    for i in range(n):
        for j in range(i + 1, n):
            val = theta[idx] / rt2
            H[i, j] = H[j, i] = val
            idx += 1
    return c, g, H


def _fit_ridge_quadratic(
    Z: np.ndarray,
    y: np.ndarray,
    *,
    ridge: float = 1e-8,
    prior_H_scaled: np.ndarray | None = None,
    huber_passes: int = 0,
) -> tuple[float, np.ndarray, np.ndarray, float | None]:
    """Rotation-equivariant regularized least-squares quadratic fit with optional Huber IRLS."""
    m, n = Z.shape
    A = _symmetric_quad_matrix(Z)
    p = A.shape[1]

    # Center and scale response before solving for numerical conditioning
    y_shift = float(np.median(y))
    y_scale = max(float(np.std(y - y_shift)), 1e-12)
    y_norm = (y - y_shift) / y_scale
    prior_norm = (prior_H_scaled / y_scale) if prior_H_scaled is not None else None
    y_adj = y_norm.copy()
    if prior_norm is not None:
        y_adj = y_adj - 0.5 * np.sum((Z @ prior_norm) * Z, axis=1)

    reg = np.zeros(p, dtype=float)
    reg[1 + n :] = ridge
    weights = np.ones(m, dtype=float)

    def solve_weighted(w: np.ndarray) -> np.ndarray:
        Aw = A * np.sqrt(w)[:, None]
        yw = y_adj * np.sqrt(w)
        ata = Aw.T @ Aw + np.diag(reg)
        aty = Aw.T @ yw
        try:
            return np.linalg.solve(ata, aty)
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(Aw, yw, rcond=None)[0]

    theta = solve_weighted(weights)
    for _ in range(int(huber_passes)):
        resid = A @ theta - y_adj
        mad = float(np.median(np.abs(resid - np.median(resid))))
        sigma_est = max(1.4826 * mad, 1e-8)
        cutoff = 1.5 * sigma_est
        abs_r = np.abs(resid)
        weights = np.where(abs_r <= cutoff, 1.0, cutoff / np.maximum(abs_r, 1e-12))
        theta = solve_weighted(weights)

    c_n, g_n, H_n = _unpack_quad_theta(theta, n)
    if prior_norm is not None:
        H_n = H_n + prior_norm

    c = y_shift + y_scale * c_n
    g = y_scale * g_n
    H = y_scale * H_n

    # Leave-one-out relative error (ordinary unweighted leverage on normal pass)
    loo_rel = None
    spread = float(np.std(y))
    if m > 1 + n and spread > 0.0 and huber_passes == 0:
        try:
            ata = A.T @ A + np.diag(reg)
            hat_diag = np.sum(A * np.linalg.solve(ata, A.T).T, axis=1)
            resid = A @ theta - y_adj
            keep = hat_diag < (1.0 - 1e-6)
            if int(np.sum(keep)) >= max(2, m // 4):
                loo = float(np.sqrt(np.mean((resid[keep] / (1.0 - hat_diag[keep])) ** 2))) * y_scale
                loo_rel = loo / spread
        except Exception:
            loo_rel = None
    return c, g, H, loo_rel


def fit(
    snapshot: LedgerSnapshot,
    center: Any = None,
    radius: float | None = None,
    *,
    kind: str = "auto",
    prior: np.ndarray | None = None,
    aggregate: str = "auto",
    raw: bool = False,
) -> LocalModel:
    """Fit a history-reusing, rotation-equivariant local model around ``center``.

    Under extreme local dynamic range (``D >= 1e3``) and ``kind="auto"`` (unless
    ``raw=True``), fits in ``asinh(F / s)`` coordinates with two Huber IRLS
    passes so 1e10 outliers never distort the local step.
    """
    record_call("primitives.fit")
    enter_internal()
    try:
        return _fit_impl(snapshot, center, radius, kind=kind, prior=prior, aggregate=aggregate, raw=raw)
    finally:
        exit_internal()


def _fit_impl(
    snapshot: LedgerSnapshot,
    center: Any = None,
    radius: float | None = None,
    *,
    kind: str = "auto",
    prior: np.ndarray | None = None,
    aggregate: str = "auto",
    raw: bool = False,
) -> LocalModel:
    n = snapshot.dimension
    if center is None:
        best = snapshot.best_or_none()
        c_vec = best[0] if best is not None else snapshot.x0.copy()
    else:
        c_vec = np.asarray(center, dtype=float).reshape(n).copy()

    agg_mode = "mean" if aggregate in ("auto", "mean") else aggregate
    Xu, Fu, _ = snapshot.distinct_valid(aggregate=agg_mode)
    p_quad = n * (n + 1) // 2
    p_full = 1 + n + p_quad
    max_pts = max(2 * p_full, 4 * n + 4)
    X_loc, F_loc, scale = _select_local_points(Xu, Fu, c_vec, radius, max_points=max_pts)
    m = X_loc.shape[0]
    offsets = X_loc - c_vec[None, :]
    ident = analyze_identifiability(offsets, scale)
    dyn_range = local_dynamic_range(F_loc)

    if m == 0:
        return LocalModel(
            center=c_vec, c=math.nan, g=np.zeros(n), H=np.zeros((n, n)),
            scale=scale, kind="empty", points_used=0, rank=0,
            curvature_rank=0, curvature_total=p_quad,
            cross_terms_identified=p_quad == n, condition=math.inf,
            validation_error=None, evidence_label="insufficient",
            dynamic_range=dyn_range,
        )
    if m == 1:
        return LocalModel(
            center=c_vec, c=float(F_loc[0]), g=np.zeros(n), H=np.zeros((n, n)),
            scale=scale, kind="constant", points_used=1, rank=0,
            curvature_rank=0, curvature_total=p_quad,
            cross_terms_identified=p_quad == n, condition=math.inf,
            validation_error=None, evidence_label="insufficient",
            dynamic_range=dyn_range,
        )

    Z = offsets / scale
    rep_stats = replicates(snapshot)
    local_iqr = _robust_iqr(F_loc)
    f_center_est = float(F_loc[0])
    local_sigma = (
        rep_stats.sigma_rel * max(1.0, abs(f_center_est))
        if (rep_stats.sigma_rel is not None and rep_stats.degrees_of_freedom >= 2)
        else None
    )
    noisy = bool(local_sigma is not None and local_sigma / max(local_iqr, 1e-12) > 1e-4)

    extreme = (not raw) and (kind == "auto") and (dyn_range >= EXTREME_SCALE_THRESHOLD)
    if extreme:
        s_tr = max(1.0, float(np.min(np.abs(F_loc))))
        y_fit = np.arcsinh(F_loc / s_tr)
        resp_transform = "asinh"
        # Never reuse a raw Hessian prior across an asinh transform
        prior_H_scaled = None
    else:
        s_tr = 1.0
        y_fit = F_loc
        resp_transform = "raw"
        prior_H_scaled = None
        if prior is not None:
            pH = np.asarray(prior, dtype=float)
            if pH.shape == (n, n) and np.all(np.isfinite(pH)):
                prior_H_scaled = 0.5 * (pH + pH.T) * (scale ** 2)

    chosen = kind
    if chosen == "auto":
        if m <= n + 1 or ident["curvature_rank"] == 0:
            chosen = "linear"
        elif extreme:
            chosen = "quadratic"
        elif m < p_full and not noisy:
            chosen = "mfn"
        else:
            chosen = "quadratic"

    val_err: float | None = None
    if chosen == "linear":
        A = np.column_stack([np.ones(m), Z])
        theta, *_ = np.linalg.lstsq(A, y_fit, rcond=None)
        c_val = float(theta[0])
        g_scaled = theta[1:]
        H_scaled = np.zeros((n, n), dtype=float)
        spread = float(np.std(y_fit))
        if m > n + 1 and spread > 0.0:
            try:
                u, s_sv, _ = np.linalg.svd(A, full_matrices=False)
                r_eff = int(np.sum(s_sv > max(A.shape) * np.finfo(float).eps * s_sv[0] * 1e3))
                hat = np.sum(u[:, :r_eff] ** 2, axis=1)
                resid = A @ theta - y_fit
                keep = hat < 1.0 - 1e-6
                if np.sum(keep) >= 2:
                    val_err = float(np.sqrt(np.mean((resid[keep] / (1.0 - hat[keep])) ** 2))) / spread
            except Exception:
                val_err = None
    elif chosen == "mfn":
        # Center & scale y_fit before MFN solve, then restore cleanly
        y_shift = float(np.median(y_fit))
        y_scale = max(float(np.std(y_fit - y_shift)), 1e-12)
        y_norm = (y_fit - y_shift) / y_scale
        p_norm = (prior_H_scaled / y_scale) if prior_H_scaled is not None else None
        try:
            k_mfn = min(m, p_full)
            mfn = MFNSystem(Z[:k_mfn], y_norm[:k_mfn], prior_hessian=p_norm)
            res = mfn.fit()
            if res.usable and np.all(np.isfinite(res.g)) and np.all(np.isfinite(res.H)):
                c_val = y_shift + y_scale * float(res.c)
                g_scaled = y_scale * np.asarray(res.g, dtype=float)
                H_scaled = y_scale * np.asarray(res.H, dtype=float)
            else:
                c_val, g_scaled, H_scaled, val_err = _fit_ridge_quadratic(
                    Z, y_fit, ridge=1e-6, prior_H_scaled=prior_H_scaled
                )
        except Exception:
            c_val, g_scaled, H_scaled, val_err = _fit_ridge_quadratic(
                Z, y_fit, ridge=1e-6, prior_H_scaled=prior_H_scaled
            )
    else:
        ridge = 1e-4 if (noisy or extreme) else 1e-8
        huber = 2 if extreme else 0
        c_val, g_scaled, H_scaled, val_err = _fit_ridge_quadratic(
            Z, y_fit, ridge=ridge, prior_H_scaled=prior_H_scaled, huber_passes=huber
        )

    g_phys = g_scaled / scale
    H_phys = H_scaled / (scale ** 2)
    H_phys = 0.5 * (H_phys + H_phys.T)

    if ident["affine_rank"] < n:
        label = "affine-deficient"
    elif extreme:
        label = "asinh-robust"
    elif chosen == "linear" or ident["curvature_rank"] == 0:
        label = "linear-only"
    elif ident["curvature_rank"] < p_quad or not ident["cross_terms_identified"]:
        label = "curvature-uncertain"
    else:
        label = "curvature-supported"

    return LocalModel(
        center=c_vec,
        c=c_val,
        g=g_phys,
        H=H_phys,
        scale=scale,
        kind=chosen,
        points_used=m,
        rank=ident["affine_rank"],
        curvature_rank=ident["curvature_rank"],
        curvature_total=p_quad,
        cross_terms_identified=ident["cross_terms_identified"],
        condition=ident["affine_cond"] if chosen == "linear" else ident["quad_cond"],
        validation_error=val_err,
        evidence_label=label,
        response_transform=resp_transform,
        transform_scale=s_tr,
        dynamic_range=dyn_range,
    )


def _quad_feature_row(z: np.ndarray) -> np.ndarray:
    n = z.shape[0]
    rt2 = math.sqrt(2.0)
    feats = [1.0]
    feats.extend(z.tolist())
    feats.extend((0.5 * (z ** 2)).tolist())
    for i in range(n):
        for j in range(i + 1, n):
            feats.append(0.5 * rt2 * float(z[i] * z[j]))
    return np.array(feats, dtype=float)


def geometry(
    snapshot: LedgerSnapshot,
    center: Any = None,
    radius: float | None = None,
    *,
    count: int = 1,
    seed: int = 0,
) -> list[np.ndarray]:
    """Propose ``count`` rotation-equivariant geometry-improving points around ``center``."""
    record_call("primitives.geometry")
    n = snapshot.dimension
    count = max(0, int(count))
    if count == 0:
        return []
    if center is None:
        best = snapshot.best_or_none()
        c_vec = best[0] if best is not None else snapshot.x0.copy()
    else:
        c_vec = np.asarray(center, dtype=float).reshape(n).copy()

    Xu, Fu, _ = snapshot.distinct_valid(aggregate="mean")
    X_loc, _, scale = _select_local_points(Xu, Fu, c_vec, radius, max_points=max(3 * n + 6, n * (n + 1)))
    Z_cur = (X_loc - c_vec[None, :]) / scale if X_loc.shape[0] else np.zeros((0, n), dtype=float)
    rng = np.random.default_rng(int(seed))
    proposed: list[np.ndarray] = []

    for _ in range(count):
        if Z_cur.shape[0] == 0:
            v = rng.normal(size=n)
            v /= max(float(np.linalg.norm(v)), 1e-15)
            z_next = v
        else:
            _, s, vt = np.linalg.svd(Z_cur, full_matrices=True)
            tol = max(Z_cur.shape) * np.finfo(float).eps * (s[0] if s.size else 1.0) * 1e3
            rank = int(np.sum(s > tol)) if s.size else 0
            if rank < n:
                null_basis = vt[rank:]
                coeff = rng.normal(size=null_basis.shape[0])
                v = null_basis.T @ coeff
                v /= max(float(np.linalg.norm(v)), 1e-15)
                z_next = v
            else:
                A = np.vstack([_quad_feature_row(row) for row in Z_cur])
                _, sa, vta = np.linalg.svd(A, full_matrices=False)
                tola = max(A.shape) * np.finfo(float).eps * (sa[0] if sa.size else 1.0) * 1e3
                ra = int(np.sum(sa > tola)) if sa.size else 0
                Qa = vta[:ra]

                _, _, vp = np.linalg.svd(Z_cur, full_matrices=True)
                cand_list = []
                for i in range(n):
                    cand_list.append(vp[i])
                    cand_list.append(-vp[i])
                    for j in range(i + 1, n):
                        for s1 in (1.0, -1.0):
                            for s2 in (1.0, -1.0):
                                cand_list.append((s1 * vp[i] + s2 * vp[j]) / math.sqrt(2.0))
                for _k in range(max(24, 6 * n)):
                    v_rnd = rng.normal(size=n)
                    v_rnd /= max(float(np.linalg.norm(v_rnd)), 1e-15)
                    cand_list.append(v_rnd)

                best_score = -1.0
                z_next = cand_list[0]
                for cand in cand_list:
                    min_dist = float(np.min(np.linalg.norm(Z_cur - cand[None, :], axis=1)))
                    if min_dist < 0.15:
                        continue
                    phi = _quad_feature_row(cand)
                    resid = phi - Qa.T @ (Qa @ phi) if ra > 0 else phi
                    score = float(np.linalg.norm(resid)) + 0.05 * min(min_dist, 2.0)
                    if score > best_score:
                        best_score = score
                        z_next = cand

        Z_cur = np.vstack([Z_cur, z_next[None, :]]) if Z_cur.shape[0] else z_next[None, :]
        proposed.append(c_vec + scale * z_next)

    return proposed


@dataclass(frozen=True)
class Proposal:
    """One step proposed by ``TrustRegion.ask()``."""

    x: np.ndarray
    kind: str  # "geometry" | "model_step"
    radius: float
    predicted_reduction: float | None = None
    step_norm: float = 0.0
    response_transform: str = "raw"
    transform_scale: float = 1.0
    model_credible: bool = True


class TrustRegion:
    """Stateful, one-step ask/tell trust-region proposer with zero hidden evaluations."""

    def __init__(
        self,
        snapshot: LedgerSnapshot,
        radius: float = 1.0,
        *,
        rhoend: float = 1e-6,
        seed: int = 0,
    ) -> None:
        record_call("primitives.TrustRegion")
        self._n = snapshot.dimension
        self.radius = float(radius)
        self.rhoend = float(rhoend)
        self.seed = int(seed)
        self._step_count = 0
        self._stalls = 0
        self._unreliable_misses = 0
        self._done = False
        self._H_prior: np.ndarray | None = None
        self._last_transform: str = "raw"
        self._X_list: list[np.ndarray] = []
        self._F_list: list[float] = []
        self._valid_list: list[bool] = []
        self._x0 = snapshot.x0.copy()
        self._maxfun = snapshot.maxfun
        self._obs_policy = dict(snapshot.observation_policy)
        for i in range(snapshot.X.shape[0]):
            self._X_list.append(snapshot.X[i].copy())
            self._F_list.append(float(snapshot.F[i]))
            self._valid_list.append(bool(snapshot.valid[i]))

    @property
    def done(self) -> bool:
        return bool(self._done or self.radius <= self.rhoend)

    def _current_snapshot(self) -> LedgerSnapshot:
        m = len(self._X_list)
        X = np.array(self._X_list, dtype=float).reshape(m, self._n) if m else np.zeros((0, self._n))
        F = np.array(self._F_list, dtype=float) if m else np.zeros(0, dtype=float)
        V = np.array(self._valid_list, dtype=bool) if m else np.zeros(0, dtype=bool)
        return LedgerSnapshot(
            X=X,
            F=F,
            valid=V,
            eval_ids=np.arange(1, m + 1, dtype=int),
            sources=("tr",) * m,
            x0=self._x0,
            maxfun=self._maxfun,
            n_used=m,
            remaining=max(0, self._maxfun - m),
            ledger_version=m,
            observation_policy=self._obs_policy,
        )

    def ask(self) -> Proposal:
        """Return the next candidate point without calling ``fun``."""
        record_call("primitives.TrustRegion.ask")
        enter_internal()
        try:
            return self._ask_impl()
        finally:
            exit_internal()

    def _ask_impl(self) -> Proposal:
        snap = self._current_snapshot()
        best = snap.best_or_none()
        center = best[0] if best is not None else self._x0.copy()
        model = fit(snap, center=center, radius=self.radius, kind="auto", prior=self._H_prior)

        # Clear stale Hessian prior if response scale mode switched
        if model.response_transform != self._last_transform:
            self._H_prior = None
            self._last_transform = model.response_transform

        # Build minimal affine span first (n+1 sites total)
        if model.rank < self._n:
            pts = geometry(snap, center=center, radius=self.radius, count=1, seed=self.seed + self._step_count)
            sn = float(np.linalg.norm(pts[0] - center))
            return Proposal(x=pts[0], kind="geometry", radius=self.radius, step_norm=sn)

        step = model.step(self.radius)
        pred = model.predicted_reduction(step)
        step_norm = float(np.linalg.norm(step))
        cand = center + step

        # Accept ANY finite, positive-reduction, numerically distinct model step
        # (missing cross terms alone never block descent!)
        distinct_tol = 1e-12 * (1.0 + float(np.linalg.norm(center)))
        is_distinct = (
            snap.X.shape[0] == 0
            or float(np.min(np.linalg.norm(snap.X - cand[None, :], axis=1))) > distinct_tol
        )
        if (
            np.all(np.isfinite(cand))
            and math.isfinite(pred)
            and pred > 0.0
            and step_norm > distinct_tol
            and is_distinct
        ):
            if model.response_transform == "raw" and np.all(np.isfinite(model.H)) and model.curvature_rank > 0:
                self._H_prior = model.H.copy()
            credible = bool(model.evidence_label == "curvature-supported")
            return Proposal(
                x=cand,
                kind="model_step",
                radius=self.radius,
                predicted_reduction=pred,
                step_norm=step_norm,
                response_transform=model.response_transform,
                transform_scale=model.transform_scale,
                model_credible=credible,
            )

        # Model step could not produce a distinct descent -> improve geometry or shrink
        if model.curvature_rank < model.curvature_total:
            pts = geometry(snap, center=center, radius=self.radius, count=1, seed=self.seed + self._step_count)
            sn = float(np.linalg.norm(pts[0] - center))
            return Proposal(x=pts[0], kind="geometry", radius=self.radius, step_norm=sn)
        self.radius *= 0.5
        if self.radius <= self.rhoend:
            self._done = True
        pts = geometry(snap, center=center, radius=max(self.radius, self.rhoend), count=1, seed=self.seed + self._step_count)
        sn = float(np.linalg.norm(pts[0] - center))
        return Proposal(x=pts[0], kind="geometry", radius=self.radius, step_norm=sn)

    def tell(self, proposal: Proposal, value: float) -> dict[str, Any]:
        """Record an observed evaluation and update trust-region radius cleanly.

        A strict improvement NEVER halves the radius even if an unreliable model
        overpredicted the reduction.
        """
        snap_before = self._current_snapshot()
        best_before = snap_before.best_or_none()
        f_before = best_before[1] if best_before is not None else math.inf
        valid = value is not None and math.isfinite(float(value))
        val_f = float(value) if valid else math.nan

        self._X_list.append(np.asarray(proposal.x, dtype=float).copy())
        self._F_list.append(val_f)
        self._valid_list.append(valid)
        self._step_count += 1

        improved = bool(valid and val_f < f_before)
        ratio: float | None = None
        if not valid:
            self.radius *= 0.5
            self._stalls += 1
        elif proposal.kind == "model_step" and proposal.predicted_reduction and proposal.predicted_reduction > 0:
            # Compute actual reduction in matching units (raw or asinh)
            if proposal.response_transform == "asinh" and math.isfinite(f_before):
                s_tr = max(1e-12, float(proposal.transform_scale))
                actual = math.asinh(f_before / s_tr) - math.asinh(val_f / s_tr)
            else:
                actual = f_before - val_f
            ratio = float(actual / proposal.predicted_reduction)
            if improved:
                self._stalls = 0
                self._unreliable_misses = 0
                on_boundary = proposal.step_norm >= 0.8 * proposal.radius
                if on_boundary and proposal.model_credible and ratio >= 0.7:
                    self.radius = min(self.radius * 1.5, 1e6)
                # Otherwise hold radius — NEVER punish a strict improvement!
            else:
                self._stalls += 1
                if proposal.model_credible:
                    self.radius *= 0.5
                else:
                    self._unreliable_misses += 1
                    if self._unreliable_misses >= 2:
                        self.radius *= 0.5
                        self._unreliable_misses = 0
        else:
            if improved:
                self._stalls = 0
                self._unreliable_misses = 0
            else:
                self._stalls += 1
                if self._stalls >= 2 * self._n + 2:
                    self.radius *= 0.5
                    self._stalls = 0

        if self.radius <= self.rhoend:
            self._done = True
        return {"improved": improved, "ratio": ratio, "radius": self.radius, "done": self.done}

    def state_dict(self) -> dict[str, Any]:
        return {
            "radius": float(self.radius),
            "rhoend": float(self.rhoend),
            "seed": int(self.seed),
            "step_count": int(self._step_count),
            "stalls": int(self._stalls),
            "unreliable_misses": int(self._unreliable_misses),
            "done": bool(self._done),
            "last_transform": self._last_transform,
            "H_prior": self._H_prior.tolist() if self._H_prior is not None else None,
        }

    @classmethod
    def from_state(cls, state: dict[str, Any], snapshot: LedgerSnapshot) -> "TrustRegion":
        tr = cls(
            snapshot,
            radius=float(state["radius"]),
            rhoend=float(state.get("rhoend", 1e-6)),
            seed=int(state.get("seed", 0)),
        )
        tr._step_count = int(state.get("step_count", 0))
        tr._stalls = int(state.get("stalls", 0))
        tr._unreliable_misses = int(state.get("unreliable_misses", 0))
        tr._done = bool(state.get("done", False))
        tr._last_transform = str(state.get("last_transform", "raw"))
        hp = state.get("H_prior")
        if hp is not None:
            tr._H_prior = np.array(hp, dtype=float)
        return tr
