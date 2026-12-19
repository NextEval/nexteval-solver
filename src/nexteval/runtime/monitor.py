"""Silent, zero-FE, scale-aware diagnostic monitor for workspace agents (Solver 2.0 RC2).

Design rules:
- Silent by default: never auto-prints or prescribes strategies.
- Compact one-line default report (zero anchoring: no TR_df/cross_terms spam);
  full geometry, identifiability, and OOS metrics available in ``.data`` and
  via ``monitor.report(details=True)``.
- Scale-aware noise: displays relative pooled within-site noise ``sigma_rel``
  (plus local absolute estimate in ``.data``) and guards extreme dynamic ranges
  ``D >= 1e3`` so 1e10 outliers never poison diagnostics.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from nexteval.runtime.ledger import Ledger, LedgerSnapshot
from nexteval.runtime.telemetry import enter_internal, exit_internal, record_call
from nexteval.runtime.primitives import (
    EXTREME_SCALE_THRESHOLD,
    _select_local_points,
    analyze_identifiability,
    fit,
    local_dynamic_range,
    replicates,
)


def _robust_spread(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    if finite.size < 2:
        return 0.0
    q75, q25 = np.percentile(finite, [75, 25])
    iqr = float(q75 - q25)
    if iqr > 0.0:
        return iqr
    return float(np.max(finite) - np.min(finite))


def _causal_oos_error(snapshot: LedgerSnapshot, *, max_checks: int = 8) -> tuple[float | None, int]:
    ok = np.flatnonzero(snapshot.valid & np.isfinite(snapshot.F))
    n = snapshot.dimension
    if ok.size < n + 3:
        return None, 0

    seen: set[bytes] = set()
    uniq_idx: list[int] = []
    for i in ok:
        key = np.ascontiguousarray(snapshot.X[i], dtype=np.float64).tobytes()
        if key not in seen:
            seen.add(key)
            uniq_idx.append(int(i))
    if len(uniq_idx) < n + 3:
        return None, 0

    test_positions = uniq_idx[-min(max_checks, len(uniq_idx) - (n + 2)) :]
    sq_errs = []
    actuals = []
    for pos in test_positions:
        prefix = LedgerSnapshot(
            X=snapshot.X[:pos],
            F=snapshot.F[:pos],
            valid=snapshot.valid[:pos],
            eval_ids=snapshot.eval_ids[:pos],
            sources=snapshot.sources[:pos],
            x0=snapshot.x0,
            maxfun=snapshot.maxfun,
            n_used=pos,
            remaining=max(0, snapshot.maxfun - pos),
            ledger_version=pos,
            observation_policy=snapshot.observation_policy,
        )
        x_q = snapshot.X[pos]
        y_q = float(snapshot.F[pos])
        try:
            m = fit(prefix, center=x_q, radius=None, kind="auto")
            if m.points_used >= n + 1:
                pred = float(m.predict(x_q))
                if math.isfinite(pred):
                    sq_errs.append((pred - y_q) ** 2)
                    actuals.append(y_q)
        except Exception:
            continue
    if not sq_errs:
        return None, 0
    spread = _robust_spread(snapshot.F[ok[-max(len(actuals) + n + 1, 2 * n) :]])
    if spread <= 0.0:
        return None, len(sq_errs)
    rmse = math.sqrt(float(np.mean(sq_errs)))
    return float(rmse / spread), len(sq_errs)


@dataclass(frozen=True)
class MonitorReport:
    """Compact factual summary paired with full structured ``.data``."""

    text: str
    data: dict[str, Any]

    def __str__(self) -> str:
        return self.text

    def __repr__(self) -> str:
        return self.text


class Monitor:
    """Read-only, version-cached diagnostic monitor over a workspace ``Ledger``."""

    def __init__(self, ledger: Ledger) -> None:
        self._ledger = ledger
        self._cache: dict[tuple[Any, ...], MonitorReport] = {}
        self.report_calls: int = 0

    def report(
        self,
        *,
        center: Any = None,
        radius: float | None = None,
        window: int | None = None,
        details: bool = False,
        snapshot: LedgerSnapshot | None = None,
    ) -> MonitorReport:
        """Compute factual monitoring metrics (0 extra objective evaluations)."""
        self.report_calls += 1
        record_call("monitor.report_details" if details else "monitor.report")
        enter_internal()
        try:
            return self._report_impl(center=center, radius=radius, window=window, details=details, snapshot=snapshot)
        finally:
            exit_internal()

    def _report_impl(
        self,
        *,
        center: Any = None,
        radius: float | None = None,
        window: int | None = None,
        details: bool = False,
        snapshot: LedgerSnapshot | None = None,
    ) -> MonitorReport:
        snap = snapshot if snapshot is not None else self._ledger.snapshot()
        c_key = None if center is None else tuple(float(v) for v in np.asarray(center, dtype=float).ravel())
        cache_key = (snap.ledger_version, c_key, radius, window, bool(details))
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        n = snap.dimension
        used = snap.n_used
        maxfun = snap.maxfun
        win = max(n, int(window)) if window is not None else max(n, 4)

        ok_idx = np.flatnonzero(snap.valid & np.isfinite(snap.F))
        invalid_count = int(snap.X.shape[0] - ok_idx.size)
        if ok_idx.size > 0:
            best_pos = int(ok_idx[int(np.argmin(snap.F[ok_idx]))])
            x_best = snap.X[best_pos]
            f_best = float(snap.F[best_pos])
            best_so_far = math.inf
            last_imp_idx = -1
            hist_best = []
            for idx in range(snap.X.shape[0]):
                if snap.valid[idx] and math.isfinite(float(snap.F[idx])):
                    v = float(snap.F[idx])
                    if v < best_so_far:
                        best_so_far = v
                        last_imp_idx = idx
                hist_best.append(best_so_far)
            stale = (snap.X.shape[0] - 1 - last_imp_idx) if last_imp_idx >= 0 else snap.X.shape[0]
            prev_idx = max(0, len(hist_best) - 1 - win)
            f_prev = hist_best[prev_idx]
            recent_spread = _robust_spread(snap.F[ok_idx[-max(win, 2 * n) :]])
            gain_norm = float((f_prev - f_best) / recent_spread) if (math.isfinite(f_prev) and recent_spread > 0.0) else 0.0
        else:
            x_best = snap.x0
            f_best = math.nan
            stale = snap.X.shape[0]
            gain_norm = 0.0

        rep = replicates(snap)
        unique_valid = int(rep.X.shape[0])
        exact_repeats = int(ok_idx.size - unique_valid)
        c_vec = x_best if center is None else np.asarray(center, dtype=float).reshape(n)
        X_loc, F_loc, scale = _select_local_points(rep.X, rep.mean, c_vec, radius, max_points=max(2 * n * (n + 1), 16))
        dyn_range = local_dynamic_range(F_loc)
        extreme_scale = bool(dyn_range >= EXTREME_SCALE_THRESHOLD)

        near_dup_tol = 1e-3 * max(scale, 1e-12)
        near_dups = 0
        if unique_valid >= 2:
            for i in range(min(unique_valid, 256)):
                dists = np.linalg.norm(rep.X[i + 1 :] - rep.X[i], axis=1)
                if dists.size and float(np.min(dists)) <= near_dup_tol:
                    near_dups += 1

        offsets = X_loc - c_vec[None, :] if X_loc.shape[0] else np.zeros((0, n), dtype=float)
        ident = analyze_identifiability(offsets, scale)

        cache_on = bool(snap.observation_policy.get("cache_evaluations", False))
        # Noise display: scale-normalized relative sigma (never claim 0 noise on df < 2 or cache_on)
        if not cache_on and rep.sigma_rel is not None and rep.degrees_of_freedom >= 2:
            sigma_rel_str = f"{rep.sigma_rel:.2g}(df={rep.degrees_of_freedom})"
            sigma_abs_local = float(rep.sigma_rel * max(1.0, abs(f_best))) if math.isfinite(f_best) else None
        else:
            sigma_rel_str = f"?(df={rep.degrees_of_freedom})"
            sigma_abs_local = None

        # Expensive model diagnostics: skipped on raw under extreme_scale; computed lazily or when details=True
        oos_err: float | None = None
        oos_n = 0
        pred_red: float | None = None
        step_norm: float | None = None
        model_kind: str | None = None
        evidence_label: str = "extreme-scale" if extreme_scale else "deferred"
        skip_reason: str | None = "extreme_scale" if extreme_scale else None

        if not extreme_scale:
            model = fit(snap, center=c_vec, radius=scale, kind="auto")
            tr_step = model.step(scale)
            step_norm = float(np.linalg.norm(tr_step))
            pr = float(model.predicted_reduction(tr_step)) if model.points_used >= 2 else None
            pred_red = pr if (pr is not None and math.isfinite(pr)) else None
            model_kind = model.kind
            evidence_label = model.evidence_label
            if details:
                oos_err, oos_n = _causal_oos_error(snap)

        best_str = f"{f_best:.4g}" if math.isfinite(f_best) else "none"
        line1 = (
            f"FE {used}/{maxfun} | best {best_str} | stale {stale} | "
            f"unique {unique_valid} | invalid {invalid_count} | sigma_rel {sigma_rel_str}"
        )
        if extreme_scale:
            line1 += f" | extreme_scale(D={dyn_range:.1g})"

        lines = [line1]
        if details:
            kappa_str = f"{ident['affine_cond']:.2g}" if math.isfinite(ident["affine_cond"]) else "inf"
            cross_str = "ok" if ident["cross_terms_identified"] else f"unresolved({ident['cross_rank']}/{ident['cross_total']})"
            oos_str = f"{oos_err:.2g}(m={oos_n})" if oos_err is not None else (f"skipped:{skip_reason}" if skip_reason else "n/a")
            tr_str = f"{pred_red:.2g}" if pred_red is not None else (f"skipped:{skip_reason}" if skip_reason else "n/a")
            lines.append(
                f"local r={scale:.2g} | affine {ident['affine_rank']}/{n} | kappa={kappa_str} | "
                f"quad {ident['curvature_rank']}/{ident['curvature_total']} | cross {cross_str}"
            )
            lines.append(
                f"repeats {exact_repeats} | near_dup {near_dups} | oos_err {oos_str} | "
                f"TR_df~{tr_str} | {evidence_label}"
            )

        data = {
            "budget": {"used": used, "maxfun": maxfun, "remaining": snap.remaining, "used_over_n": used / max(1, n), "best": f_best if math.isfinite(f_best) else None},
            "progress": {"stale": stale, "window": win, "normalized_gain": gain_norm},
            "sampling": {"unique_valid": unique_valid, "exact_repeats": exact_repeats, "near_duplicates": near_dups, "near_dup_tol": near_dup_tol, "invalid": invalid_count},
            "noise": {
                "sigma_rel": rep.sigma_rel,
                "sigma_abs_local": sigma_abs_local,
                "pooled_sigma": rep.pooled_sigma,
                "degrees_of_freedom": rep.degrees_of_freedom,
                "replicated_sites": rep.replicated_sites,
                "cache_evaluations": cache_on,
            },
            "scale": {"dynamic_range": dyn_range, "extreme_scale": extreme_scale},
            "geometry": {"local_radius": scale, **ident},
            "credibility": {"oos_rel_error": oos_err, "oos_samples": oos_n, "skipped_reason": skip_reason},
            "opportunity": {"predicted_reduction": pred_red, "step_norm": step_norm, "model_kind": model_kind, "evidence_label": evidence_label, "skipped_reason": skip_reason},
        }
        rep_obj = MonitorReport(text="\n".join(lines), data=data)
        self._cache[cache_key] = rep_obj
        return rep_obj
