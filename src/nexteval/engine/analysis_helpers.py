"""Ready-made helpers defined in every ``run_analysis`` namespace.

The analysis process executes this file's source text before the agent's
code (``engine/analysis_sandbox.py``), so it imports numpy and the standard
library only, never anything from nexteval, and reads no file. ``bind``
attaches the helpers to one ledger copy.

``fit_poly`` is a least-squares polynomial of total degree 1-4 over the
distinct valid evaluations (repeated points averaged), with its leave-one-out
error and its minimisers inside the step guard. ``suggest`` fits a quartic
and a quadratic to all of them and returns the minimisers of the better one
when it predicts held-out values. Both are numpy only, so they work where
scipy is not installed.
"""

import itertools
import math

import numpy as np

#: A fit is refused above this many coefficients: its SVD and the
#: minimisation must stay well inside the analysis CPU limit.
MAX_COEFFICIENTS = 1000
#: ``suggest`` uses a fit only when its leave-one-out RMS is at most this
#: share of the spread of the values it was fitted to; the kernel's global
#: surrogate applies the same 1% to its held-out fifth.
SUGGEST_RELATIVE_ERROR = 0.01
#: ``suggest`` caps its own fits lower than ``fit_poly`` does.
SUGGEST_MAX_COEFFICIENTS = 500
#: A fit whose leave-one-out error is at most this share of the value spread
#: reproduces the objective, so its minimisers are searched up to max_step;
#: any other fit is searched only up to ``REACH`` times the distance of its
#: farthest point from x_best, since beyond its data it extrapolates.
EXACT_RELATIVE_ERROR = 1e-9
REACH = 2.0
#: A point whose leverage is this close to 1 is interpolated by the fit and
#: tells nothing about held-out error.
_LEVERAGE_CEILING = 1.0 - 1e-8


def coefficient_count(n, degree):
    return math.comb(int(n) + int(degree), int(degree))


def _powers(n, degree):
    rows = [np.zeros(n, dtype=int)]
    for total in range(1, degree + 1):
        for combo in itertools.combinations_with_replacement(range(n), total):
            row = np.zeros(n, dtype=int)
            for index in combo:
                row[index] += 1
            rows.append(row)
    return np.array(rows, dtype=int)


def _monomials(z, powers, degree):
    """Rows of monomial values at the points ``z`` (m x n)."""

    z = np.atleast_2d(z)
    table = z[:, :, None] ** np.arange(degree + 1)[None, None, :]
    picked = table[:, np.arange(z.shape[1])[None, :], powers]
    return np.prod(picked, axis=-1)


def _same(x, other, center):
    """Two minimisers closer than 0.1% of their step from x_best test one hypothesis."""

    reach = max(float(np.linalg.norm(x - center)), float(np.linalg.norm(other - center)))
    return float(np.linalg.norm(x - other)) <= max(1e-3 * reach, 1e-10 * (1.0 + float(np.linalg.norm(x))))


def _project(x, center, radius):
    step = x - center
    norm = float(np.linalg.norm(step))
    if norm <= radius or norm == 0.0:
        return x
    return center + step * (radius / norm)


class PolyFit:
    """One least-squares polynomial; ``print(fit)`` summarises it."""

    def __init__(self, degree, points, values, ledger, label):
        n = points.shape[1]
        self.degree = int(degree)
        self.n = n
        self.label = label
        self.points_used = int(values.size)
        self._ledger = ledger
        self._reach = float(np.max(np.linalg.norm(points - ledger["x_best"], axis=1)))
        self._origin = points.mean(axis=0)
        scale = points.std(axis=0)
        self._scale = np.where(scale > 1e-14 * (1.0 + np.abs(self._origin)), scale, 1.0)
        self._powers = _powers(n, self.degree)
        design = _monomials(self._z(points), self._powers, self.degree)
        u, s, vt = np.linalg.svd(design, full_matrices=False)
        rank = int(np.sum(s > s[0] * max(design.shape) * np.finfo(float).eps)) if s.size and s[0] > 0 else 0
        u, s, vt = u[:, :rank], s[:rank], vt[:rank]
        self.coefficients = vt.T @ ((u.T @ values) / s) if rank else np.zeros(design.shape[1])
        self.rank = rank
        residual = design @ self.coefficients - values
        self.rms = float(np.sqrt(np.mean(residual ** 2)))
        leverage = np.sum(u ** 2, axis=1)
        held = leverage < _LEVERAGE_CEILING
        if int(held.sum()) >= max(3, values.size // 5):
            self.holdout_rms = float(np.sqrt(np.mean((residual[held] / (1.0 - leverage[held])) ** 2)))
        else:
            self.holdout_rms = math.inf
        self.spread = float(np.std(values))
        if self.spread > 0:
            self.relative_error = self.holdout_rms / self.spread
        else:
            self.relative_error = 0.0 if self.holdout_rms == 0 else math.inf
        if self.degree >= 2:
            self._d1 = [self._lower(self._powers, i) for i in range(n)]
        if self.degree <= 2:
            self._constant_hessian = self._hessian_at(np.zeros(n)) if self.degree == 2 else np.zeros((n, n))
        self._found = None

    # coordinates ---------------------------------------------------------
    def _z(self, x):
        return (np.asarray(x, dtype=float) - self._origin) / self._scale

    @staticmethod
    def _lower(powers, index):
        factor = powers[:, index].astype(float)
        lowered = powers.copy()
        lowered[:, index] = np.maximum(lowered[:, index] - 1, 0)
        return factor, lowered

    def _value_z(self, z):
        return _monomials(z, self._powers, self.degree) @ self.coefficients

    def _gradient_z(self, z):
        z = np.asarray(z, dtype=float)
        if self.degree == 1:
            return self.coefficients[1:1 + self.n].copy()
        out = np.empty(self.n)
        for i, (factor, lowered) in enumerate(self._d1):
            out[i] = float((_monomials(z, lowered, self.degree)[0] * factor) @ self.coefficients)
        return out

    def _hessian_at(self, z):
        n = self.n
        out = np.zeros((n, n))
        for i, (fi, li) in enumerate(self._d1):
            for j in range(i, n):
                fj, lj = self._lower(li, j)
                value = float((_monomials(z, lj, self.degree)[0] * fi * fj) @ self.coefficients)
                out[i, j] = out[j, i] = value
        return out

    def _hessian_z(self, z):
        if self.degree <= 2:
            return self._constant_hessian
        return self._hessian_at(np.asarray(z, dtype=float))

    # public --------------------------------------------------------------
    def predict(self, x):
        """The fitted value at one point (a float) or at each row of a 2-D array."""

        x = np.asarray(x, dtype=float)
        values = self._value_z(self._z(np.atleast_2d(x)))
        return float(values[0]) if x.ndim == 1 else values

    def gradient(self, x):
        return self._gradient_z(self._z(x)) / self._scale

    def hessian(self, x):
        return self._hessian_z(self._z(x)) / np.outer(self._scale, self._scale)

    def _minimise(self, start, center, radius, iterations=200):
        """Levenberg-Marquardt-damped Newton on the fit inside the ball
        (center, radius), damping in the fit's scaled coordinates."""

        metric = np.diag(1.0 / self._scale ** 2)
        x = _project(np.asarray(start, dtype=float), center, radius)
        value = self.predict(x)
        h = self.hessian(x)
        damping = 1e-3 * max(float(np.max(np.abs(np.diag(h) * self._scale ** 2))), 1e-12)
        growth = 2.0
        g = self.gradient(x)
        for _ in range(iterations):
            if not (math.isfinite(value) and np.all(np.isfinite(g))):
                break
            try:
                step = -np.linalg.solve(h + damping * metric, g)
            except np.linalg.LinAlgError:
                damping *= growth
                growth *= 2.0
                continue
            trial = _project(x + step, center, radius)
            moved = trial - x
            predicted = -float(g @ moved + 0.5 * moved @ h @ moved)
            trial_value = self.predict(trial)
            actual = value - trial_value
            if math.isfinite(trial_value) and actual > 0:
                ratio = actual / predicted if predicted > 0 else 0.0
                x, value = trial, trial_value
                g, h = self.gradient(x), self.hessian(x)
                damping *= max(1.0 / 3.0, 1.0 - (2.0 * ratio - 1.0) ** 3)
                growth = 2.0
                if float(np.linalg.norm(moved)) <= 1e-15 * (1.0 + float(np.linalg.norm(x))):
                    break
            else:
                damping *= growth
                growth *= 2.0
                if damping > 1e30:
                    break
        return x, value

    @property
    def exact(self):
        return self.relative_error <= EXACT_RELATIVE_ERROR

    def minimisers(self, count=3, radius=None):
        """Up to ``count`` distinct, not yet evaluated minimisers of the fit
        within ``radius`` of x_best that it predicts below its value at
        x_best, lowest first; each one is a numpy array, ready for
        ``candidates``. The default radius is max_step for an exact fit and
        otherwise at most twice the distance of the fit's farthest point from
        x_best."""

        ledger = self._ledger
        center = ledger["x_best"]
        if radius is None:
            radius = ledger["max_step"] if self.exact else min(ledger["max_step"], REACH * self._reach)
        radius = min(float(radius), float(ledger["max_step"]))
        if self._found is None or self._found[0] != radius:
            rng = np.random.default_rng(7919 * self.points_used + self.degree)
            starts = [center]
            near = np.linalg.norm(ledger["points"] - center, axis=1) <= radius
            inside = ledger["points"][near]
            starts += [inside[i] for i in np.argsort(ledger["point_values"][near])[:4]]
            for _ in range(8):
                direction = rng.normal(size=self.n)
                direction /= max(float(np.linalg.norm(direction)), 1e-300)
                starts.append(center + direction * radius * rng.random() ** (1.0 / self.n))
            found = [self._minimise(start, center, radius) for start in starts]
            found.sort(key=lambda item: item[1])
            self._found = (radius, found)
        evaluated = ledger["X"]
        here = self.predict(center)
        floor = here - 1e-14 * (abs(here) + self.spread)
        chosen = []
        for x, value in self._found[1]:
            if not math.isfinite(value) or float(np.linalg.norm(x - center)) > radius * (1 + 1e-12):
                continue
            if not value < floor:
                continue
            if evaluated.size and float(np.min(np.linalg.norm(evaluated - x, axis=1))) <= (
                    1e-10 * (1.0 + float(np.linalg.norm(x)))):
                continue
            if any(_same(x, other, center) for other in chosen):
                continue
            chosen.append(np.array(x))
            if len(chosen) >= count:
                break
        return chosen

    @property
    def minimiser(self):
        """The first of ``minimisers(1)``, or None."""

        found = self.minimisers(1)
        return found[0] if found else None

    def _head(self):
        return (f"degree-{self.degree} fit on {self.label}: leave-one-out RMS {self.holdout_rms:.3g} "
                f"= {self.relative_error:.3g} of the value spread {self.spread:.3g}")

    def __repr__(self):
        head = self._head()
        x = self.minimiser
        if x is None:
            return head + "; no unevaluated minimiser predicted below its value at x_best"
        distance = float(np.linalg.norm(x - self._ledger["x_best"]))
        return (head + f"; minimiser predicts {self.predict(x):.6g} (f_best {self._ledger['f_best']:.6g}) "
                f"at distance {distance:.3g} from x_best")

    __str__ = __repr__


def bind(X, F, valid, x_best, f_best, max_step):
    """The helpers for one ledger copy: ``{"fit_poly": ..., "suggest": ...}``."""

    X = np.asarray(X, dtype=float).reshape(len(F), -1) if len(F) else np.zeros((0, len(x_best)))
    F = np.asarray(F, dtype=float)
    ok = np.asarray(valid, dtype=bool) & np.isfinite(F) & np.all(np.isfinite(X), axis=1)
    points, inverse = (np.unique(X[ok], axis=0, return_inverse=True) if ok.any()
                       else (np.zeros((0, X.shape[1])), np.zeros(0, dtype=int)))
    inverse = np.asarray(inverse).reshape(-1)
    values = (np.bincount(inverse, weights=F[ok], minlength=len(points)) / np.bincount(inverse, minlength=len(points))
              if len(points) else np.zeros(0))
    ledger = {"X": X, "points": points, "point_values": values,
              "x_best": np.asarray(x_best, dtype=float), "f_best": float(f_best),
              "max_step": float(max_step)}
    n = points.shape[1]

    def fit_poly(degree=2, nearest=None):
        """Least-squares polynomial of total ``degree`` (1-4) on the distinct
        valid evaluations, or on the ``nearest`` of them to x_best. Returns a
        fit: print it; .predict(x), .gradient(x), .hessian(x),
        .relative_error (leave-one-out RMS / value spread), .minimisers(k)."""

        if isinstance(degree, bool) or int(degree) != degree or not 1 <= int(degree) <= 4:
            raise ValueError("degree must be 1, 2, 3 or 4")
        degree = int(degree)
        need = coefficient_count(n, degree)
        if need > MAX_COEFFICIENTS:
            raise ValueError(f"a degree-{degree} polynomial in {n} variables has {need} coefficients; "
                             f"at most {MAX_COEFFICIENTS} are fitted")
        use_points, use_values = points, values
        label = f"all {len(points)} distinct valid points"
        if nearest is not None:
            k = int(nearest)
            distance = np.linalg.norm(points - ledger["x_best"], axis=1)
            keep = np.argsort(distance, kind="stable")[:max(k, 0)]
            use_points, use_values = points[keep], values[keep]
            label = f"the {len(keep)} valid points nearest x_best"
        if len(use_values) <= need:
            raise ValueError(f"a degree-{degree} polynomial in {n} variables has {need} coefficients and "
                             f"needs more than {need} distinct valid points; {len(use_values)} are available "
                             "(use a lower degree or more points)")
        return PolyFit(degree, use_points, use_values, ledger, label)

    def suggest(count=3, verbose=True, max_error=SUGGEST_RELATIVE_ERROR):
        """Fit a quartic and a quadratic to all distinct valid evaluations
        (each when there are more points than coefficients), print both, and
        return up to ``count`` minimisers of the one with the lower
        relative_error when that is at most ``max_error`` (default 0.01); an
        empty list otherwise."""

        count = max(0, int(count))
        max_error = float(max_error)
        lines = [f"suggest: {len(points)} distinct valid points, f_best {ledger['f_best']:.6g}"]
        fits = []
        for degree in (4, 2):
            need = coefficient_count(n, degree)
            if need > SUGGEST_MAX_COEFFICIENTS or len(points) <= need:
                lines.append(f"  degree {degree}: {need} coefficients, {len(points)} points -- not fitted")
                continue
            fits.append(fit_poly(degree))
        fits.sort(key=lambda fit: fit.relative_error)
        chosen = []
        for rank, fit in enumerate(fits):
            if rank == 0 and fit.relative_error <= max_error:
                chosen = fit.minimisers(count)
                lines.append("  " + repr(fit))
            elif fit.relative_error > max_error:
                lines.append("  " + fit._head() + f" -- above {max_error:g}: not predictive, not used")
            else:
                lines.append("  " + fit._head() + " -- the other fit predicts better, not used")
        lines.append(f"suggest returns {len(chosen)} candidate(s)")
        if verbose:
            print("\n".join(lines))
        return chosen

    return {"fit_poly": fit_poly, "suggest": suggest}
