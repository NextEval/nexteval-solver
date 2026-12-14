"""Derivative-free one-dimensional search along a fixed direction.

A campaign evaluates ``f(x + t u)`` for the ``t`` this helper proposes; the
helper only ever sees the ``(t, f)`` pairs already paid for. Bracketing by
step doubling, then safeguarded parabolic interpolation on the best triple,
with a golden-section fallback when the parabola is useless (flat, points
too close, or the minimiser lands outside the bracket). Deterministic.

``t = 0`` is the incumbent and is always present with its known value, so the
first proposal costs one evaluation and every later one is chosen from at
least two values.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

_GOLDEN = 0.5 * (3.0 - np.sqrt(5.0))


@dataclass
class LineSearch:
    initial_step: float
    max_step: float
    min_step: float
    expansion: float = 2.0
    samples: list[tuple[float, float]] = field(default_factory=list)
    stop_reason: str | None = None
    #: Shrinks tried after both first probes failed; one at most, so a line
    #: with no descent costs a handful of evaluations, never a budget.
    shrinks: int = 0
    max_shrinks: int = 1

    def observe(self, t: float, value: float) -> None:
        self.samples.append((float(t), float(value)))

    def best(self) -> tuple[float, float]:
        return min(self.samples, key=lambda item: item[1])

    def _value_at(self, t: float) -> float | None:
        for sample_t, value in self.samples:
            if abs(sample_t - t) <= 1e-12 * max(1.0, abs(t)):
                return value
        return None

    def _too_close(self, t: float) -> bool:
        return any(abs(t - s) < self.min_step for s, _ in self.samples)

    def propose(self) -> float | None:
        """The next ``t`` to evaluate, or ``None`` when the search is over."""

        if self.stop_reason is not None:
            return None
        if not self.samples:
            self.stop_reason = "no incumbent value"
            return None
        base = self._value_at(0.0)
        if base is None:
            self.stop_reason = "no incumbent value"
            return None
        positive = sorted((t, v) for t, v in self.samples if t > 0.0)
        negative = sorted(((-t, v) for t, v in self.samples if t < 0.0), key=lambda item: item[0])
        if not positive and not negative:
            return float(min(self.initial_step, self.max_step))

        best_t, best_v = self.best()
        # Phase 1: bracket by doubling on whichever side is descending.
        for side, series in (("+", positive), ("-", negative)):
            if not series:
                continue
            values = [base] + [v for _, v in series]
            steps = [0.0] + [t for t, _ in series]
            # Still descending at the outermost sample: extend.
            if values[-1] < values[-2] and len(series) == len([1 for a, b in zip(values, values[1:]) if b < a]):
                nxt = min(steps[-1] * self.expansion, self.max_step)
                if nxt > steps[-1] * 1.05 and not self._too_close(nxt if side == "+" else -nxt):
                    return nxt if side == "+" else -nxt
                self.stop_reason = "reached the maximum step"
                return None
        # First forward step failed and the other side is untried: try it.
        if positive and not negative and positive[0][1] >= base:
            t = -min(positive[0][0], self.max_step)
            if not self._too_close(t):
                return t
        # Both first steps failed: shrink once, then give up.
        if positive and negative and positive[0][1] >= base and negative[0][1] >= base:
            smallest = min(positive[0][0], negative[0][0])
            if (
                self.shrinks < self.max_shrinks
                and smallest * 0.25 >= self.min_step
                and self._value_at(smallest * 0.25) is None
            ):
                self.shrinks += 1
                return smallest * 0.25
            self.stop_reason = "no descent along the direction"
            return None
        # Phase 2: refine the bracket around the best sample.
        ordered = sorted(self.samples, key=lambda item: item[0])
        index = [i for i, (t, _) in enumerate(ordered) if t == best_t][0]
        if index == 0 or index == len(ordered) - 1:
            self.stop_reason = "best point is on the edge of the sampled range"
            return None
        (t0, f0), (t1, f1), (t2, f2) = ordered[index - 1], ordered[index], ordered[index + 1]
        width = t2 - t0
        if width < 2.0 * self.min_step:
            self.stop_reason = "bracket narrower than the minimum step"
            return None
        denominator = (t1 - t0) * (f1 - f2) - (t1 - t2) * (f1 - f0)
        candidate = None
        if abs(denominator) > 1e-300:
            numerator = (t1 - t0) ** 2 * (f1 - f2) - (t1 - t2) ** 2 * (f1 - f0)
            candidate = t1 - 0.5 * numerator / denominator
        if (
            candidate is None
            or not np.isfinite(candidate)
            or candidate <= t0 + self.min_step
            or candidate >= t2 - self.min_step
            or self._too_close(candidate)
        ):
            # Golden-section step into the larger sub-interval.
            if (t2 - t1) > (t1 - t0):
                candidate = t1 + _GOLDEN * (t2 - t1)
            else:
                candidate = t1 - _GOLDEN * (t1 - t0)
            if self._too_close(candidate):
                self.stop_reason = "bracket exhausted"
                return None
        return float(candidate)
