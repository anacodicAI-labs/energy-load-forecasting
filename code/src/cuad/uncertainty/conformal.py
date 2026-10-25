from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterator
from typing import NamedTuple

import numpy as np

from cuad.data.schemas import Interval


class StreamPoint(NamedTuple):
    point: float
    spread: float
    y_true: float | None = None


def fit_split_conformal(
    point_cal: list[float],
    spread_cal: list[float],
    y_cal: list[float],
    alpha: float,
) -> float:
    scores = []
    for p, s, y in zip(point_cal, spread_cal, y_cal):
        s = max(s, 1e-6)
        scores.append(abs(y - p) / s)
    if not scores:
        return 1.0
    n = len(scores)
    q_level = math.ceil((n + 1) * (1 - alpha)) / n
    q_level = min(max(q_level, 0.0), 1.0)
    return float(np.quantile(scores, q_level))


def apply_interval(point: list[float], spread: list[float], q_hat: float, *, alpha: float = 0.1) -> Interval:
    lo = [p - q_hat * s for p, s in zip(point, spread)]
    hi = [p + q_hat * s for p, s in zip(point, spread)]
    return Interval(alpha=alpha, lo=lo, hi=hi, q_hat=q_hat)


def adaptive_conformal_step(alpha_t: float, err: int, target_alpha: float, gamma: float) -> float:
    return float(np.clip(alpha_t + gamma * (target_alpha - err), 0.001, 0.5))


def fit_constant_width(point_cal: list[float], y_cal: list[float], alpha: float) -> float:
    scores = [abs(y - p) for p, y in zip(point_cal, y_cal)]
    if not scores:
        return 1.0
    n = len(scores)
    q_level = math.ceil((n + 1) * (1 - alpha)) / n
    q_level = min(max(q_level, 0.0), 1.0)
    return float(np.quantile(scores, q_level))


def apply_constant_width(point: list[float], q_hat: float, *, alpha: float = 0.1) -> Interval:
    lo = [p - q_hat for p in point]
    hi = [p + q_hat for p in point]
    return Interval(alpha=alpha, lo=lo, hi=hi, q_hat=q_hat)


def fit_two_sided(
    point_cal: list[float],
    spread_cal: list[float],
    y_cal: list[float],
    alpha: float,
) -> tuple[float, float]:
    lower_scores = []
    upper_scores = []
    for p, s, y in zip(point_cal, spread_cal, y_cal):
        s = max(s, 1e-6)
        lower_scores.append((p - y) / s)
        upper_scores.append((y - p) / s)
    n = max(len(lower_scores), 1)
    q_level = math.ceil((n + 1) * (1 - alpha / 2)) / n
    q_level = min(max(q_level, 0.0), 1.0)
    q_lo = float(np.quantile(lower_scores, q_level)) if lower_scores else 1.0
    q_hi = float(np.quantile(upper_scores, q_level)) if upper_scores else 1.0
    return q_lo, q_hi


def apply_two_sided(
    point: list[float],
    spread: list[float],
    q_lo: float,
    q_hi: float,
    *,
    alpha: float = 0.1,
) -> Interval:
    lo = [p - q_lo * s for p, s in zip(point, spread)]
    hi = [p + q_hi * s for p, s in zip(point, spread)]
    return Interval(alpha=alpha, lo=lo, hi=hi, q_hat=(q_lo + q_hi) / 2)


def adaptive_conformal(
    stream: list[StreamPoint],
    alpha: float,
    gamma: float = 0.005,
    *,
    delay: int = 0,
) -> Iterator[Interval]:
    """Adaptive conformal inference (Gibbs & Candes 2021), one interval per point.

    ``delay`` is how many later points are issued before a point's label is
    observed; 0 means it is known before the next point is issued.
    """
    alpha_t = alpha
    q_hat = 1.0
    cal_scores: list[float] = []
    pending: deque[tuple[float, float, StreamPoint]] = deque()
    for pt in stream:
        # An online interval can only depend on labels already observed, so
        # update on those first, then issue this point's interval.
        while len(pending) > delay:
            lo_p, hi_p, seen = pending.popleft()
            if seen.y_true is None:
                continue
            if cal_scores:
                err = 1 if not (lo_p <= seen.y_true <= hi_p) else 0
                alpha_t = adaptive_conformal_step(alpha_t, err, alpha, gamma)
            score = abs(seen.y_true - seen.point) / max(seen.spread, 1e-6)
            cal_scores.append(score)
            n = len(cal_scores)
            q_level = math.ceil((n + 1) * (1 - alpha_t)) / n
            q_level = min(max(q_level, 0.0), 1.0)
            q_hat = float(np.quantile(cal_scores, q_level))
        lo = pt.point - q_hat * pt.spread
        hi = pt.point + q_hat * pt.spread
        yield Interval(alpha=1 - alpha_t, lo=[lo], hi=[hi], q_hat=q_hat)
        pending.append((lo, hi, pt))


def aci_by_lead(
    cal: tuple[list[float], list[float], list[float]],
    test: tuple[list[float], list[float], list[float]],
    horizon: int,
    step: int,
    alpha: float,
    gamma: float = 0.005,
) -> tuple[list[float], list[float]]:
    """ACI over rolling-origin forecasts, one stream per lead time.

    ``cal`` and ``test`` are (point, spread, y_true) concatenated as
    ``horizon``-long blocks, one per origin, origins ``step`` hours apart. All
    of an origin's forecasts are issued before any of its hours are observed,
    so each lead k runs its own stream, warmed up on the calibration blocks, and
    lead k's label is used only once observed: floor(k / step) origins later.
    Returns lo/hi aligned with ``test``.
    """
    cal_p, cal_s, cal_y = cal
    point, disp, y_true = test
    lo = [0.0] * len(point)
    hi = [0.0] * len(point)
    for k in range(horizon):
        warmup = [StreamPoint(cal_p[i], cal_s[i], cal_y[i]) for i in range(k, len(cal_p), horizon)]
        idx = list(range(k, len(point), horizon))
        stream = warmup + [StreamPoint(point[i], disp[i], y_true[i]) for i in idx]
        intervals = list(adaptive_conformal(stream, alpha, gamma, delay=k // max(1, step)))
        for i, iv in zip(idx, intervals[len(warmup):]):
            lo[i], hi[i] = iv.lo[0], iv.hi[0]
    return lo, hi
