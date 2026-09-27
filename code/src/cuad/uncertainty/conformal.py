from __future__ import annotations

import math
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
) -> Iterator[Interval]:
    alpha_t = alpha
    q_hat = 1.0
    cal_scores: list[float] = []
    for pt in stream:
        # Issue the interval BEFORE this point's label is used: an online
        # interval can only depend on labels already observed.
        lo = pt.point - q_hat * pt.spread
        hi = pt.point + q_hat * pt.spread
        yield Interval(alpha=1 - alpha_t, lo=[lo], hi=[hi], q_hat=q_hat)
        if pt.y_true is None:
            continue
        if cal_scores:
            err = 1 if not (lo <= pt.y_true <= hi) else 0
            alpha_t = adaptive_conformal_step(alpha_t, err, alpha, gamma)
        score = abs(pt.y_true - pt.point) / max(pt.spread, 1e-6)
        cal_scores.append(score)
        n = len(cal_scores)
        q_level = math.ceil((n + 1) * (1 - alpha_t)) / n
        q_level = min(max(q_level, 0.0), 1.0)
        q_hat = float(np.quantile(cal_scores, q_level))
