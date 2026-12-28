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


class LeadCalibration(NamedTuple):
    """Per-lead-time split-conformal calibration (paper Eqs. 3-5)."""

    q_hat: list[float]  # one factor per lead; index 0 is lead 1 (the hour after the origin)
    beta: float         # spread floor added to every spread, in MW
    n: list[int]        # calibration scores behind each factor


def _scale(spread: float, beta: float) -> float:
    return max(spread + beta, 1e-6)


def conformal_quantile(scores, alpha: float) -> float:
    """The ceil((n + 1)(1 - alpha))-th smallest score (paper Eq. 4).

    This exact order statistic is what carries the split-conformal guarantee.
    When that rank exceeds n (fewer than about 1/alpha scores) the exact value
    is +inf; the largest score is returned instead, so a tiny calibration set
    still gives a finite interval, without the guarantee. No scores: 1.0.
    """
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    if n == 0:
        return 1.0
    k = math.ceil((n + 1) * (1 - alpha) - 1e-9)  # tolerance: (n+1)(1-a) is often an integer
    return float(s[min(max(k, 1), n) - 1])


def resolve_beta(rule: str | float, spread_cal) -> float:
    """The spread floor beta from a rule, using calibration spreads only.

    "median" (default) -> median calibration spread; "p10" -> its 10th
    percentile (any "p<0-100>"); a number -> that many MW ("0" disables it).
    """
    text = str(rule).strip().lower()
    spreads = np.asarray(spread_cal, dtype=float)
    if text == "median":
        return float(np.median(spreads)) if spreads.size else 0.0
    if text.startswith("p"):
        pct = float(text[1:])
        if not 0.0 <= pct <= 100.0:
            raise ValueError(f"beta percentile must be in [0, 100], got {rule!r}")
        return float(np.percentile(spreads, pct)) if spreads.size else 0.0
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"beta must be 'median', 'p<percentile>' or a number of MW, got {rule!r}") from None
    if value < 0:
        raise ValueError(f"beta must be non-negative, got {rule!r}")
    return value


def fit_split_conformal(
    point_cal: list[float],
    spread_cal: list[float],
    y_cal: list[float],
    alpha: float,
    *,
    beta: float = 0.0,
) -> float:
    """One factor pooled over every lead: score |y - point| / (spread + beta)."""
    scores = [abs(y - p) / _scale(s, beta) for p, s, y in zip(point_cal, spread_cal, y_cal)]
    return conformal_quantile(scores, alpha)


def apply_interval(
    point: list[float],
    spread: list[float],
    q_hat: float,
    *,
    alpha: float = 0.1,
    beta: float = 0.0,
) -> Interval:
    lo = [p - q_hat * (s + beta) for p, s in zip(point, spread)]
    hi = [p + q_hat * (s + beta) for p, s in zip(point, spread)]
    return Interval(alpha=alpha, lo=lo, hi=hi, q_hat=q_hat, beta=beta)


def fit_per_lead(
    point_cal: list[float],
    spread_cal: list[float],
    y_cal: list[float],
    horizon: int,
    alpha: float,
    *,
    beta: float = 0.0,
) -> LeadCalibration:
    """One split-conformal factor per lead time (paper Eq. 4).

    The calibration lists are ``horizon``-long blocks, one per forecast origin
    (what ``eval.baselines._calibrate_panel`` returns), so position k of every
    block is lead k + 1. Lead h's factor uses only lead h's scores, so coverage
    holds at each lead rather than only on average over the horizon.
    """
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    if len(point_cal) == 0:
        return LeadCalibration([1.0] * horizon, float(beta), [0] * horizon)
    if not len(point_cal) == len(spread_cal) == len(y_cal):
        raise ValueError("calibration point, spread and y must have the same length")
    if len(point_cal) % horizon:
        raise ValueError(f"calibration length {len(point_cal)} is not a multiple of horizon {horizon}")
    p = np.asarray(point_cal, dtype=float).reshape(-1, horizon)
    s = np.asarray(spread_cal, dtype=float).reshape(-1, horizon)
    y = np.asarray(y_cal, dtype=float).reshape(-1, horizon)
    scores = np.abs(y - p) / np.maximum(s + beta, 1e-6)
    return LeadCalibration(
        q_hat=[conformal_quantile(scores[:, h], alpha) for h in range(horizon)],
        beta=float(beta),
        n=[int(scores.shape[0])] * horizon,
    )


def apply_per_lead(
    point: list[float],
    spread: list[float],
    cal: LeadCalibration,
    *,
    alpha: float = 0.1,
) -> Interval:
    """[point - q_h (spread + beta), point + q_h (spread + beta)] (paper Eq. 5).

    ``point`` / ``spread`` are one or more ``horizon``-long blocks. The
    Interval's scalar ``q_hat`` is the mean of the per-lead factors, a summary
    only; the factors themselves are in ``q_hat_by_lead``.
    """
    horizon = len(cal.q_hat)
    if len(point) != len(spread) or len(point) % horizon:
        raise ValueError(f"point/spread length {len(point)}/{len(spread)} is not a whole number of {horizon}-hour blocks")
    q = np.tile(np.asarray(cal.q_hat, dtype=float), len(point) // horizon)
    half = q * (np.asarray(spread, dtype=float) + cal.beta)
    p = np.asarray(point, dtype=float)
    return Interval(
        alpha=alpha,
        lo=(p - half).tolist(),
        hi=(p + half).tolist(),
        q_hat=float(np.mean(cal.q_hat)),
        q_hat_by_lead=list(cal.q_hat),
        beta=cal.beta,
    )


def adaptive_conformal_step(alpha_t: float, err: int, target_alpha: float, gamma: float) -> float:
    return float(np.clip(alpha_t + gamma * (target_alpha - err), 0.001, 0.5))


def fit_constant_width(point_cal: list[float], y_cal: list[float], alpha: float) -> float:
    return conformal_quantile([abs(y - p) for p, y in zip(point_cal, y_cal)], alpha)


def apply_constant_width(point: list[float], q_hat: float, *, alpha: float = 0.1) -> Interval:
    lo = [p - q_hat for p in point]
    hi = [p + q_hat for p in point]
    return Interval(alpha=alpha, lo=lo, hi=hi, q_hat=q_hat)


def fit_two_sided(
    point_cal: list[float],
    spread_cal: list[float],
    y_cal: list[float],
    alpha: float,
    *,
    beta: float = 0.0,
) -> tuple[float, float]:
    lower_scores = []
    upper_scores = []
    for p, s, y in zip(point_cal, spread_cal, y_cal):
        scale = _scale(s, beta)
        lower_scores.append((p - y) / scale)
        upper_scores.append((y - p) / scale)
    return conformal_quantile(lower_scores, alpha / 2), conformal_quantile(upper_scores, alpha / 2)


def apply_two_sided(
    point: list[float],
    spread: list[float],
    q_lo: float,
    q_hi: float,
    *,
    alpha: float = 0.1,
    beta: float = 0.0,
) -> Interval:
    lo = [p - q_lo * (s + beta) for p, s in zip(point, spread)]
    hi = [p + q_hi * (s + beta) for p, s in zip(point, spread)]
    return Interval(alpha=alpha, lo=lo, hi=hi, q_hat=(q_lo + q_hi) / 2, beta=beta)


def adaptive_conformal(
    stream: list[StreamPoint],
    alpha: float,
    gamma: float = 0.005,
    *,
    delay: int = 0,
    beta: float = 0.0,
) -> Iterator[Interval]:
    """Adaptive conformal inference (Gibbs & Candes 2021), one interval per point.

    ``delay`` is how many later points are issued before a point's label is
    observed; 0 means it is known before the next point is issued. The score
    and the interval use spread + ``beta``, as the split-conformal modes do.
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
            score = abs(seen.y_true - seen.point) / _scale(seen.spread, beta)
            cal_scores.append(score)
            q_hat = conformal_quantile(cal_scores, alpha_t)
        lo = pt.point - q_hat * (pt.spread + beta)
        hi = pt.point + q_hat * (pt.spread + beta)
        yield Interval(alpha=1 - alpha_t, lo=[lo], hi=[hi], q_hat=q_hat, beta=beta)
        pending.append((lo, hi, pt))


def aci_by_lead(
    cal: tuple[list[float], list[float], list[float]],
    test: tuple[list[float], list[float], list[float]],
    horizon: int,
    step: int,
    alpha: float,
    gamma: float = 0.005,
    *,
    beta: float = 0.0,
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
        intervals = list(adaptive_conformal(stream, alpha, gamma, delay=k // max(1, step), beta=beta))
        for i, iv in zip(idx, intervals[len(warmup):]):
            lo[i], hi[i] = iv.lo[0], iv.hi[0]
    return lo, hi
