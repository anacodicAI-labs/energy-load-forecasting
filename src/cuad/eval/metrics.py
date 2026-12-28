from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import t

from cuad.data.schemas import AgentOutput


def mae(y_true: list[float], y_hat: list[float]) -> float:
    yt, yp = np.array(y_true), np.array(y_hat)
    return float(np.mean(np.abs(yt - yp)))


def mape(y_true: list[float], y_hat: list[float]) -> float:
    yt, yp = np.array(y_true), np.array(y_hat)
    return float(np.mean(np.abs((yt - yp) / np.clip(yt, 1e-6, None))) * 100)


def rmse(y_true: list[float], y_hat: list[float]) -> float:
    yt, yp = np.array(y_true), np.array(y_hat)
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def r2(y_true: list[float], y_hat: list[float]) -> float:
    """Coefficient of determination, R^2 = 1 - SS_res / SS_tot.

    SS_tot is taken about the mean of ``y_true`` over the evaluated sample, so
    on a rolling-origin evaluation this is R^2 against the mean of the whole
    concatenated test set, not a per-origin mean.

    Returns NaN when ``y_true`` is constant (SS_tot == 0), where R^2 is
    undefined, rather than silently reporting 0.0 or 1.0.
    """
    yt, yp = np.array(y_true, dtype=float), np.array(y_hat, dtype=float)
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    if ss_tot == 0.0:
        return float("nan")
    return float(1.0 - ss_res / ss_tot)


def adjusted_r2(y_true: list[float], y_hat: list[float], n_features: int) -> float:
    """Adjusted R^2 = 1 - (1 - R^2) * (n - 1) / (n - p - 1).

    ``n_features`` (p) is the number of EXOGENOUS predictors the method consumed
    — the weather/calendar/lag columns in FEATURE_COLS — not its count of fitted
    parameters. Univariate baselines (seasonal-naive, ETS, Prophet, SARIMA,
    N-BEATS) fit on the load series alone and so pass p = 0, for which adjusted
    R^2 reduces to R^2 by definition. SARIMA's AR/MA coefficients and Prophet's
    Fourier terms are deliberately NOT counted: mixing fitted parameters with
    exogenous regressors across methods would make the penalties incomparable.

    Returns NaN when R^2 is undefined, or when n - p - 1 <= 0 (the sample is too
    small to support that many predictors — the adjustment has no meaning there).
    """
    if n_features < 0:
        raise ValueError(f"n_features must be non-negative; got {n_features}")
    base = r2(y_true, y_hat)
    dof = len(y_true) - n_features - 1
    if np.isnan(base) or dof <= 0:
        return float("nan")
    return float(1.0 - (1.0 - base) * (len(y_true) - 1) / dof)


def point_metrics(
    y_true: list[float],
    y_hat: list[float],
    *,
    n_features: int | None = None,
) -> dict[str, float]:
    """MAPE / RMSE / MAE / R2, plus Adj_R2 when a predictor count is supplied.

    ``n_features`` is optional because adjusted R^2 needs a predictor count that
    only the caller knows (see ``adjusted_r2``); omit it and the key is absent.
    """
    out = {
        "MAPE": mape(y_true, y_hat),
        "RMSE": rmse(y_true, y_hat),
        "MAE": mae(y_true, y_hat),
        "R2": r2(y_true, y_hat),
    }
    if n_features is not None:
        out["Adj_R2"] = adjusted_r2(y_true, y_hat, n_features)
    return out


def coverage(y_true: list[float], lo: list[float], hi: list[float]) -> float:
    yt = np.array(y_true)
    return float(np.mean((yt >= np.array(lo)) & (yt <= np.array(hi))))


def sharpness(lo: list[float], hi: list[float]) -> float:
    return float(np.mean(np.array(hi) - np.array(lo)))


def winkler(y_true: list[float], lo: list[float], hi: list[float], alpha: float = 0.1) -> float:
    yt = np.array(y_true)
    lo_a, hi_a = np.array(lo), np.array(hi)
    width = hi_a - lo_a
    penalty_lo = (2 / alpha) * (lo_a - yt) * (yt < lo_a)
    penalty_hi = (2 / alpha) * (yt - hi_a) * (yt > hi_a)
    return float(np.mean(width + penalty_lo + penalty_hi))


def pinball(y_true: list[float], q_hat: list[float], tau: float = 0.5) -> float:
    yt = np.array(y_true)
    q = np.array(q_hat)
    err = yt - q
    return float(np.mean(np.maximum(tau * err, (tau - 1) * err)))


def cost_metrics(agent_outputs: list[AgentOutput | dict]) -> dict[str, float]:
    latencies = []
    costs = []
    for o in agent_outputs:
        if isinstance(o, dict):
            latencies.append(float(o.get("latency_ms", 0)))
            c = o.get("cost_usd")
        else:
            latencies.append(o.latency_ms)
            c = o.cost_usd
        if c is not None:
            costs.append(float(c))
    return {
        "latency_ms_mean": float(np.mean(latencies)) if latencies else 0.0,
        "cost_usd_total": float(sum(costs)),
    }


def by_episode(
    metric_fn: Callable[..., float],
    y_true: list[float],
    y_pred: list[float],
    flags: list[str | None],
) -> dict[str, float]:
    episodes: dict[str, list[int]] = {}
    for i, f in enumerate(flags):
        key = f or "normal"
        episodes.setdefault(key, []).append(i)
    out: dict[str, float] = {}
    for ep, idxs in episodes.items():
        yt = [y_true[i] for i in idxs if i < len(y_true)]
        yp = [y_pred[i] for i in idxs if i < len(y_pred)]
        if yt:
            out[ep] = metric_fn(yt, yp)
    return out


def picp(y_true: list[float], lo: list[float], hi: list[float]) -> float:
    """Prediction Interval Coverage Probability (PICP)."""
    yt = np.array(y_true)
    lo_a, hi_a = np.array(lo), np.array(hi)
    return float(np.mean((yt >= lo_a) & (yt <= hi_a)))


def pinaw(y_true: list[float], lo: list[float], hi: list[float]) -> float:
    """Prediction Interval Normalized Average Width (PINAW)."""
    yt = np.array(y_true)
    lo_a, hi_a = np.array(lo), np.array(hi)
    r = np.max(yt) - np.min(yt)
    if r == 0:
        r = 1e-6
    return float(np.mean(hi_a - lo_a) / r)


def cwc(
    y_true: list[float],
    lo: list[float],
    hi: list[float],
    alpha: float = 0.1,
    eta: float = 50.0,
) -> float:
    """Coverage Width Criterion (CWC)."""
    p = picp(y_true, lo, hi)
    w = pinaw(y_true, lo, hi)
    gamma = 1.0 if p < (1.0 - alpha) else 0.0
    return float(w * (1.0 + gamma * np.exp(-eta * (p - (1.0 - alpha)))))


def energy_score(y_true: list[float], lo: list[float], hi: list[float]) -> float:
    """Univariate Energy Score (= CRPS) of a Uniform(lo, hi) predictive distribution.

    An interval is not a full predictive distribution, so this scores the
    uniform distribution over it. Closed form of E|X - y| - E|X - X'| / 2,
    exact and deterministic (it used to be a Monte Carlo estimate).
    """
    yt = np.array(y_true, dtype=float)
    a = np.array(lo, dtype=float)
    b = np.array(hi, dtype=float)
    w = b - a
    u = np.clip(yt, a, b)  # the point of [lo, hi] nearest y
    safe_w = np.where(w > 0, w, 1.0)
    inside = np.where(w > 0, ((u - a) ** 2 + (b - u) ** 2) / (2 * safe_w), 0.0)
    # E|X - y| = |y - u| + inside;  E|X - X'| = w / 3
    return float(np.mean(np.abs(yt - u) + inside - w / 6))


def dm_test(
    y_true: list[float],
    pred1: list[float],
    pred2: list[float],
    h: int = 1,
    crit: str = "MAE",
) -> dict[str, Any]:
    """Harvey-Leybourne-Newbold modified Diebold-Mariano test.
    
    Null hypothesis H0: Both forecasts have equal accuracy.
    """
    yt = np.array(y_true)
    p1 = np.array(pred1)
    p2 = np.array(pred2)
    T = len(yt)
    
    if T <= 2 * h:
        return {"DM_stat": 0.0, "p_value": 1.0, "significant": False}
        
    # Loss differential
    if crit.upper() == "MSE":
        d = (yt - p1) ** 2 - (yt - p2) ** 2
    elif crit.upper() == "MAPE":
        d = (np.abs(yt - p1) / np.clip(np.abs(yt), 1e-6, None)) * 100 - \
            (np.abs(yt - p2) / np.clip(np.abs(yt), 1e-6, None)) * 100
    else:  # MAE
        d = np.abs(yt - p1) - np.abs(yt - p2)
        
    mean_d = np.mean(d)
    
    # Autocovariance
    gamma = np.zeros(h)
    for k in range(h):
        if k == 0:
            gamma[k] = np.mean((d - mean_d) ** 2)
        else:
            gamma[k] = np.mean((d[k:] - mean_d) * (d[:-k] - mean_d))
            
    var_d = (gamma[0] + 2 * np.sum(gamma[1:])) / T
    if var_d <= 0 and h > 1:
        # The truncated long-run variance can go negative at long horizons;
        # fall back to h=1 as R's forecast::dm.test does.
        h = 1
        var_d = gamma[0] / T
    if var_d <= 0:
        var_d = 1e-12

    dm_stat = mean_d / np.sqrt(var_d)
    
    # HLN Correction factor
    hln_factor = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    dm_stat_hln = hln_factor * dm_stat
    
    # Two-sided p-value
    p_val = 2 * (1 - t.cdf(np.abs(dm_stat_hln), df=T-1))
    if np.isnan(p_val):
        p_val = 1.0
        
    return {
        "DM_stat": float(dm_stat_hln),
        "p_value": float(p_val),
        "significant": bool(p_val < 0.05),
    }


def stratified_coverage(
    features: pd.DataFrame,
    y_true: list[float],
    lo: list[float],
    hi: list[float]
) -> dict[str, Any]:
    """Computes empirical coverage stratified by hour, day of week, season, and event flag."""
    df = features.copy()
    df["y_true"] = y_true
    df["lo"] = lo
    df["hi"] = hi
    df["covered"] = (df["y_true"] >= df["lo"]) & (df["y_true"] <= df["hi"])
    
    # 1. Hour of day
    hour_cov = {int(k): float(v) for k, v in df.groupby("hour")["covered"].mean().to_dict().items()}
    
    # 2. Day of week
    dow_cov = {int(k): float(v) for k, v in df.groupby("dow")["covered"].mean().to_dict().items()}
    
    # 3. Season
    def get_season(month):
        if month in [12, 1, 2]:
            return "Winter"
        elif month in [3, 4, 5]:
            return "Spring"
        elif month in [6, 7, 8]:
            return "Summer"
        else:
            return "Fall"
            
    df["season"] = df["month"].apply(get_season)
    season_cov = {str(k): float(v) for k, v in df.groupby("season")["covered"].mean().to_dict().items()}
    
    # 4. Event flag
    event_cov_raw = df.groupby("event_flag", dropna=False)["covered"].mean()
    event_cov = {str(k) if pd.notna(k) else "Normal": float(v) for k, v in event_cov_raw.items()}
    
    return {
        "hour": hour_cov,
        "dow": dow_cov,
        "season": season_cov,
        "event_flag": event_cov
    }


def block_bootstrap_origins(
    n_origins: int,
    *,
    block: int = 1,
    n_bootstrap: int = 1_000,
    seed: int = 42,
) -> np.ndarray:
    """Resampled forecast-origin indices, shape (n_bootstrap, n_origins).

    Each origin's ``horizon`` hours always travel together. ``block`` = 1 draws
    origins independently. ``block`` > 1 is the moving-block bootstrap (Kunsch
    1989): runs of ``block`` consecutive origins, so dependence between
    neighbouring days (a multi-day heatwave) stays inside a draw. With fewer
    than 2 * block origins it falls back to block = 1.
    """
    if n_origins <= 0:
        raise ValueError("need at least one origin")
    rng = np.random.default_rng(seed)
    if block <= 1 or n_origins < 2 * block:
        return rng.integers(0, n_origins, size=(n_bootstrap, n_origins))
    n_blocks = -(-n_origins // block)
    starts = rng.integers(0, n_origins - block + 1, size=(n_bootstrap, n_blocks))
    return (starts[:, :, None] + np.arange(block)).reshape(n_bootstrap, -1)[:, :n_origins]


def bootstrap_ci(
    metric_fn: Callable[..., float],
    arrays: list[list[float]],
    *,
    horizon: int,
    n_bootstrap: int = 1_000,
    confidence: float = 0.95,
    seed: int = 42,
    block: int = 1,
) -> tuple[float, float]:
    """Percentile CI of ``metric_fn(*arrays)`` over resampled forecast origins.

    ``arrays`` are flat in (origin, lead) order, ``horizon`` rows per origin.
    """
    values = [np.asarray(a, dtype=float) for a in arrays]

    if horizon <= 0:
        raise ValueError("horizon must be positive")
    if not values or any(len(a) != len(values[0]) for a in values):
        raise ValueError("bootstrap arrays must have equal nonzero lengths")
    if len(values[0]) == 0 or len(values[0]) % horizon != 0:
        raise ValueError("prediction count must be divisible by horizon")

    n_origins = len(values[0]) // horizon
    blocks = [a.reshape(n_origins, horizon) for a in values]
    idx = block_bootstrap_origins(n_origins, block=block, n_bootstrap=n_bootstrap, seed=seed)
    estimates = [metric_fn(*[a[sample].reshape(-1) for a in blocks]) for sample in idx]

    tail = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(estimates, [tail, 1.0 - tail])
    return float(lower), float(upper)


# --- every summary metric as the mean of an hourly score --------------------
#
# MAPE, MAE, RMSE (through the mean squared error), coverage, width, Winkler,
# pinball and the energy score are all means over hours. Every origin has the
# same number of hours, so a bootstrap mean is the mean of per-origin means
# over the resampled origins: one resample matrix serves every metric and
# every method, which also makes method-vs-method differences paired.

# summary metric -> (hourly score, transform of its mean)
SUMMARY_METRICS: dict[str, tuple[str, Callable[[np.ndarray], np.ndarray] | None]] = {
    "MAPE": ("ape", None),
    "RMSE": ("se", np.sqrt),
    "MAE": ("ae", None),
    "PICP": ("covered", None),
    "Width_MW": ("width", None),
    "Winkler": ("winkler", None),
    "Pinball": ("pinball", None),
    "Energy_Score": ("energy", None),
}


def hourly_scores(
    y_true,
    point=None,
    lo=None,
    hi=None,
    *,
    alpha: float = 0.1,
) -> dict[str, np.ndarray]:
    """Per-hour scores whose means are the summary metrics (see ``SUMMARY_METRICS``)."""
    y = np.asarray(y_true, dtype=float)
    out: dict[str, np.ndarray] = {}
    if point is not None:
        e = y - np.asarray(point, dtype=float)
        out["ape"] = np.abs(e) / np.clip(y, 1e-6, None) * 100
        out["ae"] = np.abs(e)
        out["se"] = e**2
    if lo is not None and hi is not None:
        a, b = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
        below, above = y < a, y > b
        width = b - a
        out["covered"] = (~below & ~above).astype(float)
        out["width"] = width
        out["winkler"] = width + (2 / alpha) * (a - y) * below + (2 / alpha) * (y - b) * above

        def _pin(q, tau):
            d = y - q
            return np.maximum(tau * d, (tau - 1) * d)

        out["pinball"] = (_pin(a, alpha / 2) + _pin(b, 1 - alpha / 2)) / 2
        u = np.clip(y, a, b)
        safe_w = np.where(width > 0, width, 1.0)
        inside = np.where(width > 0, ((u - a) ** 2 + (b - u) ** 2) / (2 * safe_w), 0.0)
        out["energy"] = np.abs(y - u) + inside - width / 6
    return out


def origin_means(scores: np.ndarray, horizon: int) -> np.ndarray:
    return np.asarray(scores, dtype=float).reshape(-1, horizon).mean(axis=1)


def percentile_ci(samples: np.ndarray, confidence: float = 0.95) -> tuple[float, float]:
    tail = (1.0 - confidence) / 2.0
    lo, hi = np.nanquantile(np.asarray(samples, dtype=float), [tail, 1.0 - tail])
    return float(lo), float(hi)


def metric_cis(
    scores: dict[str, np.ndarray],
    *,
    horizon: int,
    idx: np.ndarray,
    confidence: float = 0.95,
) -> dict[str, tuple[float, float]]:
    """{metric: (lower, upper)} for every summary metric ``scores`` supports."""
    out: dict[str, tuple[float, float]] = {}
    for metric, (key, transform) in SUMMARY_METRICS.items():
        if key not in scores:
            continue
        boot = origin_means(scores[key], horizon)[idx].mean(axis=1)
        out[metric] = percentile_ci(transform(boot) if transform else boot, confidence)
    return out
