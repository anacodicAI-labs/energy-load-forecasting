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


def crps(y_true: list[float], lo: list[float], hi: list[float]) -> float:
    """Approximate CRPS from interval endpoints (uniform approximation)."""
    mid = [(a + b) / 2 for a, b in zip(lo, hi)]
    return mae(y_true, mid)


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


def energy_score(
    y_true: list[float], lo: list[float], hi: list[float], n_samples: int = 100
) -> float:
    """Univariate Energy Score approximated by drawing uniform samples from the PI."""
    yt = np.array(y_true)
    l_a = np.array(lo)
    h_a = np.array(hi)
    
    # Generate n_samples for each observation uniformly between lo and hi
    samples = np.random.uniform(l_a[:, None], h_a[:, None], size=(len(yt), n_samples))
    
    # E|X - y|
    term1 = np.mean(np.abs(samples - yt[:, None]), axis=1)
    
    # E|X - X'|: Mean pairwise absolute difference
    # Vectorized compute: (n_samples, n_samples) diff per observation, then mean
    diffs = np.abs(samples[:, :, None] - samples[:, None, :])
    term2 = np.mean(diffs, axis=(1, 2))
    
    return float(np.mean(term1 - 0.5 * term2))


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


def bootstrap_ci(
    metric_fn: Callable[..., float],
    arrays: list[list[float]],
    *,
    horizon: int,
    n_bootstrap: int = 1_000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    values = [np.asarray(a, dtype=float) for a in arrays]

    if horizon <= 0:
        raise ValueError("horizon must be positive")
    if not values or any(len(a) != len(values[0]) for a in values):
        raise ValueError("bootstrap arrays must have equal nonzero lengths")
    if len(values[0]) == 0 or len(values[0]) % horizon != 0:
        raise ValueError("prediction count must be divisible by horizon")

    n_origins = len(values[0]) // horizon
    blocks = [a.reshape(n_origins, horizon) for a in values]
    rng = np.random.default_rng(seed)
    estimates = []

    for _ in range(n_bootstrap):
        sampled_origins = rng.integers(0, n_origins, size=n_origins)
        sample = [a[sampled_origins].reshape(-1).tolist() for a in blocks]
        estimates.append(metric_fn(*sample))

    tail = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(estimates, [tail, 1.0 - tail])
    return float(lower), float(upper)
