from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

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


def point_metrics(y_true: list[float], y_hat: list[float]) -> dict[str, float]:
    return {"MAPE": mape(y_true, y_hat), "RMSE": rmse(y_true, y_hat), "MAE": mae(y_true, y_hat)}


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
