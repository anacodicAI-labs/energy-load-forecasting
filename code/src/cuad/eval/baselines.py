from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from cuad.agents.tools import forecast, run_panel
from cuad.config.settings import get_settings
from cuad.data.splits import load_splits, slice_by_split
from cuad.data.schemas import AgentOutput
from cuad.orchestration.pipeline_runner import run_pipeline
from cuad.uncertainty.aggregate import combine
from cuad.uncertainty.conformal import (
    apply_constant_width,
    apply_interval,
    fit_constant_width,
    fit_split_conformal,
)
from cuad.uncertainty.disagreement import spread


def seasonal_naive(features: pd.DataFrame, horizon: int) -> list[float]:
    y = features["load_mw"]
    if len(y) < 168:
        last = float(y.iloc[-1])
        return [last] * horizon
    return [float(y.iloc[-168 + (h % 168)]) for h in range(horizon)]


def lightgbm_only(features: pd.DataFrame, train_df: pd.DataFrame, horizon: int) -> AgentOutput:
    return forecast("lightgbm", features, horizon, train_df=train_df)


def constant_width_conformal(
    cal_points: list[float],
    cal_y: list[float],
    point: list[float],
    alpha: float,
) -> tuple[list[float], list[float], float]:
    q = fit_constant_width(cal_points, cal_y, alpha)
    iv = apply_constant_width(point, q, alpha=alpha)
    return iv.lo, iv.hi, q


def cuad_interval(
    features: pd.DataFrame,
    train_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    horizon: int,
) -> dict[str, Any]:
    s = get_settings()
    ctx = cal_df if len(cal_df) > horizon else train_df
    outs = run_panel(ctx, horizon, train_df, parallel=False)
    point = combine(outs, method=s.combine_method)
    disp = spread(outs, metric=s.spread_metric)
    cal_p, cal_s, cal_y = [], [], []
    for i in range(min(len(cal_df) - 1, s.calibration_max_steps)):
        w = cal_df.iloc[: i + 168]
        o = run_panel(w, 1, train_df, parallel=False)
        cal_p.append(combine(o, method=s.combine_method)[0])
        cal_s.append(spread(o, metric=s.spread_metric)[0])
        cal_y.append(float(cal_df.iloc[i + 1]["load_mw"]))
    q = fit_split_conformal(cal_p, cal_s, cal_y, s.alpha)
    iv = apply_interval(point, disp, q, alpha=s.alpha)
    return {"point": point, "lo": iv.lo, "hi": iv.hi, "q_hat": q, "agents": outs}


def run_baseline(name: str, features: pd.DataFrame, horizon: int = 24) -> dict[str, Any]:
    s = get_settings()
    splits = load_splits(s.splits_path)
    train_df = slice_by_split(features, splits, "train")
    cal_df = slice_by_split(features, splits, "calibration")
    test_df = slice_by_split(features, splits, "test")
    y_true = test_df["load_mw"].head(horizon).tolist()

    if name == "seasonal_naive":
        y_hat = seasonal_naive(test_df, horizon)
        return {"method": name, "point": y_hat, "y_true": y_true}
    if name in ["sarima", "quantile"]:
        out = forecast(name, test_df.head(max(horizon, 168)), horizon, train_df=train_df)
        res = {"method": name, "point": out.y_hat, "y_true": y_true}
        if name == "quantile" and out.quantiles is not None:
            # Directly use non-conformalized quantile predictions for prediction intervals
            q05 = out.quantiles.get(0.05, out.quantiles.get(0.1, []))
            q95 = out.quantiles.get(0.95, out.quantiles.get(0.9, []))
            if len(q05) == horizon and len(q95) == horizon:
                res["lo"] = q05
                res["hi"] = q95
        return res
    if name == "lightgbm_only":
        out = lightgbm_only(test_df.head(max(horizon, 168)), train_df, horizon)
        return {"method": name, "point": out.y_hat, "y_true": y_true, "quantiles": out.quantiles}
    if name == "constant_width":
        cal_p = cal_df["load_mw"].iloc[:-1].tolist()[:200]
        cal_y = cal_df["load_mw"].iloc[1:].tolist()[:200]
        ctx = test_df.head(max(horizon, 168))
        outs = run_panel(ctx, horizon, train_df, parallel=False)
        point = combine(outs)
        q = fit_constant_width(cal_p, cal_y, s.alpha)
        iv = apply_constant_width(point, q, alpha=s.alpha)
        return {"method": name, "point": point, "lo": iv.lo, "hi": iv.hi, "y_true": y_true}
    if name == "cuad":
        ctx = test_df.head(max(horizon, 168))
        res = cuad_interval(ctx, train_df, cal_df, horizon)
        return {"method": name, **res, "y_true": y_true}
    raise ValueError(f"Unknown baseline: {name}")
