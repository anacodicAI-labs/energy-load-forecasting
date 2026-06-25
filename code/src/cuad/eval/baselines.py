from __future__ import annotations

from typing import Any

import pandas as pd

from cuad.agents.tools import forecast, fit_panel, predict_panel, _fit_one, _predict_one
from cuad.config.settings import get_settings
from cuad.data.splits import load_splits, slice_by_split
from cuad.uncertainty.aggregate import combine
from cuad.uncertainty.conformal import (
    apply_constant_width,
    apply_interval,
    fit_constant_width,
    fit_split_conformal,
)
from cuad.uncertainty.disagreement import spread


def seasonal_naive(history: list[float], horizon: int) -> list[float]:
    if len(history) < 168:
        last = float(history[-1]) if history else 0.0
        return [last] * horizon
    base = history[-168:]
    return [float(base[h % 168]) for h in range(horizon)]


def rolling_evaluation(
    name: str,
    train_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    test_df: pd.DataFrame,
    full_features: pd.DataFrame,
    horizon: int,
) -> dict[str, Any]:
    """Evaluates a baseline using a walk-forward / rolling origin approach over the test set.
    Models are trained ONCE on train_df, calibrated ONCE on cal_df (if applicable),
    and evaluated sequentially over test_df.
    """
    s = get_settings()
    step = s.cv_step

    # Find the index in full_features where test_df starts
    test_start_idx = test_df.index[0]
    full_loc = full_features.index.get_loc(test_start_idx)

    # Output accumulators
    all_y_true: list[float] = []
    all_point: list[float] = []
    all_lo: list[float] | None = [] if name in ["quantile", "constant_width", "cuad"] else None
    all_hi: list[float] | None = [] if name in ["quantile", "constant_width", "cuad"] else None

    # --- Step 1: Fit Models Once ---
    model_or_panel: Any = None
    if name in ["sarima", "quantile", "lightgbm_only"]:
        agent_name = "lightgbm" if name == "lightgbm_only" else name
        model_or_panel = _fit_one(agent_name, train_df, horizon)
    elif name in ["constant_width", "cuad"]:
        model_or_panel = fit_panel(train_df, horizon, parallel=s.parallel_agents)
    
    # --- Step 2: Calibrate Once (for conformal models) ---
    q_hat = 0.0
    if name == "constant_width":
        # Calibrate on cal_df using the pre-trained panel
        cal_p, cal_y = [], []
        # Simulate predictions over the calibration set (we can just take 200 points to be fast)
        cal_len = min(len(cal_df) - horizon, 200)
        cal_start = full_features.index.get_loc(cal_df.index[0])
        for i in range(0, cal_len, step):
            ctx = full_features.iloc[cal_start + i - 168 : cal_start + i]
            outs = predict_panel(model_or_panel, ctx, horizon, parallel=False)
            point = combine(outs, method=s.combine_method)
            y_true_seq = cal_df["load_mw"].iloc[i : i + horizon].tolist()
            cal_p.extend(point)
            cal_y.extend(y_true_seq)
        q_hat = fit_constant_width(cal_p, cal_y, s.alpha)
    
    elif name == "cuad":
        cal_p, cal_s, cal_y = [], [], []
        cal_len = min(len(cal_df) - horizon, s.calibration_max_steps * step)
        cal_start = full_features.index.get_loc(cal_df.index[0])
        for i in range(0, cal_len, step):
            ctx = full_features.iloc[cal_start + i - 168 : cal_start + i]
            outs = predict_panel(model_or_panel, ctx, horizon, parallel=False)
            point = combine(outs, method=s.combine_method)
            disp = spread(outs, metric=s.spread_metric)
            y_true_seq = cal_df["load_mw"].iloc[i : i + horizon].tolist()
            cal_p.extend(point)
            cal_s.extend(disp)
            cal_y.extend(y_true_seq)
        q_hat = fit_split_conformal(cal_p, cal_s, cal_y, s.alpha)

    # --- Step 3: Rolling Origin Evaluation over Test Set ---
    # We step through the test set
    max_i = len(test_df) - horizon
    if max_i <= 0:
        max_i = 1  # evaluate at least once if test_df is tiny

    for i in range(0, max_i, step):
        # Context is the 168 hours strictly prior to the current origin
        ctx = full_features.iloc[full_loc + i - 168 : full_loc + i]
        y_true_seq = test_df["load_mw"].iloc[i : i + horizon].tolist()
        
        # If we reached the end of the data, break
        if len(y_true_seq) < horizon:
            break
            
        all_y_true.extend(y_true_seq)

        if name == "seasonal_naive":
            y_hat = seasonal_naive(ctx["load_mw"].tolist(), horizon)
            all_point.extend(y_hat)
        
        elif name in ["sarima", "quantile", "lightgbm_only"]:
            out = _predict_one(model_or_panel, ctx, horizon)
            all_point.extend(out.y_hat)
            if name == "quantile" and out.quantiles is not None:
                q05 = out.quantiles.get(0.05, out.quantiles.get(0.1, []))
                q95 = out.quantiles.get(0.95, out.quantiles.get(0.9, []))
                if all_lo is not None and all_hi is not None:
                    all_lo.extend(q05)
                    all_hi.extend(q95)
        
        elif name == "constant_width":
            outs = predict_panel(model_or_panel, ctx, horizon, parallel=False)
            point = combine(outs, method=s.combine_method)
            all_point.extend(point)
            iv = apply_constant_width(point, q_hat, alpha=s.alpha)
            if all_lo is not None and all_hi is not None:
                all_lo.extend(iv.lo)
                all_hi.extend(iv.hi)
        
        elif name == "cuad":
            outs = predict_panel(model_or_panel, ctx, horizon, parallel=False)
            point = combine(outs, method=s.combine_method)
            disp = spread(outs, metric=s.spread_metric)
            all_point.extend(point)
            iv = apply_interval(point, disp, q_hat, alpha=s.alpha)
            if all_lo is not None and all_hi is not None:
                all_lo.extend(iv.lo)
                all_hi.extend(iv.hi)

    res: dict[str, Any] = {
        "method": name,
        "y_true": all_y_true,
        "point": all_point,
    }
    if all_lo is not None and all_hi is not None and len(all_lo) == len(all_point):
        res["lo"] = all_lo
        res["hi"] = all_hi

    return res


def run_baseline(name: str, features: pd.DataFrame, horizon: int = 24) -> dict[str, Any]:
    s = get_settings()
    splits = load_splits(s.splits_path)
    train_df = slice_by_split(features, splits, "train")
    cal_df = slice_by_split(features, splits, "calibration")
    test_df = slice_by_split(features, splits, "test")

    return rolling_evaluation(name, train_df, cal_df, test_df, features, horizon)
