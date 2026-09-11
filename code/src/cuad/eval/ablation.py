from __future__ import annotations

from typing import Any
import pandas as pd

from cuad.config.settings import get_settings
from cuad.data.splits import load_splits, slice_by_split
from cuad.agents.tools import run_panel, forecast
from cuad.uncertainty.aggregate import combine
from cuad.uncertainty.disagreement import spread
from cuad.uncertainty.conformal import (
    fit_split_conformal,
    apply_interval,
    fit_two_sided,
    apply_two_sided,
    fit_constant_width,
    apply_constant_width,
    adaptive_conformal,
    StreamPoint,
)
from cuad.eval.metrics import mape, picp, pinaw, cwc, winkler, r2


def run_agent_ablation(features: pd.DataFrame, horizon: int = 24) -> dict[str, Any]:
    """Evaluates prediction interval metrics leaving one agent out of the panel at a time."""
    s = get_settings()
    splits = load_splits(s.splits_path)
    train_df = slice_by_split(features, splits, "train")
    cal_df = slice_by_split(features, splits, "calibration")
    test_df = slice_by_split(features, splits, "test")
    y_true = test_df["load_mw"].head(horizon).tolist()

    # Step 1: Run panel once for ALL agents
    ctx_test = test_df.head(max(horizon, 168))
    full_test_outs = run_panel(ctx_test, horizon, train_df, parallel=False)
    
    # Calibration predictions
    cal_steps = min(len(cal_df) - 1, s.calibration_max_steps)
    cal_outs_by_step = []
    cal_y = []
    for i in range(cal_steps):
        w = cal_df.iloc[: i + 168]
        o = run_panel(w, 1, train_df, parallel=False)
        cal_outs_by_step.append(o)
        cal_y.append(float(cal_df.iloc[i + 1]["load_mw"]))

    # Step 2: Define combinations (Full and leave-one-out)
    all_agent_names = [o.agent for o in full_test_outs]
    combinations = {"Full Panel": all_agent_names}
    for name in all_agent_names:
        if len(all_agent_names) > 2:  # need at least 2 agents for spread calculation
            combinations[f"w/o {name}"] = [n for n in all_agent_names if n != name]

    results = []
    for label, agents in combinations.items():
        # Filter test outputs
        test_outs = [o for o in full_test_outs if o.agent in agents]
        point = combine(test_outs, method=s.combine_method)
        disp = spread(test_outs, metric=s.spread_metric)
        
        # Filter calibration outputs
        cal_p, cal_s = [], []
        for o in cal_outs_by_step:
            step_outs = [sub_o for sub_o in o if sub_o.agent in agents]
            cal_p.append(combine(step_outs, method=s.combine_method)[0])
            cal_s.append(spread(step_outs, metric=s.spread_metric)[0])
            
        q = fit_split_conformal(cal_p, cal_s, cal_y, s.alpha)
        iv = apply_interval(point, disp, q, alpha=s.alpha)
        
        # R2 only, no Adj_R2: this study scores a single `horizon`-point window,
        # so n < p + 1 against the ~32 FEATURE_COLS and the adjustment would be
        # undefined for every variant. Use the benchmark table for adjusted R^2.
        results.append({
            "Variant": label,
            "MAPE": mape(y_true, point),
            "R2": r2(y_true, point),
            "PICP": picp(y_true, iv.lo, iv.hi),
            "PINAW": pinaw(y_true, iv.lo, iv.hi),
            "CWC": cwc(y_true, iv.lo, iv.hi, alpha=s.alpha),
            "Winkler": winkler(y_true, iv.lo, iv.hi, alpha=s.alpha),
        })
        
    return {"results": results, "agents": all_agent_names}


def run_conformal_ablation(features: pd.DataFrame, horizon: int = 24) -> dict[str, Any]:
    """Compares different conformal modes (Split, Two-sided, ACI, Constant Width) and Direct QR."""
    s = get_settings()
    splits = load_splits(s.splits_path)
    train_df = slice_by_split(features, splits, "train")
    cal_df = slice_by_split(features, splits, "calibration")
    test_df = slice_by_split(features, splits, "test")
    y_true = test_df["load_mw"].head(horizon).tolist()

    # Get predictions from full panel
    ctx_test = test_df.head(max(horizon, 168))
    full_test_outs = run_panel(ctx_test, horizon, train_df, parallel=False)
    point = combine(full_test_outs, method=s.combine_method)
    disp = spread(full_test_outs, metric=s.spread_metric)
    
    # Get calibration predictions
    cal_steps = min(len(cal_df) - 1, s.calibration_max_steps)
    cal_p, cal_s, cal_y = [], [], []
    for i in range(cal_steps):
        w = cal_df.iloc[: i + 168]
        o = run_panel(w, 1, train_df, parallel=False)
        cal_p.append(combine(o, method=s.combine_method)[0])
        cal_s.append(spread(o, metric=s.spread_metric)[0])
        cal_y.append(float(cal_df.iloc[i + 1]["load_mw"]))

    results = []

    # 1. Split Conformal
    q_split = fit_split_conformal(cal_p, cal_s, cal_y, s.alpha)
    iv_split = apply_interval(point, disp, q_split, alpha=s.alpha)
    results.append({
        "Mode": "Split Conformal",
        "PICP": picp(y_true, iv_split.lo, iv_split.hi),
        "PINAW": pinaw(y_true, iv_split.lo, iv_split.hi),
        "CWC": cwc(y_true, iv_split.lo, iv_split.hi, alpha=s.alpha),
        "Winkler": winkler(y_true, iv_split.lo, iv_split.hi, alpha=s.alpha),
    })

    # 2. Two-sided Conformal
    q_lo, q_hi = fit_two_sided(cal_p, cal_s, cal_y, s.alpha)
    iv_two = apply_two_sided(point, disp, q_lo, q_hi, alpha=s.alpha)
    results.append({
        "Mode": "Two-sided Conformal",
        "PICP": picp(y_true, iv_two.lo, iv_two.hi),
        "PINAW": pinaw(y_true, iv_two.lo, iv_two.hi),
        "CWC": cwc(y_true, iv_two.lo, iv_two.hi, alpha=s.alpha),
        "Winkler": winkler(y_true, iv_two.lo, iv_two.hi, alpha=s.alpha),
    })

    # 3. Adaptive Conformal (ACI)
    stream = [
        StreamPoint(point=p, spread=s_val, y_true=y)
        for p, s_val, y in zip(point, disp, y_true)
    ]
    iv_aci_list = list(adaptive_conformal(stream, s.alpha, s.aci_gamma))
    aci_lo = [iv.lo[0] for iv in iv_aci_list]
    aci_hi = [iv.hi[0] for iv in iv_aci_list]
    results.append({
        "Mode": "Adaptive Conformal (ACI)",
        "PICP": picp(y_true, aci_lo, aci_hi),
        "PINAW": pinaw(y_true, aci_lo, aci_hi),
        "CWC": cwc(y_true, aci_lo, aci_hi, alpha=s.alpha),
        "Winkler": winkler(y_true, aci_lo, aci_hi, alpha=s.alpha),
    })

    # 4. Constant Width Conformal (Naive CP)
    q_const = fit_constant_width(cal_p, cal_y, s.alpha)
    iv_const = apply_constant_width(point, q_const, alpha=s.alpha)
    results.append({
        "Mode": "Constant Width CP",
        "PICP": picp(y_true, iv_const.lo, iv_const.hi),
        "PINAW": pinaw(y_true, iv_const.lo, iv_const.hi),
        "CWC": cwc(y_true, iv_const.lo, iv_const.hi, alpha=s.alpha),
        "Winkler": winkler(y_true, iv_const.lo, iv_const.hi, alpha=s.alpha),
    })

    # 5. Direct Quantile Regression (No CP)
    quantile_out = forecast("quantile", ctx_test, horizon, train_df=train_df)
    if quantile_out.quantiles is not None:
        q05 = quantile_out.quantiles.get(0.05, quantile_out.quantiles.get(0.1, []))
        q95 = quantile_out.quantiles.get(0.95, quantile_out.quantiles.get(0.9, []))
        if len(q05) == horizon and len(q95) == horizon:
            results.append({
                "Mode": "Direct Quantile Regression",
                "PICP": picp(y_true, q05, q95),
                "PINAW": pinaw(y_true, q05, q95),
                "CWC": cwc(y_true, q05, q95, alpha=s.alpha),
                "Winkler": winkler(y_true, q05, q95, alpha=s.alpha),
            })
            
    return {"results": results}
