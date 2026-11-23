"""Agent and conformal-mode ablations, scored the same way as the benchmark.

Both studies train the panel once, calibrate it predict-only across the
calibration split, and evaluate at rolling origins across the whole test split
(see eval.baselines). Every variant within a study is scored on the same panel
forecasts, so differences come from the variant, not from refitting.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from cuad.agents.tools import fit_agent
from cuad.config.settings import get_settings
from cuad.data.schemas import AgentOutput
from cuad.data.splits import load_splits, slice_by_split
from cuad.eval.baselines import _panel_origin_outputs, _train_panel_once
from cuad.eval.metrics import mape, picp, pinaw, r2, winkler
from cuad.uncertainty.aggregate import combine
from cuad.uncertainty.conformal import (
    aci_by_lead,
    apply_constant_width,
    apply_interval,
    apply_per_lead,
    apply_two_sided,
    fit_constant_width,
    fit_per_lead,
    fit_split_conformal,
    fit_two_sided,
    resolve_beta,
)
from cuad.uncertainty.disagreement import spread

Runs = list[tuple[list[AgentOutput], list[float]]]


def _frames(features: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    splits = load_splits(get_settings().splits_path)
    return (
        slice_by_split(features, splits, "train"),
        slice_by_split(features, splits, "calibration"),
        slice_by_split(features, splits, "test"),
    )


def _panel_runs(
    train_df: pd.DataFrame, cal_df: pd.DataFrame, test_df: pd.DataFrame, horizon: int
) -> tuple[list[str], Runs, Runs]:
    """Train the panel once; return its agent names and its calibration and test runs."""
    step = get_settings().eval_roll_step
    fitted = _train_panel_once(train_df, horizon)
    cal_runs = _panel_origin_outputs(fitted, train_df, cal_df, horizon, step)
    history = pd.concat([train_df, cal_df], ignore_index=True)
    test_runs = _panel_origin_outputs(fitted, history, test_df, horizon, step)
    return [a.name for a in fitted], cal_runs, test_runs


def _flatten(runs: Runs, agents: set[str] | None = None) -> tuple[list[float], list[float], list[float]]:
    """Point, spread and truth concatenated across origins, for a subset of agents.

    Origins where fewer than 2 of the chosen agents forecast are skipped whole,
    so the result stays a sequence of `horizon`-long blocks.
    """
    s = get_settings()
    point: list[float] = []
    disp: list[float] = []
    y_true: list[float] = []
    for outs, y in runs:
        chosen = [o for o in outs if agents is None or o.agent in agents]
        if len(chosen) < 2:
            continue
        point.extend(combine(chosen, method=s.combine_method))
        disp.extend(spread(chosen, metric=s.spread_metric))
        y_true.extend(y)
    return point, disp, y_true


def _interval_metrics(y_true: list[float], lo: list[float], hi: list[float], alpha: float) -> dict[str, float]:
    return {
        "PICP": picp(y_true, lo, hi),
        "PINAW": pinaw(y_true, lo, hi),
        "Winkler": winkler(y_true, lo, hi, alpha=alpha),
    }


def run_agent_ablation(features: pd.DataFrame, horizon: int = 24) -> dict[str, Any]:
    """Evaluates prediction interval metrics leaving one agent out of the panel at a time."""
    s = get_settings()
    train_df, cal_df, test_df = _frames(features)
    names, cal_runs, test_runs = _panel_runs(train_df, cal_df, test_df, horizon)

    combinations = {"Full Panel": names}
    if len(names) > 2:  # leaving one out must still leave 2 agents to disagree
        for name in names:
            combinations[f"w/o {name}"] = [n for n in names if n != name]

    results = []
    for label, agents in combinations.items():
        cal_p, cal_s, cal_y = _flatten(cal_runs, set(agents))
        point, disp, y_true = _flatten(test_runs, set(agents))
        # The default CUAD interval, re-fitted for this panel: beta from its own
        # calibration spreads, one factor per lead time.
        beta = resolve_beta(s.spread_beta, cal_s)
        iv = apply_per_lead(point, disp, fit_per_lead(cal_p, cal_s, cal_y, horizon, s.alpha, beta=beta), alpha=s.alpha)
        # R2 only; adjusted R^2 for the ensembles is in the benchmark table.
        results.append({
            "Variant": label,
            "MAPE": mape(y_true, point),
            "R2": r2(y_true, point),
            **_interval_metrics(y_true, iv.lo, iv.hi, s.alpha),
        })

    return {"results": results, "agents": names}


def run_conformal_ablation(features: pd.DataFrame, horizon: int = 24) -> dict[str, Any]:
    """Compares different conformal modes (Split, Two-sided, ACI, Constant Width) and Direct QR."""
    s = get_settings()
    train_df, cal_df, test_df = _frames(features)
    _, cal_runs, test_runs = _panel_runs(train_df, cal_df, test_df, horizon)
    cal_p, cal_s, cal_y = _flatten(cal_runs)
    point, disp, y_true = _flatten(test_runs)

    results = []
    beta = resolve_beta(s.spread_beta, cal_s)

    # 1. CUAD default: split conformal, one factor per lead time
    lead_cal = fit_per_lead(cal_p, cal_s, cal_y, horizon, s.alpha, beta=beta)
    iv = apply_per_lead(point, disp, lead_cal, alpha=s.alpha)
    results.append({"Mode": "Split Conformal, per lead (CUAD)", **_interval_metrics(y_true, iv.lo, iv.hi, s.alpha)})

    # 2. Split conformal, one factor pooled over all leads
    q_split = fit_split_conformal(cal_p, cal_s, cal_y, s.alpha, beta=beta)
    iv = apply_interval(point, disp, q_split, alpha=s.alpha, beta=beta)
    results.append({"Mode": "Split Conformal, pooled", **_interval_metrics(y_true, iv.lo, iv.hi, s.alpha)})

    # 3. Two-sided Conformal
    q_lo, q_hi = fit_two_sided(cal_p, cal_s, cal_y, s.alpha, beta=beta)
    iv = apply_two_sided(point, disp, q_lo, q_hi, alpha=s.alpha, beta=beta)
    results.append({"Mode": "Two-sided Conformal", **_interval_metrics(y_true, iv.lo, iv.hi, s.alpha)})

    # 4. Adaptive Conformal (ACI)
    aci_lo, aci_hi = aci_by_lead(
        (cal_p, cal_s, cal_y), (point, disp, y_true), horizon, s.eval_roll_step, s.alpha, s.aci_gamma, beta=beta
    )
    results.append({"Mode": "Adaptive Conformal (ACI)", **_interval_metrics(y_true, aci_lo, aci_hi, s.alpha)})

    # 5. Constant Width Conformal (Naive CP)
    q_const = fit_constant_width(cal_p, cal_y, s.alpha)
    iv = apply_constant_width(point, q_const, alpha=s.alpha)
    results.append({"Mode": "Constant Width CP", **_interval_metrics(y_true, iv.lo, iv.hi, s.alpha)})

    # 6. Direct Quantile Regression (No CP): the quantile agent's own bands,
    # fit once and forecast at the same test origins.
    qr = fit_agent("quantile", train_df, horizon)
    history = pd.concat([train_df, cal_df], ignore_index=True)
    qr_lo: list[float] = []
    qr_hi: list[float] = []
    qr_y: list[float] = []
    for outs, y in _panel_origin_outputs([qr], history, test_df, horizon, s.eval_roll_step, min_agents=1):
        bands = outs[0].quantiles or {}
        q05 = bands.get(0.05, bands.get(0.1, []))
        q95 = bands.get(0.95, bands.get(0.9, []))
        if len(q05) == horizon and len(q95) == horizon:
            qr_lo.extend(q05)
            qr_hi.extend(q95)
            qr_y.extend(y)
    if qr_y:
        results.append({"Mode": "Direct Quantile Regression", **_interval_metrics(qr_y, qr_lo, qr_hi, s.alpha)})

    return {"results": results, "beta": beta, "q_hat_by_lead": list(lead_cal.q_hat)}
