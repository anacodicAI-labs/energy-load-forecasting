"""Baseline evaluation functions for CUAD-STLF.

Key design decisions
--------------------
* **Rolling-origin evaluation**: ``rolling_origin_eval`` generates many forecast
  origins across the test set (stride = ``s.eval_roll_step``, default 24 h),
  producing hundreds of (y_true, y_hat) pairs rather than a single 24-point
  window.  This makes all reported metrics statistically valid.

* **Correct conformal calibration**: ``cuad_interval`` trains the panel once on
  the train split, then runs the trained agents over the *entire* calibration
  split to collect residuals.  The conformal quantile q_hat is then fit on those
  residuals — no re-training at every calibration step.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from cuad.agents.base import FEATURE_COLS, AgentConfig
from cuad.agents.registry import AGENT_CLASSES, build_panel, create_agent, get_agent_hyperparams
from cuad.agents.tools import forecast, set_global_seeds
from cuad.config.settings import get_settings
from cuad.data.schemas import AgentOutput
from cuad.data.splits import load_splits, slice_by_split
from cuad.uncertainty.aggregate import combine
from cuad.uncertainty.conformal import (
    apply_constant_width,
    apply_interval,
    fit_constant_width,
    fit_split_conformal,
)
from cuad.uncertainty.disagreement import spread


# ---------------------------------------------------------------------------
# Rolling-origin evaluation helper
# ---------------------------------------------------------------------------

def rolling_origin_eval(
    method: str,
    features: pd.DataFrame,
    horizon: int,
    *,
    train_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    test_df: pd.DataFrame,
    step: int,
    _trained_panel: list | None = None,
    _q_hat: float | None = None,
) -> dict[str, Any]:
    """Evaluate *method* with rolling forecast origins across the full test set.

    For each origin ``o`` in ``range(0, len(test_df) - horizon, step)``:
      1. Build a context window ending immediately before the origin.
      2. Generate a ``horizon``-step forecast.
      3. Collect the corresponding ground-truth values.

    Returns aggregated y_true, point forecasts, and (if applicable) lo/hi
    across **all** origins concatenated — giving hundreds to thousands of
    evaluation points.

    Parameters
    ----------
    _trained_panel:
        Pre-trained panel agents (avoids re-training per origin for CUAD).
    _q_hat:
        Pre-computed conformal quantile (avoids re-calibrating per origin).
    """
    s = get_settings()
    set_global_seeds(s.seed)

    all_y_true: list[float] = []
    all_point: list[float] = []
    all_lo: list[float] = []
    all_hi: list[float] = []
    has_interval = False

    n_test = len(test_df)
    origins = list(range(0, n_test - horizon + 1, step))
    if not origins:
        origins = [0]

    if method == "nbeats":
        hyperparams = get_agent_hyperparams("nbeats", s)
        nbeats_agent = create_agent(
            "nbeats",
            hyperparams=hyperparams,
            settings=s,
        )
        nbeats_agent.fit(
            train_df,
            train_df["load_mw"],
            AgentConfig(horizon=horizon, hyperparams=hyperparams),
        )

    constant_width_q: float | None = None
    if method == "constant_width":
        if _trained_panel is None:
            raise ValueError("constant_width requires a pre-trained panel")
        cal_p = cal_df["load_mw"].iloc[:-1].tolist()[:400]
        cal_y_vals = cal_df["load_mw"].iloc[1:].tolist()[:400]
        constant_width_q = fit_constant_width(cal_p, cal_y_vals, s.alpha)

    for o in origins:
        history = pd.concat(
            [
                train_df,
                cal_df,
                test_df.iloc[:o],
            ],
            ignore_index=True,
        )
        ctx = history.tail(168)
        y_true_slice = test_df["load_mw"].iloc[o: o + horizon].tolist()

        if len(y_true_slice) < horizon:
            continue  # skip incomplete final window

        if method == "seasonal_naive":
            y_hat = seasonal_naive(ctx, horizon)
            all_y_true.extend(y_true_slice)
            all_point.extend(y_hat)

        elif method == "ets":
            y_hat = ets_forecast(history, horizon)

            all_y_true.extend(y_true_slice)
            all_point.extend(y_hat)

        elif method == "prophet":
            y_hat = prophet_forecast(history, horizon)

            all_y_true.extend(y_true_slice)
            all_point.extend(y_hat)

        elif method == "nbeats":
            y_hat = nbeats_agent.predict(history, horizon).y_hat
            all_y_true.extend(y_true_slice)
            all_point.extend(y_hat)

        elif method in ("sarima", "quantile", "lightgbm_only"):
            agent_name = "sarima" if method == "sarima" else(
                "quantile" if method == "quantile" else "lightgbm")
            
            out = forecast(agent_name, ctx, horizon, train_df=train_df)
            all_y_true.extend(y_true_slice)
            all_point.extend(out.y_hat)
            if method == "quantile" and out.quantiles is not None:
                q05 = out.quantiles.get(0.05, out.quantiles.get(0.1, []))
                q95 = out.quantiles.get(0.95, out.quantiles.get(0.9, []))
                if len(q05) == horizon and len(q95) == horizon:
                    all_lo.extend(q05)
                    all_hi.extend(q95)
                    has_interval = True

        elif method == "constant_width":
            cols = [c for c in FEATURE_COLS + ["load_mw"] if c in ctx.columns]
            panel_outs = []

            for agent in _trained_panel:
                out = agent.predict(ctx[cols].dropna(), horizon)
                panel_outs.append(out)

            point = combine(panel_outs, method=s.combine_method)
            iv = apply_constant_width(point, constant_width_q, alpha=s.alpha,)

            all_y_true.extend(y_true_slice)
            all_point.extend(point)
            all_lo.extend(iv.lo)
            all_hi.extend(iv.hi)
            has_interval = True

        elif method == "cuad":
            if _trained_panel is None or _q_hat is None:
                raise ValueError("CUAD rolling eval requires pre-trained panel and q_hat")
            # Re-run pre-trained agents in predict-only mode
            panel_outs = []
            for agent in _trained_panel:
                cols = [c for c in FEATURE_COLS + ["load_mw"] if c in ctx.columns]
                out = agent.predict(ctx[cols].dropna(), horizon)
                panel_outs.append(out)
            point = combine(panel_outs, method=s.combine_method)
            disp = spread(panel_outs, metric=s.spread_metric)
            iv = apply_interval(point, disp, _q_hat, alpha=s.alpha)
            all_y_true.extend(y_true_slice)
            all_point.extend(point)
            all_lo.extend(iv.lo)
            all_hi.extend(iv.hi)
            has_interval = True

    result: dict[str, Any] = {
        "method": method,
        "y_true": all_y_true,
        "point": all_point,
        "n_origins": len(origins),
    }
    if has_interval and all_lo:
        result["lo"] = all_lo
        result["hi"] = all_hi
    return result


# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------

def seasonal_naive(features: pd.DataFrame, horizon: int) -> list[float]:
    y = features["load_mw"]
    if len(y) < 168:
        last = float(y.iloc[-1])
        return [last] * horizon
    return [float(y.iloc[-168 + (h % 168)]) for h in range(horizon)]

def ets_forecast(
    history: pd.DataFrame,
    horizon: int,
) -> list[float]:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    y = history["load_mw"].dropna().astype(float)

    model = ExponentialSmoothing(
        y,
        trend="add",
        seasonal="add",
        seasonal_periods=24,
        initialization_method="estimated",
    )

    fitted = model.fit(optimized=True)
    prediction = fitted.forecast(horizon)

    return prediction.astype(float).tolist()


def prophet_forecast(
    history: pd.DataFrame,
    horizon: int,
) -> list[float]:
    from prophet import Prophet

    prophet_df = (
        history[["timestamp", "load_mw"]]
        .dropna()
        .rename(columns={
            "timestamp": "ds",
            "load_mw": "y",
        })
    )
    prophet_df["ds"] = (
    pd.to_datetime(prophet_df["ds"], utc=True).dt.tz_localize(None))

    model = Prophet(
        daily_seasonality=True,
        weekly_seasonality=True,
        yearly_seasonality=False,
    )
    model.fit(prophet_df)

    future = model.make_future_dataframe(
        periods=horizon,
        freq="h",
        include_history=False,
    )

    prediction = model.predict(future)

    return prediction["yhat"].astype(float).tolist()


def constant_width_conformal(
    cal_points: list[float],
    cal_y: list[float],
    point: list[float],
    alpha: float,
) -> tuple[list[float], list[float], float]:
    q = fit_constant_width(cal_points, cal_y, alpha)
    iv = apply_constant_width(point, q, alpha=alpha)
    return iv.lo, iv.hi, q


def _train_panel_once(train_df: pd.DataFrame, horizon: int) -> list:
    """Train all panel agents on train_df once. Returns list of fitted agents."""
    s = get_settings()
    set_global_seeds(s.seed)
    panel = build_panel(s)
    cols = [c for c in FEATURE_COLS if c in train_df.columns]
    cfg = AgentConfig(horizon=horizon)
    fitted = []
    for agent in panel:
        try:
            agent.fit(train_df[cols + ["load_mw"]].dropna(), train_df["load_mw"].dropna(), cfg)
            fitted.append(agent)
        except Exception as e:
            print(f"[WARN] Failed to fit {agent.name}: {e}")
    return fitted


def _calibrate_panel(
    fitted_panel: list,
    cal_df: pd.DataFrame,
    train_df: pd.DataFrame,
    horizon: int,
) -> tuple[list[float], list[float], list[float]]:
    """Run fitted agents over the calibration split (predict-only, no re-training).

    Returns (cal_point, cal_spread, cal_y_true) lists aligned by timestamp.
    Uses a rolling 168-row context window at each calibration step.
    """
    s = get_settings()
    cols = [c for c in FEATURE_COLS + ["load_mw"] if c in cal_df.columns]
    cal_p: list[float] = []
    cal_s: list[float] = []
    cal_y: list[float] = []

    # Use every eval_roll_step-th hour in the calibration set as an origin
    step = max(1, s.eval_roll_step)
    for o in range(0, len(cal_df) - horizon + 1, step):
        history = pd.concat([train_df, cal_df.iloc[:o]], ignore_index=True)
        ctx = history.tail(168)
        if len(ctx) < 1:
            continue
        panel_outs = []
        for agent in fitted_panel:
            try:
                out = agent.predict(ctx[cols].dropna(), horizon)
                panel_outs.append(out)
            except Exception:
                continue
        if len(panel_outs) < 2:
            continue
        cal_p.extend(combine(panel_outs, method=s.combine_method))
        cal_s.extend(spread(panel_outs, metric=s.spread_metric))
        cal_y.extend(cal_df["load_mw"].iloc[o: o + horizon].astype(float).tolist())

    return cal_p, cal_s, cal_y


def cuad_interval(
    train_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    test_df: pd.DataFrame,
    horizon: int,
) -> dict[str, Any]:
    """Full CUAD pipeline with correct train-once / calibrate-once design.

    1. Train panel on train_df (once).
    2. Predict across cal_df with rolling horizon-matched windows (no re-training).
    3. Fit split-conformal q_hat from calibration residuals.
    4. Run rolling-origin evaluation on test_df using frozen panel + q_hat.
    """
    s = get_settings()

    # Step 1: train panel once
    fitted_panel = _train_panel_once(train_df, horizon)

    # Step 2+3: calibrate
    cal_p, cal_s, cal_y = _calibrate_panel(fitted_panel, cal_df, train_df, horizon)
    q_hat = fit_split_conformal(cal_p, cal_s, cal_y, s.alpha)

    # Step 4: rolling test evaluation
    result = rolling_origin_eval(
        "cuad",
        pd.concat([train_df, cal_df, test_df]),  # pass full for context building
        horizon,
        train_df=train_df,
        cal_df=cal_df,
        test_df=test_df,
        step=s.eval_roll_step,
        _trained_panel=fitted_panel,
        _q_hat=q_hat,
    )
    result["q_hat"] = q_hat
    result["agents"] = [a.name for a in fitted_panel]
    return result


# ---------------------------------------------------------------------------
# Public entry point (used by runner.py)
# ---------------------------------------------------------------------------

def run_baseline(name: str, features: pd.DataFrame, horizon: int = 24) -> dict[str, Any]:
    s = get_settings()
    splits = load_splits(s.splits_path)
    train_df = slice_by_split(features, splits, "train")
    cal_df = slice_by_split(features, splits, "calibration")
    test_df = slice_by_split(features, splits, "test")
    step = s.eval_roll_step
    trained_panel = None

    if name == "cuad":
        return cuad_interval(train_df, cal_df, test_df, horizon)

    if name == "constant_width":
        trained_panel = _train_panel_once(train_df, horizon)
        return rolling_origin_eval(
        name,
        features,
        horizon,
        train_df=train_df, cal_df=cal_df, test_df=test_df,
        step=step,
        _trained_panel=trained_panel,
        )

    # All other methods: rolling-origin over test set, train once
    return rolling_origin_eval(
        name,
        features,
        horizon,
        train_df=train_df,
        cal_df=cal_df,
        test_df=test_df,
        step=step,
    )
