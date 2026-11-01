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

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from typing import Any

import numpy as np
import pandas as pd

from cuad.agents.base import AgentConfig
from cuad.agents.registry import AGENT_CLASSES, build_panel, create_agent, get_agent_hyperparams
from cuad.agents.tools import fit_agent, predict_context, set_global_seeds
from cuad.config.settings import get_settings
from cuad.data.schemas import AgentOutput
from cuad.data.splits import load_splits, slice_by_split
from cuad.uncertainty.aggregate import combine
from cuad.uncertainty.conformal import (
    aci_by_lead,
    apply_constant_width,
    apply_interval,
    fit_constant_width,
    fit_split_conformal,
)
from cuad.uncertainty.disagreement import spread


# ---------------------------------------------------------------------------
# Rolling-origin evaluation helper
# ---------------------------------------------------------------------------

# Baselines that are a single panel agent: method name -> agent name.
_SINGLE_AGENT_METHODS: dict[str, str] = {
    "sarima": "sarima",
    "quantile": "quantile",
    "lightgbm_only": "lightgbm",
}

# Baselines refit from scratch at every origin. These dominate the benchmark's
# runtime, so with several cores the refits run in parallel worker processes.
_REFIT_METHODS = frozenset({"ets", "prophet"})

# Set in each worker by _init_refit_worker: train + cal + test (timestamp, load_mw).
_refit_history: pd.DataFrame | None = None


def _refit_workers() -> int:
    """Cores granted to the job: NSLOTS is set by SGE from ``-pe omp N``."""
    try:
        return max(1, int(os.environ.get("NSLOTS", "1")))
    except ValueError:
        return 1


def _init_refit_worker(history: pd.DataFrame) -> None:
    global _refit_history
    _refit_history = history
    # One thread per worker, so N workers use N cores rather than N x NSLOTS.
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(1)
    except ImportError:
        pass


def _refit_one(task: tuple[str, int, int]) -> list[float]:
    method, end, horizon = task
    history = _refit_history.iloc[:end]
    if method == "ets":
        return ets_forecast(history, horizon)
    return prophet_forecast(history, horizon)


def _parallel_refits(
    method: str,
    history: pd.DataFrame,
    ends: list[int],
    horizon: int,
    workers: int,
) -> list[list[float]] | None:
    """Forecast from ``history.iloc[:end]`` for each end, in order.

    Returns None if the worker pool itself fails, so the caller refits serially.
    A failing fit raises exactly as it would in the serial loop.
    """
    try:
        with ProcessPoolExecutor(
            max_workers=min(workers, len(ends)),
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_refit_worker,
            initargs=(history,),
        ) as pool:
            return list(pool.map(_refit_one, [(method, end, horizon) for end in ends]))
    except (BrokenProcessPool, OSError) as e:
        print(f"[WARN] Parallel {method} refits failed ({e}); refitting serially")
        return None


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
    all_spread: list[float] = []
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

    # Single-agent baselines are fit once on the train split, then forecast each
    # origin from that origin's own recent context (predict only, no refitting).
    single_agent = None
    if method in _SINGLE_AGENT_METHODS:
        single_agent = fit_agent(_SINGLE_AGENT_METHODS[method], train_df, horizon)

    constant_width_q: float | None = None
    if method == "constant_width":
        if _trained_panel is None:
            raise ValueError("constant_width requires a pre-trained panel")
        cal_p, _, cal_y_vals = _calibrate_panel(_trained_panel, cal_df, train_df, horizon)
        constant_width_q = fit_constant_width(cal_p, cal_y_vals, s.alpha)

    # Same histories as the loop below, fitted up front across the job's cores.
    refits: dict[int, list[float]] = {}
    workers = _refit_workers()
    if method in _REFIT_METHODS and workers > 1:
        full = pd.concat([train_df, cal_df, test_df], ignore_index=True)[["timestamp", "load_mw"]]
        start = len(train_df) + len(cal_df)
        todo = [o for o in origins if o + horizon <= n_test]
        y_hats = _parallel_refits(method, full, [start + o for o in todo], horizon, workers)
        if y_hats is not None:
            refits = dict(zip(todo, y_hats))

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
            y_hat = refits[o] if o in refits else ets_forecast(history, horizon)

            all_y_true.extend(y_true_slice)
            all_point.extend(y_hat)

        elif method == "prophet":
            y_hat = refits[o] if o in refits else prophet_forecast(history, horizon)

            all_y_true.extend(y_true_slice)
            all_point.extend(y_hat)

        elif method == "nbeats":
            y_hat = nbeats_agent.predict(history, horizon).y_hat
            all_y_true.extend(y_true_slice)
            all_point.extend(y_hat)

        elif method in _SINGLE_AGENT_METHODS:
            out = single_agent.predict(predict_context(ctx), horizon)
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
            panel_outs = [agent.predict(predict_context(ctx), horizon) for agent in _trained_panel]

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
            panel_outs = [agent.predict(predict_context(ctx), horizon) for agent in _trained_panel]
            point = combine(panel_outs, method=s.combine_method)
            disp = spread(panel_outs, metric=s.spread_metric)
            iv = apply_interval(point, disp, _q_hat, alpha=s.alpha)
            all_y_true.extend(y_true_slice)
            all_point.extend(point)
            all_lo.extend(iv.lo)
            all_hi.extend(iv.hi)
            all_spread.extend(disp)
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
    if all_spread:
        result["spread"] = all_spread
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
        yearly_seasonality=True,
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
    """Train all panel agents on train_df once. Returns list of fitted agents.

    Uses tools.fit_agent, the same fit as the pipeline's R2 stage, so the
    benchmark and the live forecast share seeds and tuned hyperparameters.
    """
    s = get_settings()
    fitted = []
    for name in [a.name for a in build_panel(s)]:
        try:
            fitted.append(fit_agent(name, train_df, horizon))
        except Exception as e:
            print(f"[WARN] Failed to fit {name}: {e}")
    return fitted


def train_eval_panel(features: pd.DataFrame, horizon: int) -> list:
    """Train the panel on the train split, to share via run_baseline(trained_panel=...)."""
    splits = load_splits(get_settings().splits_path)
    return _train_panel_once(slice_by_split(features, splits, "train"), horizon)


def _panel_origin_outputs(
    fitted_panel: list,
    history_df: pd.DataFrame,
    target_df: pd.DataFrame,
    horizon: int,
    step: int,
    *,
    min_agents: int = 2,
) -> list[tuple[list[AgentOutput], list[float]]]:
    """Run fitted agents predict-only at rolling origins across target_df.

    Origin o forecasts from the 168 rows of history_df + target_df[:o] that end
    just before it, and is paired with the truth target_df[o : o + horizon].
    An agent that raises is dropped for that origin, and origins left with
    fewer than min_agents forecasts are skipped (no disagreement to measure).
    """
    runs: list[tuple[list[AgentOutput], list[float]]] = []
    tail = history_df.tail(168)
    for o in range(0, len(target_df) - horizon + 1, max(1, step)):
        ctx = predict_context(pd.concat([tail, target_df.iloc[:o]], ignore_index=True).tail(168))
        outs = []
        for agent in fitted_panel:
            try:
                outs.append(agent.predict(ctx, horizon))
            except Exception:
                continue
        if len(outs) < min_agents:
            continue
        runs.append((outs, target_df["load_mw"].iloc[o: o + horizon].astype(float).tolist()))
    return runs


def _calibrate_panel(
    fitted_panel: list,
    cal_df: pd.DataFrame,
    train_df: pd.DataFrame,
    horizon: int,
) -> tuple[list[float], list[float], list[float]]:
    """Run fitted agents over the calibration split (predict-only, no re-training).

    Returns (cal_point, cal_spread, cal_y_true) lists aligned by timestamp, one
    `horizon`-long block per origin, origins every eval_roll_step hours.
    """
    s = get_settings()
    cal_p: list[float] = []
    cal_s: list[float] = []
    cal_y: list[float] = []
    for outs, y in _panel_origin_outputs(fitted_panel, train_df, cal_df, horizon, s.eval_roll_step):
        cal_p.extend(combine(outs, method=s.combine_method))
        cal_s.extend(spread(outs, metric=s.spread_metric))
        cal_y.extend(y)
    return cal_p, cal_s, cal_y


def cuad_interval(
    train_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    test_df: pd.DataFrame,
    horizon: int,
    fitted_panel: list | None = None,
) -> dict[str, Any]:
    """Full CUAD pipeline with correct train-once / calibrate-once design.

    1. Train panel on train_df (once), unless an already fitted panel is passed.
    2. Predict across cal_df with rolling horizon-matched windows (no re-training).
    3. Fit split-conformal q_hat from calibration residuals.
    4. Run rolling-origin evaluation on test_df using frozen panel + q_hat.
    """
    s = get_settings()

    # Step 1: train panel once
    if fitted_panel is None:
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
    # ACI on the same forecasts: warmed up on calibration, then updated online
    # across the test origins as each hour is observed (reported as cuad_aci).
    result["aci_lo"], result["aci_hi"] = aci_by_lead(
        (cal_p, cal_s, cal_y),
        (result["point"], result["spread"], result["y_true"]),
        horizon, s.eval_roll_step, s.alpha, s.aci_gamma,
    )
    return result


# ---------------------------------------------------------------------------
# Public entry point (used by runner.py)
# ---------------------------------------------------------------------------

def run_baseline(
    name: str,
    features: pd.DataFrame,
    horizon: int = 24,
    *,
    trained_panel: list | None = None,
) -> dict[str, Any]:
    """Evaluate one benchmark method; cuad and constant_width reuse trained_panel if given."""
    s = get_settings()
    splits = load_splits(s.splits_path)
    train_df = slice_by_split(features, splits, "train")
    cal_df = slice_by_split(features, splits, "calibration")
    test_df = slice_by_split(features, splits, "test")
    step = s.eval_roll_step

    if name == "cuad":
        return cuad_interval(train_df, cal_df, test_df, horizon, fitted_panel=trained_panel)

    if name == "constant_width":
        if trained_panel is None:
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
