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
from cuad.agents.tools import fit_agent, future_context, predict_context, set_global_seeds
from cuad.config.settings import get_settings
from cuad.data.schemas import AgentOutput
from cuad.data.sources.calendar import LOCAL_TZ
from cuad.data.splits import load_splits, slice_by_split
from cuad.uncertainty.aggregate import MIN_PANEL, combine, degraded_reason
from cuad.uncertainty.conformal import (
    LeadCalibration,
    aci_by_lead,
    apply_constant_width,
    apply_interval,
    apply_per_lead,
    fit_constant_width,
    fit_per_lead,
    fit_split_conformal,
    resolve_beta,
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

# {agent: {reason: count}}: panel forecasts left out, per origin, and why.
Exclusions = dict[str, dict[str, int]]
# {agent: [predict ms, one per origin]}: forecast cost of the usable forecasts.
Latencies = dict[str, list[float]]

# Hours of history in each origin's context. Chronos reads up to 512; every
# other member reads at most the last 168 (lags, LSTM lookback, seasonal naive).
CONTEXT_HOURS = 512


def forecast_origins(
    target_df: pd.DataFrame,
    horizon: int,
    step: int,
    origin_hour: int | None,
) -> tuple[list[int], int]:
    """Row positions in ``target_df`` where forecasts are issued, and their spacing.

    With ``origin_hour`` (default 0 = local midnight, PANELCAST_EVAL_ORIGIN_HOUR)
    there is one origin per day at that US/Eastern clock hour, found from the
    timestamps so it stays put across daylight saving; spacing 24 h. Lead h is
    then always the same clock hour. With None (or no timestamp column), every
    ``step`` rows from the start, as before. Only origins with a full
    ``horizon`` of truth after them are returned.
    """
    n = len(target_df)
    if origin_hour is not None and "timestamp" in target_df.columns:
        local_hour = pd.to_datetime(target_df["timestamp"], utc=True).dt.tz_convert(LOCAL_TZ).dt.hour.to_numpy()
        return [int(i) for i in np.flatnonzero(local_hour == origin_hour) if i + horizon <= n], 24
    step = max(1, step)
    return list(range(0, n - horizon + 1, step)), step


def _note_exclusion(exclusions: Exclusions | None, agent: str, reason: str) -> None:
    if exclusions is not None:
        per_agent = exclusions.setdefault(agent, {})
        per_agent[reason] = per_agent.get(reason, 0) + 1


def _panel_forecasts(
    fitted_panel: list,
    ctx: pd.DataFrame,
    future: pd.DataFrame | None,
    horizon: int,
    exclusions: Exclusions | None = None,
    latencies: Latencies | None = None,
) -> list[AgentOutput]:
    """Every fitted agent's forecast for one origin, usable ones only.

    An agent that raises, or returns an error / stub / fallback forecast
    (``aggregate.degraded_reason``), is left out of this origin's point and
    disagreement rather than averaged in, and counted in ``exclusions``. The
    usable forecasts' predict times go to ``latencies``.
    """
    outs: list[AgentOutput] = []
    for agent in fitted_panel:
        try:
            out = agent.predict(ctx, horizon, future=future)
        except Exception:
            _note_exclusion(exclusions, agent.name, "error")
            continue
        reason = degraded_reason(out)
        if reason:
            _note_exclusion(exclusions, agent.name, reason)
        else:
            outs.append(out)
            if latencies is not None:
                latencies.setdefault(agent.name, []).append(float(out.latency_ms))
    return outs


def _origin_inputs(history: pd.DataFrame, target_df: pd.DataFrame, o: int, horizon: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(context, future) for origin o: the CONTEXT_HOURS before it, and the forecast hours' exogenous rows."""
    recent = pd.concat([history.tail(CONTEXT_HOURS), target_df.iloc[:o]], ignore_index=True)
    return predict_context(recent.tail(CONTEXT_HOURS)), future_context(target_df.iloc[o: o + horizon])


def _cost_summary(fitted_panel: list, latencies: Latencies) -> dict[str, dict[str, float | int | None]]:
    """Per member: fit seconds and predict ms per origin (paper Table 5)."""
    out: dict[str, dict[str, float | int | None]] = {}
    for agent in fitted_panel:
        ms = np.asarray(latencies.get(agent.name, []), dtype=float)
        out[agent.name] = {
            "fit_s": getattr(agent, "fit_seconds", None),
            "predict_ms_mean": float(ms.mean()) if ms.size else None,
            "predict_ms_median": float(np.median(ms)) if ms.size else None,
            "n_predictions": int(ms.size),
        }
    return out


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
    _q_hat: LeadCalibration | float | None = None,
    _exclusions: Exclusions | None = None,
    _latencies: Latencies | None = None,
) -> dict[str, Any]:
    """Evaluate *method* with rolling forecast origins across the full test set.

    Origins come from ``forecast_origins``: by default one per day at local
    midnight (PANELCAST_EVAL_ORIGIN_HOUR), otherwise every ``step`` rows.
    For each origin ``o``:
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
        Calibration for "cuad", fitted once: a LeadCalibration (one factor
        per lead, plus beta) or a single pooled factor with no beta.
    """
    s = get_settings()
    set_global_seeds(s.seed)

    all_y_true: list[float] = []
    all_point: list[float] = []
    all_lo: list[float] = []
    all_hi: list[float] = []
    all_spread: list[float] = []
    has_interval = False
    degraded: dict[str, int] = {}  # single-model rows: origins whose forecast was a fallback

    n_test = len(test_df)
    origins, _ = forecast_origins(test_df, horizon, step, s.origin_hour())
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
        ctx = history.tail(CONTEXT_HOURS)
        y_true_slice = test_df["load_mw"].iloc[o: o + horizon].tolist()

        if len(y_true_slice) < horizon:
            continue  # skip incomplete final window

        # The forecast hours' weather and calendar (never their load).
        future = future_context(test_df.iloc[o: o + horizon])
        if method in ("constant_width", "cuad"):
            panel_outs = _panel_forecasts(
                _trained_panel or [], predict_context(ctx), future, horizon, _exclusions, _latencies
            )
            if len(panel_outs) < MIN_PANEL:
                # Skipping the origin would score CUAD on different hours from
                # every other method; a panel this broken must fail loudly.
                raise RuntimeError(
                    f"only {len(panel_outs)} usable panel forecast(s) at test origin {o}; "
                    f"exclusions so far: {_exclusions}"
                )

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
            out = nbeats_agent.predict(history, horizon)
            if degraded_reason(out):
                degraded[degraded_reason(out)] = degraded.get(degraded_reason(out), 0) + 1
            all_y_true.extend(y_true_slice)
            all_point.extend(out.y_hat)

        elif method in _SINGLE_AGENT_METHODS:
            out = single_agent.predict(predict_context(ctx), horizon, future=future)
            if degraded_reason(out):
                degraded[degraded_reason(out)] = degraded.get(degraded_reason(out), 0) + 1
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
            # panel_outs: the pre-trained agents, predict-only, usable forecasts only
            point = combine(panel_outs, method=s.combine_method)
            disp = spread(panel_outs, metric=s.spread_metric)
            if isinstance(_q_hat, LeadCalibration):
                iv = apply_per_lead(point, disp, _q_hat, alpha=s.alpha)
            else:
                iv = apply_interval(point, disp, _q_hat, alpha=s.alpha)
            all_y_true.extend(y_true_slice)
            all_point.extend(point)
            all_lo.extend(iv.lo)
            all_hi.extend(iv.hi)
            all_spread.extend(disp)
            has_interval = True

    n_scored = len(all_y_true) // max(1, horizon)
    if degraded and sum(degraded.values()) >= n_scored > 0:
        # Every forecast was a fallback (e.g. nbeats without neuralforecast):
        # the row would report seasonal naive under this method's name.
        raise RuntimeError(
            f"{method}: every one of {n_scored} forecasts was a fallback {degraded}; "
            "install its backend rather than report this row"
        )
    result: dict[str, Any] = {
        "method": method,
        "y_true": all_y_true,
        "point": all_point,
        "n_origins": len(origins),
    }
    if degraded:
        result["degraded_origins"] = degraded  # some origins fell back (row still reported)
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

    # Damped additive trend (Gardner & McKenzie 1985), the standard Holt-Winters
    # benchmark. An undamped trend fitted at a midnight origin extrapolates the
    # overnight fall in load across the whole day: on the 2024 test year its
    # error grew from 2 % at lead 1 to 36 % at lead 24 (18.9 % MAPE, worse than
    # seasonal naive), which made ETS a strawman rather than a baseline.
    model = ExponentialSmoothing(
        y,
        trend="add",
        damped_trend=True,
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
    min_agents: int = MIN_PANEL,
    exclusions: Exclusions | None = None,
    latencies: Latencies | None = None,
) -> list[tuple[list[AgentOutput], list[float]]]:
    """Run fitted agents predict-only at rolling origins across target_df.

    Origins come from ``forecast_origins`` (daily at local midnight by
    default). Origin o forecasts from the CONTEXT_HOURS rows of history_df +
    target_df[:o] that end just before it, given the forecast hours' exogenous
    rows (weather, calendar), and is paired with the truth
    target_df[o : o + horizon]. Unusable forecasts are left out
    (``_panel_forecasts``), and origins left with fewer than min_agents
    forecasts are skipped (no disagreement to measure) and counted under the
    key "_origins_skipped".
    """
    runs: list[tuple[list[AgentOutput], list[float]]] = []
    origins, _ = forecast_origins(target_df, horizon, step, get_settings().origin_hour())
    for o in origins:
        ctx, future = _origin_inputs(history_df, target_df, o, horizon)
        outs = _panel_forecasts(fitted_panel, ctx, future, horizon, exclusions, latencies)
        if len(outs) < min_agents:
            _note_exclusion(exclusions, "_origins_skipped", f"fewer than {min_agents} usable")
            continue
        runs.append((outs, target_df["load_mw"].iloc[o: o + horizon].astype(float).tolist()))
    return runs


def _calibrate_panel(
    fitted_panel: list,
    cal_df: pd.DataFrame,
    train_df: pd.DataFrame,
    horizon: int,
    exclusions: Exclusions | None = None,
    latencies: Latencies | None = None,
) -> tuple[list[float], list[float], list[float]]:
    """Run fitted agents over the calibration split (predict-only, no re-training).

    Returns (cal_point, cal_spread, cal_y_true) lists aligned by timestamp, one
    `horizon`-long block per origin, at the same origins rule as the test
    split (``forecast_origins``).
    """
    s = get_settings()
    cal_p: list[float] = []
    cal_s: list[float] = []
    cal_y: list[float] = []
    for outs, y in _panel_origin_outputs(
        fitted_panel, train_df, cal_df, horizon, s.eval_roll_step, exclusions=exclusions, latencies=latencies
    ):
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
    3. Fix beta from the calibration spreads, then fit one split-conformal
       factor per lead time on |y - point| / (spread + beta).
    4. Run rolling-origin evaluation on test_df using frozen panel + factors.

    On the same test forecasts it also returns the pooled single-factor
    interval (pooled_lo / pooled_hi, reported as cuad_pooled) and the ACI
    interval (aci_lo / aci_hi, reported as cuad_aci), both with the same beta.
    """
    s = get_settings()

    # Step 1: train panel once
    if fitted_panel is None:
        fitted_panel = _train_panel_once(train_df, horizon)

    # Step 2+3: calibrate
    cal_excluded: Exclusions = {}
    latencies: Latencies = {}
    cal_p, cal_s, cal_y = _calibrate_panel(
        fitted_panel, cal_df, train_df, horizon, exclusions=cal_excluded, latencies=latencies
    )
    n_cal_origins = len(forecast_origins(cal_df, horizon, s.eval_roll_step, s.origin_hour())[0])
    # Hours between test origins: ACI uses it to know when a lead's label is observed.
    test_origins, spacing = forecast_origins(test_df, horizon, s.eval_roll_step, s.origin_hour())
    never_usable = [
        a.name for a in fitted_panel if sum(cal_excluded.get(a.name, {}).values()) >= n_cal_origins > 0
    ]
    if never_usable:
        # e.g. foundation_ts without Chronos, lstm without torch: a member that
        # never produces a real forecast means the panel is not what it claims.
        raise RuntimeError(
            f"panel member(s) {never_usable} produced no usable forecast at any of the "
            f"{n_cal_origins} calibration origins: {cal_excluded}. Install the backend or "
            "remove them from PANELCAST_AGENTS_PANEL."
        )
    beta = resolve_beta(s.spread_beta, cal_s)
    lead_cal = fit_per_lead(cal_p, cal_s, cal_y, horizon, s.alpha, beta=beta)

    # Step 4: rolling test evaluation
    test_excluded: Exclusions = {}
    result = rolling_origin_eval(
        "cuad",
        pd.concat([train_df, cal_df, test_df]),  # pass full for context building
        horizon,
        train_df=train_df,
        cal_df=cal_df,
        test_df=test_df,
        step=s.eval_roll_step,
        _trained_panel=fitted_panel,
        _q_hat=lead_cal,
        _exclusions=test_excluded,
        _latencies=latencies,
    )
    # How often each member was left out, and why (paper Section 3.5).
    result["exclusions"] = {"calibration": cal_excluded, "test": test_excluded}
    # What each member costs: fit seconds, predict ms per origin (Table 5).
    result["cost"] = _cost_summary(fitted_panel, latencies)
    result["origins"] = {
        "origin_hour_local": s.origin_hour(),
        "spacing_h": spacing,
        "n_calibration": n_cal_origins,
        "n_test": len(test_origins),
    }
    result["q_hat"] = float(np.mean(lead_cal.q_hat))
    result["q_hat_by_lead"] = list(lead_cal.q_hat)
    result["beta"] = beta
    result["agents"] = [a.name for a in fitted_panel]
    # Pooled: one factor for every lead (the ablation of per-lead calibration).
    pooled_q = fit_split_conformal(cal_p, cal_s, cal_y, s.alpha, beta=beta)
    pooled = apply_interval(result["point"], result["spread"], pooled_q, alpha=s.alpha, beta=beta)
    result["pooled_q_hat"] = pooled_q
    result["pooled_lo"], result["pooled_hi"] = pooled.lo, pooled.hi
    # ACI on the same forecasts: warmed up on calibration, then updated online
    # across the test origins as each hour is observed (reported as cuad_aci).
    result["aci_lo"], result["aci_hi"] = aci_by_lead(
        (cal_p, cal_s, cal_y),
        (result["point"], result["spread"], result["y_true"]),
        horizon, spacing, s.alpha, s.aci_gamma, beta=beta,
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
