from __future__ import annotations

import time

from cuad.agents.tools import run_panel
from cuad.config.settings import get_settings
from cuad.data.schemas import AgentOutput
from cuad.orchestration.audit import append_telemetry
from cuad.orchestration.nodes._helpers import load_frames, ts
from cuad.orchestration.state import ForecastState
from cuad.uncertainty.aggregate import combine
from cuad.uncertainty.attribution import attribute
from cuad.uncertainty.conformal import (
    StreamPoint,
    adaptive_conformal,
    apply_interval,
    apply_two_sided,
    fit_split_conformal,
    fit_two_sided,
)
from cuad.uncertainty.disagreement import spread


def r4_calibrate(state: ForecastState) -> ForecastState:
    t0 = time.perf_counter()
    s = get_settings()
    _, train_df, cal_df, _ = load_frames(state)
    horizon = state["horizon"]
    outputs = [AgentOutput.model_validate(o) for o in state["agent_outputs"]]
    point = state["point"]
    disp = state["disagreement"]

    # If fast_calibration is enabled, use only fast agents for the calibration loop 
    # to avoid retraining expensive models (LSTM, foundation_ts) up to calibration_max_steps times.
    # Ridge + LightGBM are sufficient for accurate conformal quantile estimation.
    if s.fast_calibration:
        _CAL_AGENTS = [
            n for n in s.panel_names()
            if n not in {"lstm", "foundation_ts"}
        ] or ["ridge", "lightgbm"]
    else:
        _CAL_AGENTS = s.panel_names()

    cal_points: list[float] = []
    cal_spreads: list[float] = []
    cal_y: list[float] = []
    for i in range(min(len(cal_df) - horizon, s.calibration_max_steps)):
        window = cal_df.iloc[: i + 168]
        outs = run_panel(window, 1, train_df, parallel=False, agent_names=_CAL_AGENTS)
        cal_points.append(combine(outs, method=s.combine_method)[0])
        cal_spreads.append(spread(outs, metric=s.spread_metric)[0])
        cal_y.append(float(cal_df.iloc[i + 1]["load_mw"]))

    if s.conformal_mode == "adaptive" and cal_points:
        stream = [StreamPoint(p, sp, y) for p, sp, y in zip(cal_points, cal_spreads, cal_y)]
        intervals = list(adaptive_conformal(stream, s.alpha, s.aci_gamma))
        q_hat = intervals[-1].q_hat
        interval = apply_interval(point, disp, q_hat, alpha=s.alpha)
    elif getattr(s, "two_sided_conformal", False):
        q_lo, q_hi = fit_two_sided(cal_points, cal_spreads, cal_y, s.alpha)
        interval = apply_two_sided(point, disp, q_lo, q_hi, alpha=s.alpha)
        q_hat = interval.q_hat
    else:
        q_hat = fit_split_conformal(cal_points, cal_spreads, cal_y, s.alpha)
        interval = apply_interval(point, disp, q_hat, alpha=s.alpha)

    attr = attribute(outputs, point)
    run_path = s.runs_path / state["run_id"]
    ev = ts("r4_calibrate", f"q_hat={q_hat:.4f}", duration_ms=(time.perf_counter() - t0) * 1000)
    telemetry = list(state.get("telemetry") or [])
    telemetry.append(ev)
    append_telemetry(run_path, ev)
    return {
        **state,
        "interval": interval.model_dump(),
        "attribution": attr.model_dump(),
        "telemetry": telemetry,
        "_q_hat": q_hat,
    }
