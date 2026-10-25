from __future__ import annotations

import time

from cuad.config.settings import get_settings
from cuad.data.schemas import AgentOutput
from cuad.eval.baselines import _calibrate_panel, _train_panel_once
from cuad.orchestration.audit import append_telemetry
from cuad.orchestration.nodes._helpers import load_frames, ts
from cuad.orchestration.state import ForecastState
from cuad.uncertainty.attribution import attribute
from cuad.uncertainty.conformal import (
    StreamPoint,
    adaptive_conformal,
    apply_constant_width,
    apply_interval,
    apply_two_sided,
    fit_constant_width,
    fit_split_conformal,
    fit_two_sided,
)


def r4_calibrate(state: ForecastState) -> ForecastState:
    t0 = time.perf_counter()
    s = get_settings()
    _, train_df, cal_df, _ = load_frames(state)
    horizon = state["horizon"]
    outputs = [AgentOutput.model_validate(o) for o in state["agent_outputs"]]
    point = state["point"]
    disp = state["disagreement"]

    # Calibrate the same panel that produced the forecast, exactly as the
    # benchmark does (eval.baselines.cuad_interval): train it once, run it
    # predict-only at rolling origins across the calibration split, and score
    # each origin against the `horizon` hours that follow it. The scores then
    # match the full-panel, horizon-step spread the interval is applied to.
    fitted_panel = _train_panel_once(train_df, horizon)
    cal_points, cal_spreads, cal_y = _calibrate_panel(fitted_panel, cal_df, train_df, horizon)

    # PANELCAST_UNCERTAINTY_MODE: split (default) / constant / two_sided / aci ("adaptive" is an alias)
    mode = s.conformal_mode.strip().lower()
    if mode in ("aci", "adaptive") and cal_points:
        stream = [StreamPoint(p, sp, y) for p, sp, y in zip(cal_points, cal_spreads, cal_y)]
        # A trailing label-free point yields the q_hat after every label is used.
        stream.append(StreamPoint(point[0], disp[0]))
        intervals = list(adaptive_conformal(stream, s.alpha, s.aci_gamma))
        q_hat = intervals[-1].q_hat
        interval = apply_interval(point, disp, q_hat, alpha=s.alpha)
    elif mode == "constant" and cal_points:
        q_hat = fit_constant_width(cal_points, cal_y, s.alpha)
        interval = apply_constant_width(point, q_hat, alpha=s.alpha)
    elif mode == "two_sided" or getattr(s, "two_sided_conformal", False):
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
