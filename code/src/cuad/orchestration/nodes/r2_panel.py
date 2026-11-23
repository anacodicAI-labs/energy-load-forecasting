from __future__ import annotations

import time

from cuad.config.settings import get_settings
from cuad.orchestration.audit import append_telemetry
from cuad.orchestration.nodes._helpers import load_frames, ts
from cuad.orchestration.state import ForecastState


def r2_panel(state: ForecastState) -> ForecastState:
    from cuad.agents.tools import future_context, run_panel

    t0 = time.perf_counter()
    s = get_settings()
    _, train_df, cal_df, test_df = load_frames(state)
    horizon = state["horizon"]
    # Forecast the hours right after the context: the first test hours (or the
    # first calibration hours if calibration is too short to be the context).
    # Their weather and calendar are known under the evaluation protocol.
    ctx, upcoming = (cal_df, test_df) if len(cal_df) > horizon else (train_df, cal_df)
    future = future_context(upcoming.head(horizon)) if len(upcoming) else None
    agent_outputs = run_panel(ctx, horizon, train_df, parallel=s.parallel_agents, future=future)
    run_path = s.runs_path / state["run_id"]
    ev = ts("r2_panel", f"agents={len(agent_outputs)}", duration_ms=(time.perf_counter() - t0) * 1000)
    ev["cost_usd"] = sum(o.cost_usd or 0.0 for o in agent_outputs)
    telemetry = list(state.get("telemetry") or [])
    telemetry.append(ev)
    append_telemetry(run_path, ev)
    return {**state, "agent_outputs": [o.model_dump() for o in agent_outputs], "telemetry": telemetry}
