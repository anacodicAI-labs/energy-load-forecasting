from __future__ import annotations

import time

from cuad.config.settings import get_settings
from cuad.data.schemas import AgentOutput
from cuad.orchestration.audit import append_telemetry
from cuad.orchestration.nodes._helpers import ts
from cuad.orchestration.state import ForecastState
from cuad.uncertainty.aggregate import combine
from cuad.uncertainty.disagreement import spread


def r3_aggregate(state: ForecastState) -> ForecastState:
    t0 = time.perf_counter()
    s = get_settings()
    outputs = [AgentOutput.model_validate(o) for o in state["agent_outputs"]]
    point = combine(outputs, method=s.combine_method)
    disp = spread(outputs, metric=s.spread_metric)
    run_path = s.runs_path / state["run_id"]
    ev = ts("r3_aggregate", f"horizon={len(point)}", duration_ms=(time.perf_counter() - t0) * 1000)
    telemetry = list(state.get("telemetry") or [])
    telemetry.append(ev)
    append_telemetry(run_path, ev)
    return {**state, "point": point, "disagreement": disp, "telemetry": telemetry}
