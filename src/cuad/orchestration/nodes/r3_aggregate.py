from __future__ import annotations

import time

from cuad.config.settings import get_settings
from cuad.data.schemas import AgentOutput
from cuad.orchestration.audit import append_telemetry
from cuad.orchestration.nodes._helpers import ts
from cuad.orchestration.state import ForecastState
from cuad.uncertainty.aggregate import MIN_PANEL, combine, usable
from cuad.uncertainty.disagreement import spread


def r3_aggregate(state: ForecastState) -> ForecastState:
    t0 = time.perf_counter()
    s = get_settings()
    outputs = [AgentOutput.model_validate(o) for o in state["agent_outputs"]]
    # Failed, stub and fallback forecasts are excluded from both the point and
    # the disagreement, never averaged in (the benchmark does the same).
    kept, excluded = usable(outputs)
    if len(kept) < MIN_PANEL:
        raise RuntimeError(
            f"only {len(kept)} usable panel forecast(s); need {MIN_PANEL} to measure disagreement. "
            f"Excluded: {excluded}"
        )
    point = combine(kept, method=s.combine_method)
    disp = spread(kept, metric=s.spread_metric)
    run_path = s.runs_path / state["run_id"]
    detail = f"horizon={len(point)} agents={len(kept)}"
    if excluded:
        detail += f" excluded={excluded}"
    ev = ts("r3_aggregate", detail, duration_ms=(time.perf_counter() - t0) * 1000)
    telemetry = list(state.get("telemetry") or [])
    telemetry.append(ev)
    append_telemetry(run_path, ev)
    return {**state, "point": point, "disagreement": disp, "excluded_agents": excluded, "telemetry": telemetry}
