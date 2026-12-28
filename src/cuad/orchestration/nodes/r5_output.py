from __future__ import annotations

import time

from cuad.config.settings import get_settings
from cuad.orchestration.audit import append_telemetry, persist_run_bundle
from cuad.orchestration.gate import apply_gate
from cuad.orchestration.nodes._helpers import ts
from cuad.orchestration.state import ForecastState


def r5_output(state: ForecastState) -> ForecastState:
    t0 = time.perf_counter()
    s = get_settings()
    state = apply_gate(state)
    q_hat = state.get("_q_hat", state.get("interval", {}).get("q_hat"))
    bundle = {
        "r1_features": {
            "features_ref": state.get("features_ref"),
            "splits_ref": state.get("splits_ref"),
            "config_hash": state.get("config_hash"),
        },
        "r2_panel": state.get("agent_outputs"),
        "r3_aggregate": {
            "point": state.get("point"),
            "disagreement": state.get("disagreement"),
            "excluded_agents": state.get("excluded_agents") or {},
        },
        "r4_calibrate": {
            "q_hat": q_hat,
            "interval": state.get("interval"),
            "attribution": state.get("attribution"),
        },
        "r5_output": {
            "region": state.get("region"),
            "horizon": state.get("horizon"),
            "point": state.get("point"),
            "interval": state.get("interval"),
            "attribution": state.get("attribution"),
            "operator_hint": state.get("operator_hint"),
            "gate_decision": state.get("gate_decision"),
        },
    }
    audit_path, manifest = persist_run_bundle(
        state["run_id"],
        bundle,
        manifest_extra={"region": state.get("region"), "config_hash": state.get("config_hash"), "horizon": state.get("horizon")},
    )
    run_path = s.runs_path / state["run_id"]
    ev = ts("r5_output", f"artifacts={manifest.get('artifacts')}", duration_ms=(time.perf_counter() - t0) * 1000)
    telemetry = list(state.get("telemetry") or [])
    telemetry.append(ev)
    append_telemetry(run_path, ev)
    return {**state, "audit_path": audit_path, "telemetry": telemetry}
