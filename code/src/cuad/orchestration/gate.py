from __future__ import annotations

from cuad.config.settings import get_settings
from cuad.orchestration.state import ForecastState


def apply_gate(state: ForecastState) -> ForecastState:
    s = get_settings()
    if not s.gate_enabled:
        return {**state, "gate_decision": state.get("gate_decision") or "auto"}
    decision = state.get("gate_decision")
    if decision is None:
        return {**state, "gate_decision": "auto"}
    return state


def route_after_output(state: ForecastState) -> str:
    if state.get("gate_decision") == "reject":
        return "r2_panel"
    return "end"
