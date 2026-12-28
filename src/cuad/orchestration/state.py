from __future__ import annotations

from typing import Any, TypedDict


class ForecastState(TypedDict, total=False):
    run_id: str
    region: str
    horizon: int
    config_hash: str
    features_ref: str
    splits_ref: str
    agent_outputs: list[dict[str, Any]]
    point: list[float]
    disagreement: list[float]
    excluded_agents: dict[str, str]  # agent -> "error" / "stub" / "fallback", left out by R3
    interval: dict[str, Any]
    attribution: dict[str, Any]
    operator_hint: str | None
    gate_decision: str | None
    audit_path: str
    telemetry: list[dict[str, Any]]
    dry_run: bool
