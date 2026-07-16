from __future__ import annotations

import json
from pathlib import Path

from cuad.eval.cost_table import (
    agent_cost,
    build_cost_accuracy_table,
    load_panel_costs,
)

_FIXTURE_RUNS = Path(__file__).parent / "fixtures" / "runs"
_RUN_ID = "testrun01"


def test_agent_cost_returns_latency():
    assert agent_cost({"latency_ms": 42.0}) == 42.0
    assert agent_cost({}) == 0.0  # missing latency -> 0.0, not an error


def test_load_panel_costs_parses():
    df = load_panel_costs(_RUN_ID, runs_dir=_FIXTURE_RUNS)
    assert list(df["agent"]) == ["ridge", "lightgbm", "lstm", "foundation_ts", "sarima"]
    assert df.loc[df["agent"] == "lightgbm", "latency_ms"].iloc[0] == 202.6
    # cost proxy is routed through agent_cost (latency_ms)
    assert df.loc[df["agent"] == "ridge", "latency_ms"].iloc[0] == 24.5


def test_fallback_agents_flagged_not_dropped():
    df = load_panel_costs(_RUN_ID, runs_dir=_FIXTURE_RUNS)
    # all five rows kept for auditability
    assert len(df) == 5
    flagged = df.set_index("agent")["is_fallback"].to_dict()
    reasons = df.set_index("agent")["fallback_reason"].to_dict()
    assert flagged["foundation_ts"] is True and reasons["foundation_ts"] == "stub"
    assert flagged["sarima"] is True and reasons["sarima"] == "error"
    assert flagged["ridge"] is False and flagged["lightgbm"] is False and flagged["lstm"] is False


def test_join_one_row_per_non_fallback_agent():
    df = build_cost_accuracy_table(_RUN_ID, runs_dir=_FIXTURE_RUNS)
    # foundation_ts (stub) and sarima (error) are excluded
    assert list(df["agent"]) == ["ridge", "lightgbm", "lstm"]
    assert len(df) == 3
    # accuracy columns exist; NA here because no per-agent metrics are available
    assert "MAPE" in df.columns and "RMSE" in df.columns
    assert bool(df["MAPE"].isna().all())


def test_join_populates_accuracy_when_metrics_present(tmp_path):
    # when an eval metrics file has a row keyed by an agent name, the join fills it
    metrics = {"rows": [{"method": "ridge", "horizon": 24, "MAPE": 3.1, "RMSE": 250.0}]}
    mpath = tmp_path / "cuad_metrics.json"
    mpath.write_text(json.dumps(metrics), encoding="utf-8")
    df = build_cost_accuracy_table(_RUN_ID, runs_dir=_FIXTURE_RUNS, metrics_path=mpath, horizon=24)
    ridge = df.set_index("agent").loc["ridge"]
    assert ridge["MAPE"] == 3.1 and ridge["RMSE"] == 250.0
