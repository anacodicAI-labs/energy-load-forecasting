from __future__ import annotations

import json

import pytest


def test_graph_topology():
    pytest.importorskip("langgraph")
    from cuad.orchestration.graph import build_graph

    g = build_graph()
    nodes = [n for n in g.get_graph().nodes if not n.startswith("__")]
    for expected in ("r1_ingest", "r2_panel", "r3_aggregate", "r4_calibrate", "r5_output"):
        assert expected in nodes


def test_dry_run_no_calls():
    from cuad.orchestration.pipeline_runner import run_pipeline

    state = run_pipeline(dry_run=True)
    assert state.get("dry_run") is True
    assert "run_id" in state


@pytest.mark.parametrize(
    "given, expected",
    [("r3", "r3_aggregate"), ("R3", "r3_aggregate"), ("3", "r3_aggregate"),
     ("r3_aggregate", "r3_aggregate"), ("calibrate", "r4_calibrate"), ("r1", "r1_ingest")],
)
def test_resolve_stage(given, expected):
    from cuad.orchestration.pipeline_runner import resolve_stage

    assert resolve_stage(given) == expected


@pytest.mark.parametrize("bad", ["r6", "0", "panelx", ""])
def test_resolve_stage_rejects(bad):
    from cuad.orchestration.pipeline_runner import resolve_stage

    with pytest.raises(ValueError):
        resolve_stage(bad)


def test_resume_r3_reaches_hydration(monkeypatch):
    """`run --from-run X --stage r3` must get past stage parsing (it used to raise)."""
    from cuad.orchestration import pipeline_runner as pr

    seen = {}

    def fake_hydrate(from_run, start):
        seen["start"] = start
        return {"run_id": "x", "telemetry": []}

    monkeypatch.setattr(pr, "hydrate_from_run", fake_hydrate)
    monkeypatch.setitem(pr.STAGE_FN, "r3_aggregate", lambda st: st)
    monkeypatch.setitem(pr.STAGE_FN, "r4_calibrate", lambda st: st)
    monkeypatch.setitem(pr.STAGE_FN, "r5_output", lambda st: st)
    pr.run_pipeline(from_run="abc", stage="r3")
    assert seen["start"] == "r3_aggregate"


def test_artifact_layout(tmp_path, monkeypatch):
    pytest.importorskip("langgraph")
    from cuad.config.settings import get_settings
    from cuad.orchestration.pipeline_runner import run_pipeline

    monkeypatch.setenv("PANELCAST_ORCH_RUNS_DIR", str(tmp_path / "runs"))
    get_settings.cache_clear()
    s = get_settings()
    if not s.features_path.is_file():
        pytest.skip("features.parquet not built")
    state = run_pipeline(horizon=6, ensure_data=False)
    run_dir = s.runs_path / state["run_id"]
    assert (run_dir / "meta" / "index.json").is_file()
    idx = json.loads((run_dir / "meta" / "index.json").read_text())
    assert "r2_panel.json" in idx.get("artifacts", [])
    get_settings.cache_clear()


def test_gate_reject_routes():
    from cuad.orchestration.gate import route_after_output

    assert route_after_output({"gate_decision": "reject"}) == "r2_panel"
    assert route_after_output({"gate_decision": "approve"}) == "end"
