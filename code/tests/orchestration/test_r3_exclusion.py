from __future__ import annotations

import pytest

from cuad.config.settings import get_settings
from cuad.orchestration.nodes import r3_aggregate


def _out(agent: str, value: float, **meta) -> dict:
    return {"agent": agent, "y_hat": [value] * 3, "latency_ms": 1.0, "meta": meta}


@pytest.fixture(autouse=True)
def runs_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("PANELCAST_ORCH_RUNS_DIR", str(tmp_path / "runs"))
    get_settings.cache_clear()


def _state(outputs: list[dict]) -> dict:
    return {"run_id": "r3test", "horizon": 3, "agent_outputs": outputs, "telemetry": []}


def test_r3_leaves_unusable_forecasts_out_of_point_and_spread():
    out = r3_aggregate(_state([
        _out("ridge", 100.0),
        _out("lightgbm", 200.0),
        _out("foundation_ts", 9e9, stub=True),
        _out("sarima", 9e9, fallback="seasonal_naive"),
        _out("lstm", 9e9, error="fit failed"),
    ]))
    assert out["point"] == [150.0] * 3
    assert out["disagreement"] == pytest.approx([50.0] * 3)
    assert out["excluded_agents"] == {"foundation_ts": "stub", "sarima": "fallback", "lstm": "error"}
    assert "excluded" in out["telemetry"][-1]["detail"]


def test_r3_needs_two_usable_forecasts():
    with pytest.raises(RuntimeError, match="usable panel forecast"):
        r3_aggregate(_state([_out("ridge", 100.0), _out("foundation_ts", 0.0, stub=True)]))
