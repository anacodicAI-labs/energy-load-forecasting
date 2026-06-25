from __future__ import annotations

import numpy as np
import pandas as pd

from cuad.agents.base import AgentConfig
from cuad.agents.registry import AGENT_CLASSES, AGENT_FAMILIES, build_panel
from cuad.agents.ridge import RidgeAgent
from cuad.agents.tools import forecast


def _fake_df(n: int = 200) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "load_lag_24": np.random.rand(n),
            "load_lag_48": np.random.rand(n),
            "load_lag_168": np.random.rand(n),
            "load_roll_mean_24": np.random.rand(n),
            "load_roll_std_24": np.random.rand(n),
            "temp_c": np.random.rand(n),
            "wind_ms": np.random.rand(n),
            "humidity": np.random.rand(n),
            "precip": np.random.rand(n),
            "hour": 0,
            "dow": 0,
            "month": 1,
            "is_holiday": False,
            "is_weekend": False,
            "load_mw": np.random.rand(n) * 1000 + 10000,
        }
    )


def test_interface_contract():
    df = _fake_df()
    for name in ("ridge", "lightgbm", "lstm", "foundation_ts"):
        out = forecast(name, df, horizon=24, train_df=df)
        assert len(out.y_hat) == 24
        assert out.latency_ms >= 0


def test_heterogeneity():
    families = {AGENT_FAMILIES[n] for n in AGENT_CLASSES}
    assert "linear" in families and "tree" in families and "neural" in families and "foundation" in families


def test_save_load_roundtrip(tmp_path):
    df = _fake_df()
    agent = RidgeAgent()
    agent.fit(df, df["load_mw"], AgentConfig())
    path = tmp_path / "ridge.pkl"
    agent.save(path)
    loaded = RidgeAgent.load(path)
    a = agent.predict(df, 24)
    b = loaded.predict(df, 24)
    assert a.y_hat == b.y_hat


def test_agent_failure_isolated():
    out = forecast("nonexistent_agent", _fake_df(), 24)
    assert "error" in out.meta


def test_latency_cost_populated():
    out = forecast("foundation_ts", _fake_df(), 24)
    assert out.latency_ms >= 0
    assert out.cost_usd is not None
