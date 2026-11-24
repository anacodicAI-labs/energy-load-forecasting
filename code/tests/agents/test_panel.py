from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cuad.agents.base import AgentConfig
from cuad.agents.registry import AGENT_CLASSES, AGENT_FAMILIES, build_panel
from cuad.agents.ridge import RidgeAgent
from cuad.agents.tools import forecast
from cuad.data.feature_builder import DataConfig, build_features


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


def test_forecast_starts_from_context_not_train_end():
    """The forecast must continue the context it is given.

    Load sits at ~15,000 MW inside the context window but ~10,000 MW where the
    training split ends. Dropping load_mw from the predict frame made agents
    fall back to their training history, so they forecast ~10,000 MW here.
    """
    n = 3000
    ts = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    t = np.arange(n)
    load = 10_000 + 500 * np.sin(2 * np.pi * t / 24) + 5_000 * ((t >= 1000) & (t < 2000))
    weather = pd.DataFrame(
        {"timestamp": ts, "temp_c": 12.0, "humidity": 50.0, "wind_ms": 3.0, "precip": 0.0}
    )
    features = build_features(pd.DataFrame({"timestamp": ts, "load_mw": load}), weather, DataConfig())
    train = features.iloc[:2200]   # ends back at the ~10,000 MW level
    ctx = features.iloc[1300:1500]  # inside the ~15,000 MW block

    out = forecast("ridge", ctx, horizon=6, train_df=train)
    assert "error" not in out.meta
    assert np.mean(out.y_hat) > 13_500


@pytest.mark.parametrize("parallel", [False, True])
def test_run_panel_needs_two_working_members_on_both_paths(monkeypatch, parallel):
    from cuad.agents import tools
    from cuad.data.schemas import AgentOutput

    def fake_one(name, features, train_df, horizon, future):
        meta = {} if name == "ridge" else {"error": "fit failed"}
        return AgentOutput(agent=name, y_hat=[1.0] * horizon, latency_ms=1.0, meta=meta)

    monkeypatch.setattr(tools, "_fit_predict_one", fake_one)
    with pytest.raises(RuntimeError, match="needs ≥2"):
        tools.run_panel(
            pd.DataFrame(), 2, pd.DataFrame(),
            parallel=parallel, agent_names=["ridge", "lightgbm", "xgboost"],
        )
