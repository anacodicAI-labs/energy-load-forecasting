from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cuad.agents.base import AgentConfig
from cuad.agents.nbeats_agent import NBEATSAgent


def _fake_series(n: int = 240) -> tuple[pd.DataFrame, pd.Series]:
    index = pd.date_range("2026-01-01", periods=n, freq="h")

    y = pd.Series(
        10000 + 500 * np.sin(2 * np.pi * np.arange(n) / 24), index=index, name="load_mw",
    )

    X = pd.DataFrame(
        {
            "load_lag_24": y.shift(24),
            "hour": index.hour,
        },
        index=index,
    ).bfill()

    return X, y


def test_nbeats_returns_requested_horizon():
    X, y = _fake_series()

    agent = NBEATSAgent()
    agent.fit(X, y, AgentConfig(horizon=24, hyperparams=
            {"max_steps": 1,"input_size": 48,},),
    )

    output = agent.predict(X, horizon=24)

    assert output.agent == "nbeats"
    assert len(output.y_hat) == 24
    assert all(np.isfinite(output.y_hat))
    assert output.latency_ms >= 0


def test_nbeats_fits_one_step_horizon():
    pytest.importorskip("neuralforecast")
    X, y = _fake_series()

    agent = NBEATSAgent()
    agent.fit(X, y, AgentConfig(horizon=1, hyperparams={"max_steps": 1, "input_size": 48}))

    assert agent.fit_error is None
    assert len(agent.predict(X, horizon=1).y_hat) == 1