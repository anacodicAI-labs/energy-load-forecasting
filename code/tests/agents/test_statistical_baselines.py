from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cuad.agents.base import AgentConfig
from cuad.agents.registry import create_agent


def make_hourly_data(n_rows: int = 500) -> tuple[pd.DataFrame, pd.Series]:
    hours = np.arange(n_rows)

    y = pd.Series(
        10_000
        + 800 * np.sin(2 * np.pi * hours / 24)
        + 300 * np.sin(2 * np.pi * hours / 168),
        dtype=float,
    )

    features = pd.DataFrame({
        "timestamp": pd.date_range(
            start="2024-01-01",
            periods=n_rows,
            freq="h",
        ),
        "load_lag_24": y.shift(24).bfill(),
    })

    return features, y


@pytest.mark.parametrize("agent_name", ["ets", "prophet"])
def test_statistical_baseline_returns_requested_horizon(agent_name: str):
    features, target = make_hourly_data()

    agent = create_agent(agent_name)
    agent.fit(
        features,
        target,
        AgentConfig(horizon=24),
    )

    output = agent.predict(features, horizon=24)

    assert output.agent == agent_name
    assert len(output.y_hat) == 24
    assert all(np.isfinite(output.y_hat))