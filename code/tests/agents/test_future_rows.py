"""Multi-step forecasts read the forecast hours' weather and calendar, never their load."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cuad.agents.base import EXOGENOUS_COLS, AgentConfig, BaseAgent
from cuad.agents.ridge import RidgeAgent
from cuad.agents.tools import future_context, predict_context
from cuad.data.feature_builder import DataConfig, build_features


class _Probe(BaseAgent):
    """Records the feature row the recursion builds at every step."""

    name = "probe"

    def __init__(self) -> None:
        self.rows: list[dict] = []

    def fit(self, X, y, cfg):
        return self

    def predict(self, X, horizon, future=None):
        raise NotImplementedError

    def run(self, X, horizon, future=None) -> list[float]:
        def step(row_df: pd.DataFrame) -> float:
            self.rows.append(row_df.iloc[0].to_dict())
            return 1000.0 + len(self.rows)  # 1001, 1002, ...

        return self._recursive_multi_step(X, horizon, step, history=X["load_mw"], future=future)


def _context(n: int = 200) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "load_lag_1": 500.0,
            "load_lag_24": 500.0,
            "temp_c": 10.0,
            "hour": [h % 24 for h in range(n - 1)] + [23],
            "dow": 0,
            "month": 1,
            "is_holiday": False,
            "load_mw": 500.0,
        }
    )


def test_each_step_gets_its_own_weather_and_calendar():
    future = pd.DataFrame(
        {"temp_c": [30.0, 31.0, 32.0], "hour": [0, 1, 2], "dow": [1, 1, 1], "month": [2, 2, 2], "is_holiday": True}
    )
    probe = _Probe()
    probe.run(_context(), 3, future=future)

    assert [r["temp_c"] for r in probe.rows] == [30.0, 31.0, 32.0]
    assert [r["hour"] for r in probe.rows] == [0, 1, 2]
    assert all(r["dow"] == 1 and r["month"] == 2 and r["is_holiday"] for r in probe.rows)


def test_load_features_come_from_the_recursion_not_the_future_rows():
    # The future rows carry the ACTUAL load and its lags; none of it may be used.
    future = pd.DataFrame({"temp_c": [30.0, 31.0, 32.0], "hour": [0, 1, 2], "load_lag_1": 9e9, "load_mw": 9e9})
    probe = _Probe()
    probe.run(_context(), 3, future=future)

    assert [r["load_lag_1"] for r in probe.rows] == [500.0, 1001.0, 1002.0]
    assert all(r["load_mw"] != 9e9 for r in probe.rows)


def test_missing_future_value_keeps_the_last_observed_one():
    future = pd.DataFrame({"temp_c": [30.0, np.nan], "hour": [0, 1]})
    probe = _Probe()
    probe.run(_context(), 2, future=future)
    assert [r["temp_c"] for r in probe.rows] == [30.0, 10.0]


def test_without_future_the_hour_advances_and_weather_is_held():
    probe = _Probe()
    probe.run(_context(), 3)
    assert [r["hour"] for r in probe.rows] == [0, 1, 2]
    assert [r["temp_c"] for r in probe.rows] == [10.0, 10.0, 10.0]
    assert [r["dow"] for r in probe.rows] == [0, 0, 0]  # the old, frozen-calendar behaviour


def test_short_future_falls_back_after_its_last_row():
    future = pd.DataFrame({"temp_c": [30.0], "hour": [0]})
    probe = _Probe()
    probe.run(_context(), 3, future=future)
    assert [r["temp_c"] for r in probe.rows] == [30.0, 10.0, 10.0]
    assert [r["hour"] for r in probe.rows] == [0, 1, 2]


# --- a real agent on real feature columns ---------------------------------


@pytest.fixture(scope="module")
def ridge_setup():
    n = 3000
    ts = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    temp = 10 + 10 * np.sin(np.arange(n) / 24 / 7) + rng.normal(0, 2, n)
    load = 12_000 + 300 * temp + 800 * np.sin(2 * np.pi * np.arange(n) / 24) + rng.normal(0, 100, n)
    weather = pd.DataFrame({"timestamp": ts, "temp_c": temp, "humidity": 50.0, "wind_ms": 3.0, "precip": 0.0})
    f = build_features(pd.DataFrame({"timestamp": ts, "load_mw": load}), weather, DataConfig())
    agent = RidgeAgent()
    train = f.iloc[:2500]
    cols = [c for c in f.columns if c in EXOGENOUS_COLS or c.startswith("load_")]
    agent.fit(train[cols].dropna(), train["load_mw"], AgentConfig())
    return agent, f


def test_future_context_keeps_only_exogenous_columns(ridge_setup):
    _, f = ridge_setup
    fc = future_context(f.iloc[2600:2624])
    assert len(fc) == 24
    assert "load_mw" not in fc.columns
    assert not any(c.startswith(("load_lag_", "load_roll_", "load_diff_")) for c in fc.columns)
    assert {"temp_c", "hour", "dow", "is_holiday"} <= set(fc.columns)


def test_ridge_uses_future_weather_and_cannot_see_future_load(ridge_setup):
    agent, f = ridge_setup
    ctx = predict_context(f.iloc[2432:2600])
    rows = f.iloc[2600:2624]

    clean = agent.predict(ctx, 24, future=future_context(rows)).y_hat
    raw_rows = agent.predict(ctx, 24, future=rows).y_hat  # load and lags included
    assert np.allclose(clean, raw_rows)  # the recursion never reads them

    hotter = rows.assign(temp_c=rows["temp_c"] + 15.0, temp_x_hour=(rows["temp_c"] + 15.0) * rows["hour"])
    assert not np.allclose(clean, agent.predict(ctx, 24, future=future_context(hotter)).y_hat)
