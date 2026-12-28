from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cuad.config.settings import Settings
from cuad.data.schemas import AgentOutput
from cuad.data.sources.calendar import LOCAL_TZ
from cuad.eval import baselines
from cuad.eval.baselines import forecast_origins


def _local_hours(first_day: str, n_days: int) -> pd.DataFrame:
    local = pd.date_range(first_day, periods=24 * n_days, freq="h", tz=LOCAL_TZ)
    ts = local.tz_convert("UTC")
    return pd.DataFrame({"timestamp": ts, "load_mw": np.arange(len(ts), dtype=float)})


# --- origins --------------------------------------------------------------


def test_daily_origins_stay_at_local_midnight_across_daylight_saving():
    # 2024-03-10 springs forward: that local day has 23 hours, so 144 hourly
    # rows from 03-08 00:00 EST run to 03-14 00:00 EDT.
    df = _local_hours("2024-03-08", 6).drop_duplicates("timestamp").reset_index(drop=True)
    origins, spacing = forecast_origins(df, 24, 23, origin_hour=0)

    local = pd.to_datetime(df["timestamp"].iloc[origins], utc=True).dt.tz_convert(LOCAL_TZ)
    assert spacing == 24
    assert list(local.dt.hour) == [0] * len(origins)
    # every local midnight with 24 h of truth after it; 03-14 00:00 is the last row
    assert [d.isoformat() for d in local.dt.date] == [
        "2024-03-08", "2024-03-09", "2024-03-10", "2024-03-11", "2024-03-12", "2024-03-13",
    ]
    # a fixed 24-row stride would have drifted to 01:00 local after the change
    stride, _ = forecast_origins(df, 24, 24, origin_hour=None)
    drift = pd.to_datetime(df["timestamp"].iloc[stride], utc=True).dt.tz_convert(LOCAL_TZ).dt.hour
    assert set(drift) == {0, 1}


def test_origins_need_a_full_horizon_of_truth():
    df = _local_hours("2024-01-01", 3)
    origins, _ = forecast_origins(df, 48, 24, origin_hour=0)
    assert origins == [0, 24]  # day 3's midnight has only 24 h left


def test_stride_origins_when_disabled_or_no_timestamps():
    df = _local_hours("2024-01-01", 2)
    assert forecast_origins(df, 4, 5, origin_hour=None) == (list(range(0, 45, 5)), 5)
    assert forecast_origins(df.drop(columns="timestamp"), 4, 5, origin_hour=0)[1] == 5


def test_origin_and_horizon_settings():
    assert Settings(eval_origin_hour="0").origin_hour() == 0
    assert Settings(eval_origin_hour="10").origin_hour() == 10
    assert Settings(eval_origin_hour="none").origin_hour() is None
    with pytest.raises(ValueError):
        Settings(eval_origin_hour="24").origin_hour()
    assert Settings().eval_horizon_list() == [24]
    assert Settings(eval_horizons="1, 24,48").eval_horizon_list() == [1, 24, 48]


def test_default_panel_is_the_papers_seven(monkeypatch):
    monkeypatch.delenv("PANELCAST_AGENTS_PANEL", raising=False)
    assert Settings().panel_names() == ["ridge", "lightgbm", "xgboost", "lstm", "sarima", "quantile", "foundation_ts"]


# --- cuad_interval: daily origins, cost -----------------------------------


class _Agent:
    def __init__(self, name: str, value: float, ms: float) -> None:
        self.name, self.value, self.ms = name, value, ms
        self.fit_seconds = 1.5

    def predict(self, X, horizon, future=None) -> AgentOutput:
        return AgentOutput(agent=self.name, y_hat=[self.value] * horizon, latency_ms=self.ms)


@pytest.fixture
def daily(monkeypatch):
    settings = SimpleNamespace(
        eval_roll_step=23, seed=42, combine_method="mean", spread_metric="std", alpha=0.1,
        aci_gamma=0.005, spread_beta="median", origin_hour=lambda: 0,
    )
    monkeypatch.setattr(baselines, "get_settings", lambda: settings)
    full = _local_hours("2024-01-01", 30)
    return full.iloc[: 24 * 10], full.iloc[24 * 10: 24 * 20], full.iloc[24 * 20:]


def test_cuad_interval_uses_daily_origins_and_reports_cost(daily):
    train, cal, test = (d.reset_index(drop=True) for d in daily)
    panel = [_Agent("a", 100.0, ms=2.0), _Agent("b", 200.0, ms=8.0)]
    res = baselines.cuad_interval(train, cal, test, 24, fitted_panel=panel)

    assert res["origins"] == {"origin_hour_local": 0, "spacing_h": 24, "n_calibration": 10, "n_test": 10}
    assert len(res["y_true"]) == 10 * 24
    assert res["cost"] == {
        "a": {"fit_s": 1.5, "predict_ms_mean": 2.0, "predict_ms_median": 2.0, "n_predictions": 20},
        "b": {"fit_s": 1.5, "predict_ms_mean": 8.0, "predict_ms_median": 8.0, "n_predictions": 20},
    }


def test_fit_agent_records_training_time():
    from cuad.agents.tools import fit_agent
    from cuad.data.feature_builder import DataConfig, build_features

    ts = pd.date_range("2024-01-01", periods=600, freq="h", tz="UTC")
    weather = pd.DataFrame({"timestamp": ts, "temp_c": 10.0, "humidity": 50.0, "wind_ms": 3.0, "precip": 0.0})
    f = build_features(pd.DataFrame({"timestamp": ts, "load_mw": 10_000 + np.sin(np.arange(600))}), weather, DataConfig())
    agent = fit_agent("ridge", f, 24)
    assert agent.fit_seconds is not None and agent.fit_seconds > 0
