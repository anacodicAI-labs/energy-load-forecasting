from __future__ import annotations

import numpy as np
import pandas as pd

from cuad.data.leakage_audit import assert_no_leakage
from cuad.data.feature_builder import build_features, DataConfig
from cuad.data.splits import make_temporal_splits


def _synthetic_load(n: int = 9000) -> pd.DataFrame:
    ts = pd.date_range("2023-01-01", periods=n, freq="h", tz="UTC")
    return pd.DataFrame({"timestamp": ts, "load_mw": 10000 + np.sin(np.arange(n) / 24) * 500})


def _synthetic_weather(ts: pd.DatetimeIndex) -> pd.DataFrame:
    n = len(ts)
    return pd.DataFrame(
        {
            "timestamp": ts,
            "temp_c": 10 + np.random.rand(n) * 5,
            "humidity": 50.0,
            "wind_ms": 3.0,
            "precip": 0.0,
        }
    )


def test_no_future_leakage():
    load = _synthetic_load(2000)
    weather = _synthetic_weather(pd.DatetimeIndex(load["timestamp"]))
    df = build_features(load, weather, DataConfig())
    report = assert_no_leakage(df)
    assert report.passed


def test_hourly_grid_complete():
    load = _synthetic_load(500)
    weather = _synthetic_weather(pd.DatetimeIndex(load["timestamp"]))
    df = build_features(load, weather, DataConfig())
    ts = pd.to_datetime(df["timestamp"], utc=True)
    diffs = ts.diff()[1:]
    assert (diffs == pd.Timedelta(hours=1)).all()


def test_splits_temporal():
    df = pd.DataFrame({"timestamp": pd.date_range("2024-01-01", periods=1000, freq="h", tz="UTC"), "load_mw": 1.0})
    spec = make_temporal_splits(df, 0.7, 0.15, "ISO-NE", "sha256:test")
    assert pd.Timestamp(spec.train.end) <= pd.Timestamp(spec.calibration.start)


def test_schema_validates():
    from cuad.data.schemas import FeatureRow

    load = _synthetic_load(200)
    weather = _synthetic_weather(pd.DatetimeIndex(load["timestamp"]))
    df = build_features(load, weather, DataConfig())
    row = df.iloc[-1]
    FeatureRow(
        timestamp=row["timestamp"].to_pydatetime(),
        region=row["region"],
        load_mw=float(row["load_mw"]),
        hour=int(row["hour"]),
        dow=int(row["dow"]),
        month=int(row["month"]),
        is_holiday=bool(row["is_holiday"]),
        is_weekend=bool(row["is_weekend"]),
    )
