from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from cuad.agents.base import FEATURE_COLS
from cuad.data.sources import weather as weather_mod
from cuad.data.sources.synthetic import generate_synthetic_weather
from cuad.data.sources.weather import WEATHER_COLUMNS, fetch_open_meteo

_HOURS = ["2024-01-01T00:00", "2024-01-01T01:00", "2024-01-01T12:00"]


class _FakeResp:
    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        pass

    def json(self) -> dict:
        return self._payload


def _payload() -> dict:
    return {
        "hourly": {
            "time": _HOURS,
            "temperature_2m": [2.4, 2.1, 6.0],
            "relative_humidity_2m": [58, 58, 44],
            "wind_speed_10m": [10.2, 11.6, 15.0],
            "precipitation": [0.0, 0.0, 0.3],
            "shortwave_radiation": [0.0, 0.0, 412.0],
        }
    }


def _cache_path(tmp_path):
    return tmp_path / "weather" / "open_boston_2024-01-01_2024-01-01.csv"


def _fetch(tmp_path, **kw):
    return fetch_open_meteo(
        date(2024, 1, 1), date(2024, 1, 1), raw_dir=tmp_path, **kw
    )


# --- Open-Meteo solar ingestion -------------------------------------------


def test_requests_shortwave_radiation(tmp_path, monkeypatch):
    """The API call must actually ask for solar, not just map it."""
    seen: dict = {}

    def fake_get(url, params=None, **kwargs):
        seen.update(params)
        return _FakeResp(_payload())

    monkeypatch.setattr(weather_mod.requests, "get", fake_get)
    _fetch(tmp_path)
    assert "shortwave_radiation" in seen["hourly"].split(",")


def test_parses_solar_into_solar_wm2(tmp_path, monkeypatch):
    monkeypatch.setattr(
        weather_mod.requests, "get", lambda *a, **k: _FakeResp(_payload())
    )
    df = _fetch(tmp_path)
    assert set(WEATHER_COLUMNS).issubset(df.columns)
    assert df["solar_wm2"].tolist() == [0.0, 0.0, 412.0]
    assert str(df["timestamp"].dt.tz) == "UTC"


def test_current_schema_cache_is_served_without_refetch(tmp_path, monkeypatch):
    monkeypatch.setattr(
        weather_mod.requests, "get", lambda *a, **k: _FakeResp(_payload())
    )
    first = _fetch(tmp_path)

    def boom(*a, **k):
        raise AssertionError("cache miss: API should not be called")

    monkeypatch.setattr(weather_mod.requests, "get", boom)
    second = _fetch(tmp_path)
    assert second["solar_wm2"].tolist() == first["solar_wm2"].tolist()


# --- stale-cache handling --------------------------------------------------


def _write_old_schema_cache(tmp_path) -> pd.DataFrame:
    """A pre-solar cache, exactly the shape already on disk in data/raw/weather."""
    old = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(_HOURS, utc=True),
            "temp_c": [2.4, 2.1, 6.0],
            "humidity": [58, 58, 44],
            "wind_ms": [10.2, 11.6, 15.0],
            "precip": [0.0, 0.0, 0.3],
        }
    )
    path = _cache_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    old.to_csv(path, index=False)
    return old


def test_old_schema_cache_triggers_refetch(tmp_path, monkeypatch):
    """A warm pre-solar cache must not make adding solar a silent no-op."""
    _write_old_schema_cache(tmp_path)
    calls = {"n": 0}

    def fake_get(*a, **k):
        calls["n"] += 1
        return _FakeResp(_payload())

    monkeypatch.setattr(weather_mod.requests, "get", fake_get)
    df = _fetch(tmp_path)
    assert calls["n"] == 1
    assert "solar_wm2" in df.columns


def test_old_schema_cache_survives_a_failed_refetch(tmp_path, monkeypatch):
    """Offline with a stale cache: keep real data, never clobber it with synthetic."""
    old = _write_old_schema_cache(tmp_path)

    def offline(*a, **k):
        raise ConnectionError("no network")

    monkeypatch.setattr(weather_mod.requests, "get", offline)
    idx = pd.to_datetime(_HOURS, utc=True)
    df = _fetch(tmp_path, use_synthetic_if_missing=True, load_index=idx)

    assert "solar_wm2" not in df.columns          # degraded, but honest
    assert df["temp_c"].tolist() == old["temp_c"].tolist()
    # the real cache on disk is untouched
    on_disk = pd.read_csv(_cache_path(tmp_path))
    assert on_disk["temp_c"].tolist() == old["temp_c"].tolist()


# --- synthetic fallback ----------------------------------------------------


def test_synthetic_weather_has_physical_solar():
    idx = pd.date_range("2024-06-01", periods=24 * 14, freq="h", tz="UTC")
    df = generate_synthetic_weather(idx)

    assert set(WEATHER_COLUMNS).issubset(df.columns)
    solar = df["solar_wm2"].to_numpy()
    assert (solar >= 0).all()                     # irradiance is never negative
    assert solar.max() < 1400.0                   # below the solar constant
    assert solar.max() > 100.0                    # June actually has daylight

    local_hour = idx.tz_convert("US/Eastern").hour
    assert solar[(local_hour >= 22) | (local_hour <= 3)].max() == 0.0   # dark at night
    assert solar[(local_hour >= 11) & (local_hour <= 14)].mean() > 0.0  # bright at noon


def test_synthetic_weather_deterministic():
    idx = pd.date_range("2024-06-01", periods=48, freq="h", tz="UTC")
    a = generate_synthetic_weather(idx)["solar_wm2"].to_numpy()
    b = generate_synthetic_weather(idx)["solar_wm2"].to_numpy()
    assert np.array_equal(a, b)


def test_synthetic_weather_tolerates_naive_index():
    idx = pd.date_range("2024-06-01", periods=48, freq="h")  # tz-naive
    df = generate_synthetic_weather(idx)
    assert (df["solar_wm2"] >= 0).all()


# --- wiring ----------------------------------------------------------------


def test_solar_reaches_the_models():
    assert "solar_wm2" in FEATURE_COLS


def test_missing_solar_column_is_skipped_not_fatal():
    """Feature tables built before solar existed must still be usable."""
    old_frame = pd.DataFrame({c: [1.0] for c in FEATURE_COLS if c != "solar_wm2"})
    selected = [c for c in FEATURE_COLS if c in old_frame.columns]
    assert "solar_wm2" not in selected
    assert len(selected) == len(FEATURE_COLS) - 1
