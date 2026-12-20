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


# --- wind unit + schema versioning ----------------------------------------


def test_requests_wind_speed_in_ms(tmp_path, monkeypatch):
    """Open-Meteo defaults wind_speed_10m to km/h; the unit must be pinned.

    Without this parameter the `wind_ms` column carries km/h — 3.6x its
    labelled value — which no column check can detect.
    """
    seen: dict = {}

    def fake_get(url, params=None, **kwargs):
        seen.update(params)
        return _FakeResp(_payload())

    monkeypatch.setattr(weather_mod.requests, "get", fake_get)
    _fetch(tmp_path)
    assert seen.get("wind_speed_unit") == "ms"


def test_fetch_stamps_schema_version(tmp_path, monkeypatch):
    monkeypatch.setattr(
        weather_mod.requests, "get", lambda *a, **k: _FakeResp(_payload())
    )
    _fetch(tmp_path)
    assert weather_mod._read_schema(_cache_path(tmp_path)) == (
        weather_mod.WEATHER_SCHEMA_VERSION
    )


def test_unstamped_cache_reads_as_v1(tmp_path):
    """A legacy CSV with no sidecar must not be mistaken for current."""
    _write_old_schema_cache(tmp_path)
    assert weather_mod._read_schema(_cache_path(tmp_path)) == 1


def test_corrupt_sidecar_degrades_to_v1(tmp_path):
    _write_old_schema_cache(tmp_path)
    weather_mod._meta_path(_cache_path(tmp_path)).write_text("not json{")
    assert weather_mod._read_schema(_cache_path(tmp_path)) == 1


def test_old_version_stamp_forces_refetch_even_with_all_columns(tmp_path, monkeypatch):
    """The wind-unit case: right columns, wrong units.

    A v1 cache that happens to carry every current column would pass a
    columns-only check while still holding km/h wind. The version stamp is what
    catches it.
    """
    path = _cache_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "timestamp": pd.to_datetime(_HOURS, utc=True),
            "temp_c": [2.4, 2.1, 6.0],
            "humidity": [58, 58, 44],
            "wind_ms": [36.7, 41.8, 54.0],   # km/h values under an m/s name
            "precip": [0.0, 0.0, 0.3],
            "solar_wm2": [0.0, 0.0, 412.0],
        }
    ).to_csv(path, index=False)
    weather_mod._write_schema(path, version=1)

    calls = {"n": 0}

    def fake_get(*a, **k):
        calls["n"] += 1
        return _FakeResp(_payload())

    monkeypatch.setattr(weather_mod.requests, "get", fake_get)
    df = _fetch(tmp_path)

    assert calls["n"] == 1, "v1 cache with current columns must still refetch"
    assert df["wind_ms"].tolist() == _payload()["hourly"]["wind_speed_10m"]
    assert weather_mod._read_schema(path) == weather_mod.WEATHER_SCHEMA_VERSION


def test_synthetic_wind_is_ms_scale():
    """Synthetic wind must be on the same scale as the corrected real data."""
    idx = pd.date_range("2024-01-01", periods=24 * 30, freq="h", tz="UTC")
    w = generate_synthetic_weather(idx)["wind_ms"]
    assert (w >= 0).all()
    assert 2.0 < w.mean() < 9.0      # plausible mean surface wind in m/s
    assert w.max() < 30.0            # a 30 m/s hourly mean would be a hurricane


def test_multi_year_range_is_one_request_per_calendar_year(tmp_path, monkeypatch):
    seen = []

    def fake_get(url, params=None, **kwargs):
        seen.append((params["start_date"], params["end_date"]))
        return _FakeResp(_payload())

    monkeypatch.setattr(weather_mod.requests, "get", fake_get)
    fetch_open_meteo(date(2022, 12, 30), date(2024, 1, 2), raw_dir=tmp_path)
    assert seen == [("2022-12-30", "2022-12-31"), ("2023-01-01", "2023-12-31"), ("2024-01-01", "2024-01-02")]
    assert (tmp_path / "weather" / "open_boston_2022-12-30_2024-01-02.csv").is_file()  # one cache file, as before


def test_a_timeout_is_retried_then_succeeds(tmp_path, monkeypatch):
    calls = {"n": 0}

    def flaky(url, params=None, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise weather_mod.requests.exceptions.ReadTimeout("slow archive")
        return _FakeResp(_payload())

    monkeypatch.setattr(weather_mod.requests, "get", flaky)
    monkeypatch.setattr("time.sleep", lambda s: None)
    df = _fetch(tmp_path, use_synthetic_if_missing=False)
    assert calls["n"] == 2 and len(df) == 3


def test_a_persistent_timeout_still_fails_loudly(tmp_path, monkeypatch):
    def slow(url, params=None, **kwargs):
        raise weather_mod.requests.exceptions.ReadTimeout("slow archive")

    monkeypatch.setattr(weather_mod.requests, "get", slow)
    monkeypatch.setattr("time.sleep", lambda s: None)
    with pytest.raises(weather_mod.requests.exceptions.ReadTimeout):
        _fetch(tmp_path, use_synthetic_if_missing=False)
