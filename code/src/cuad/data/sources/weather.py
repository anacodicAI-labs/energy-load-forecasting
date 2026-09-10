from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

from cuad.data.cache import load_cached_csv, save_cached_csv
from cuad.data.sources.synthetic import generate_synthetic_weather

# WBAN station ids for common airports
NOAA_STATIONS: dict[str, str] = {
    "BOS": "72509014739",
    "NYC": "72503094728",
    "CHI": "72530094846",
}

# Columns every weather frame is expected to carry. A cached CSV missing any of
# these predates a schema change (e.g. the addition of solar_wm2) and is
# refetched rather than served stale — otherwise adding a variable would be a
# silent no-op for anyone with a warm cache.
WEATHER_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "temp_c",
    "humidity",
    "wind_ms",
    "precip",
    "solar_wm2",
)


def _is_current_schema(df: pd.DataFrame) -> bool:
    return set(WEATHER_COLUMNS).issubset(df.columns)


def fetch_open_meteo(
    start: date,
    end: date,
    latitude: float = 42.3601,
    longitude: float = -71.0589,
    *,
    raw_dir: Path | None = None,
    use_synthetic_if_missing: bool = True,
    load_index: pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    """Hourly weather from the Open-Meteo historical archive (free, no API key).

    Returns WEATHER_COLUMNS. ``solar_wm2`` is ``shortwave_radiation`` — global
    horizontal irradiance, the preceding-hour mean in W/m², 0 overnight.

    Note ``wind_ms``: Open-Meteo defaults wind_speed_10m to km/h, and this call
    does not override the unit, so despite the name that column is km/h. Left
    as-is deliberately — changing it would invalidate every cached CSV and all
    published results. Scale-invariant models are unaffected; only the physical
    interpretation of the column is.
    """
    cache = None
    stale: pd.DataFrame | None = None
    if raw_dir is not None:
        cache = raw_dir / "weather" / f"open_boston_{start}_{end}.csv"
        cached = load_cached_csv(cache)
        if cached is not None and not cached.empty:
            cached["timestamp"] = pd.to_datetime(cached["timestamp"], utc=True)
            if _is_current_schema(cached):
                return cached
            # Old-schema cache: try to refetch, but keep it as a fallback so an
            # offline run degrades to real-but-incomplete data instead of
            # overwriting real observations with synthetic ones.
            stale = cached

    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation,shortwave_radiation",
        "timezone": "UTC",
    }
    try:
        resp = requests.get(url, params=params, timeout=60)
        resp.raise_for_status()
        hourly = resp.json()["hourly"]
        df = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(hourly["time"], utc=True),
                "temp_c": hourly["temperature_2m"],
                "humidity": hourly["relative_humidity_2m"],
                "wind_ms": hourly["wind_speed_10m"],
                "precip": hourly["precipitation"],
                "solar_wm2": hourly["shortwave_radiation"],
            }
        )
        if cache is not None:
            save_cached_csv(df, cache)
        return df
    except Exception:
        if stale is not None:
            return stale  # real data without solar beats fabricated data with it
        if use_synthetic_if_missing and load_index is not None:
            df = generate_synthetic_weather(load_index)
            if cache is not None:
                save_cached_csv(df, cache)
            return df
        raise


def fetch_noaa_isd(
    start: date,
    end: date,
    station: str = "BOS",
    *,
    raw_dir: Path | None = None,
    token: str = "",
    use_synthetic_if_missing: bool = True,
    load_index: pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    """Fetch hourly weather from NOAA NCEI global-hourly (ISD).

    Emits NO ``solar_wm2`` column: ISD is a surface-observation dataset and does
    not report global horizontal irradiance. Agents select only the FEATURE_COLS
    actually present, so the solar feature is simply absent on this path rather
    than an all-NaN column (which would empty every frame at the shared
    ``dropna()``). Use the ``open_meteo`` provider if you need solar.

    Also note this path SYNTHESISES humidity (50.0) and wind (3.0) as constants
    rather than parsing them from ISD — they carry no information here.
    """
    cache = None
    if raw_dir is not None:
        cache = raw_dir / "weather" / f"noaa_isd_{station}_{start}_{end}.csv"
        cached = load_cached_csv(cache)
        if cached is not None and not cached.empty:
            cached["timestamp"] = pd.to_datetime(cached["timestamp"], utc=True)
            return cached

    station_id = NOAA_STATIONS.get(station.upper(), NOAA_STATIONS["BOS"])
    url = "https://www.ncei.noaa.gov/access/services/data/v1"
    params = {
        "dataset": "global-hourly",
        "stations": station_id,
        "startDate": start.isoformat(),
        "endDate": end.isoformat(),
        "dataTypes": "TMP,DEW,AA1,AA2,AA3",
        "format": "json",
        "units": "metric",
    }
    headers = {"token": token} if token else {}
    try:
        resp = requests.get(url, params=params, headers=headers, timeout=120)
        resp.raise_for_status()
        rows = resp.json()
        if not rows:
            raise ValueError("empty NOAA response")
        df = pd.DataFrame(rows)
        df["timestamp"] = pd.to_datetime(df["DATE"], utc=True)
        df = df.set_index("timestamp").resample("h").mean(numeric_only=True).reset_index()
        out = pd.DataFrame(
            {
                "timestamp": df["timestamp"],
                "temp_c": pd.to_numeric(df.get("TMP", df.get("AirTemperature")), errors="coerce"),
                "humidity": 50.0,
                "wind_ms": 3.0,
                "precip": pd.to_numeric(df.get("AA1", 0), errors="coerce").fillna(0),
            }
        )
        out = out.dropna(subset=["temp_c"])
        if cache is not None:
            save_cached_csv(out, cache)
        return out
    except Exception:
        if use_synthetic_if_missing and load_index is not None:
            df = generate_synthetic_weather(load_index)
            if cache is not None:
                save_cached_csv(df, cache)
            return df
        raise


def fetch_weather(
    start: date,
    end: date,
    *,
    provider: str = "open_meteo",
    station: str = "BOS",
    raw_dir: Path | None = None,
    token: str = "",
    use_synthetic_if_missing: bool = True,
    load_index: pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    if provider == "noaa_isd":
        return fetch_noaa_isd(
            start,
            end,
            station=station,
            raw_dir=raw_dir,
            token=token,
            use_synthetic_if_missing=use_synthetic_if_missing,
            load_index=load_index,
        )
    return fetch_open_meteo(
        start,
        end,
        raw_dir=raw_dir,
        use_synthetic_if_missing=use_synthetic_if_missing,
        load_index=load_index,
    )


def date_range_from_days(days: int, *, end: date | None = None) -> tuple[date, date]:
    end_d = end or date.today()
    start_d = end_d - timedelta(days=days - 1)
    return start_d, end_d
