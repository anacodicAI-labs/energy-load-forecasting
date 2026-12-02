from __future__ import annotations

import json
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

# Columns every weather frame is expected to carry.
WEATHER_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "temp_c",
    "humidity",
    "wind_ms",
    "precip",
    "solar_wm2",
)

# Bump whenever the meaning of a cached column changes. A cache stamped with an
# older version is refetched, not served.
#   v1  temp_c/humidity/wind_ms/precip, wind in km/h despite the name.
#   v2  + solar_wm2; wind_ms actually m/s (wind_speed_unit=ms now requested).
# A UNIT change is invisible to a column check — the header is identical either
# way — so the version stamp, not the column list, is what invalidates a v1
# cache. Un-stamped files are treated as v1.
WEATHER_SCHEMA_VERSION = 2


def _meta_path(cache: Path) -> Path:
    """Sidecar recording the schema version a cached CSV was written under."""
    return cache.with_suffix(cache.suffix + ".meta.json")


def _write_schema(cache: Path, version: int = WEATHER_SCHEMA_VERSION) -> None:
    _meta_path(cache).write_text(json.dumps({"schema_version": version}))


def _read_schema(cache: Path) -> int:
    """Recorded version, or 1 for a legacy cache with no sidecar."""
    meta = _meta_path(cache)
    if not meta.is_file():
        return 1
    try:
        return int(json.loads(meta.read_text()).get("schema_version", 1))
    except (ValueError, OSError, TypeError):
        return 1


def _is_current_schema(df: pd.DataFrame, cache: Path) -> bool:
    return (
        _read_schema(cache) >= WEATHER_SCHEMA_VERSION
        and set(WEATHER_COLUMNS).issubset(df.columns)
    )


OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_TIMEOUT_S = 180
OPEN_METEO_RETRY_WAIT_S = (10, 30)  # waits before the 2nd and 3rd attempt


def _year_chunks(start: date, end: date) -> list[tuple[date, date]]:
    chunks, cur = [], start
    while cur <= end:
        stop = min(date(cur.year, 12, 31), end)
        chunks.append((cur, stop))
        cur = stop + timedelta(days=1)
    return chunks


def _open_meteo_chunk(start: date, end: date, latitude: float, longitude: float) -> pd.DataFrame:
    """One archive request, retried on a timeout, a dropped connection, HTTP 429 or 5xx."""
    import time

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation,shortwave_radiation",
        "wind_speed_unit": "ms",
        "timezone": "UTC",
    }
    transient = (requests.exceptions.Timeout, requests.exceptions.ConnectionError)
    for attempt in range(len(OPEN_METEO_RETRY_WAIT_S) + 1):
        try:
            resp = requests.get(OPEN_METEO_URL, params=params, timeout=OPEN_METEO_TIMEOUT_S)
            status = getattr(resp, "status_code", 200)
            if (status == 429 or status >= 500) and attempt < len(OPEN_METEO_RETRY_WAIT_S):
                raise requests.exceptions.ConnectionError(f"HTTP {status}")
            resp.raise_for_status()
            break
        except transient as exc:
            if attempt == len(OPEN_METEO_RETRY_WAIT_S):
                raise
            wait = OPEN_METEO_RETRY_WAIT_S[attempt]
            print(f"[weather] {start}..{end}: {exc.__class__.__name__} ({exc}); retrying in {wait} s", flush=True)
            time.sleep(wait)
    hourly = resp.json()["hourly"]
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(hourly["time"], utc=True),
            "temp_c": hourly["temperature_2m"],
            "humidity": hourly["relative_humidity_2m"],
            "wind_ms": hourly["wind_speed_10m"],
            "precip": hourly["precipitation"],
            "solar_wm2": hourly["shortwave_radiation"],
        }
    )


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

    Returns WEATHER_COLUMNS:
      temp_c     temperature_2m,        °C
      humidity   relative_humidity_2m,  %
      wind_ms    wind_speed_10m,        m/s
      precip     precipitation,         mm
      solar_wm2  shortwave_radiation,   W/m² (GHI, preceding-hour mean, 0 at night)

    ``wind_speed_unit=ms`` is REQUIRED, not optional: Open-Meteo's default for
    wind_speed_10m is km/h (the response's own hourly_units says so), which made
    the column 3.6x its labelled value. Do not drop that parameter — the column
    name would silently start lying again.
    """
    cache = None
    stale: pd.DataFrame | None = None
    if raw_dir is not None:
        cache = raw_dir / "weather" / f"open_boston_{start}_{end}.csv"
        cached = load_cached_csv(cache)
        if cached is not None and not cached.empty:
            cached["timestamp"] = pd.to_datetime(cached["timestamp"], utc=True)
            if _is_current_schema(cached, cache):
                return cached
            # Older schema: refetch, but keep this as an offline fallback so a
            # failed refetch degrades to real-but-outdated data instead of
            # overwriting real observations with synthetic ones.
            stale = cached

    try:
        # One request per calendar year: a single multi-year request can take
        # longer than any sensible timeout (a 6-year pull timed out on BU SCC).
        parts = [_open_meteo_chunk(a, b, latitude, longitude) for a, b in _year_chunks(start, end)]
        df = pd.concat(parts, ignore_index=True).drop_duplicates("timestamp").sort_values("timestamp")
        df = df.reset_index(drop=True)
        if cache is not None:
            save_cached_csv(df, cache)
            _write_schema(cache)
        return df
    except Exception:
        if stale is not None:
            # NOTE: v1 data — no solar, and wind_ms is km/h. Real but outdated.
            return stale
        if use_synthetic_if_missing and load_index is not None:
            df = generate_synthetic_weather(load_index)
            if cache is not None:
                save_cached_csv(df, cache)
                _write_schema(cache)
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
