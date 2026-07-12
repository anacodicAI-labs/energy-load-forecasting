from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from cuad.config.settings import Settings, get_settings
from cuad.data.cache import config_hash
from cuad.data.leakage_audit import assert_no_leakage
from cuad.data.sources.calendar import build_calendar
from cuad.data.sources.eia import fetch_eia_load
from cuad.data.sources.iso_ne import fetch_iso_ne_load
from cuad.data.sources.weather import date_range_from_days, fetch_weather
from cuad.data.splits import make_temporal_splits, save_splits


@dataclass
class DataConfig:
    region: str = "ISO-NE"
    lags: tuple[int, ...] = (24, 48, 168)
    roll_windows: tuple[int, ...] = (24,)
    train_frac: float = 0.7
    cal_frac: float = 0.15


def _tag_event_flags(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    flags: list[str | None] = []
    temp_p95 = out["temp_c"].quantile(0.95) if "temp_c" in out.columns else None
    for _, row in out.iterrows():
        tag = None
        if row.get("is_holiday"):
            tag = "holiday"
        elif temp_p95 is not None and pd.notna(row.get("temp_c")) and row["temp_c"] >= temp_p95:
            tag = "heatwave"
        elif pd.notna(row.get("precip")) and float(row["precip"]) > 5.0:
            tag = "storm"
        flags.append(tag)
    out["event_flag"] = flags
    return out


def _complete_hourly_grid(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("timestamp").drop_duplicates("timestamp")
    idx = pd.date_range(df["timestamp"].min(), df["timestamp"].max(), freq="h", tz="UTC")
    out = df.set_index("timestamp").reindex(idx)
    out["imputed"] = out["load_mw"].isna()
    out["load_mw"] = out["load_mw"].ffill(limit=3)
    season = out["load_mw"].groupby(out.index.hour).transform("mean")
    out["load_mw"] = out["load_mw"].fillna(season)
    out = out.reset_index().rename(columns={"index": "timestamp"})
    return out


def build_features(load: pd.DataFrame, weather: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    load = _complete_hourly_grid(load)
    weather = weather.sort_values("timestamp").drop_duplicates("timestamp")
    cal = build_calendar(pd.DatetimeIndex(load["timestamp"]))
    df = load.merge(weather, on="timestamp", how="left").merge(cal, on="timestamp", how="left")
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Lags from config
    for lag in cfg.lags:
        df[f"load_lag_{lag}"] = df["load_mw"].shift(lag)

    # Rolling from config
    for w in cfg.roll_windows:
        df[f"load_roll_mean_{w}"] = df["load_mw"].shift(1).rolling(w, min_periods=1).mean()
        df[f"load_roll_std_{w}"] = df["load_mw"].shift(1).rolling(w, min_periods=1).std()

    # Short lags (1h, 2h, 6h, 12h)
    for lag in [1, 2, 6, 12]:
        if lag not in cfg.lags:
            df[f"load_lag_{lag}"] = df["load_mw"].shift(lag)

    # Extended rolling stats
    df["load_roll_mean_168"] = df["load_mw"].shift(1).rolling(168, min_periods=1).mean()
    df["load_roll_max_24"]   = df["load_mw"].shift(1).rolling(24, min_periods=1).max()
    df["load_roll_min_24"]   = df["load_mw"].shift(1).rolling(24, min_periods=1).min()

    # Heating/Cooling Degree Days (HDD/CDD)
    df["hdd"] = (18.0 - df["temp_c"]).clip(lower=0.0)
    df["cdd"] = (df["temp_c"] - 18.0).clip(lower=0.0)

    # Fourier features
    df["sin_hour"] = np.sin(2.0 * np.pi * df["hour"] / 24.0)
    df["cos_hour"] = np.cos(2.0 * np.pi * df["hour"] / 24.0)
    df["sin_dow"]  = np.sin(2.0 * np.pi * df["dow"] / 7.0)
    df["cos_dow"]  = np.cos(2.0 * np.pi * df["dow"] / 7.0)
    df["sin_month"] = np.sin(2.0 * np.pi * df["month"] / 12.0)
    df["cos_month"] = np.cos(2.0 * np.pi * df["month"] / 12.0)

    # Load gradients (using historical values to prevent leakage)
    df["load_diff_1"]  = df["load_mw"].shift(1) - df["load_mw"].shift(2)
    df["load_diff_24"] = df["load_mw"].shift(24) - df["load_mw"].shift(48)

    # Temperature x hour interaction
    df["temp_x_hour"] = df["temp_c"] * df["hour"]

    df["region"] = cfg.region
    df = _tag_event_flags(df)

    # Determine max lag to drop rows with NaN values
    all_lags = list(cfg.lags) + [1, 2, 6, 12, 48]  # include 48 for load_diff_24
    max_lag = max(all_lags)
    df = df.dropna(subset=[f"load_lag_{max_lag}"]).reset_index(drop=True)
    return df


def build_dataset(
    settings: Settings | None = None,
    *,
    days: int | None = None,
    start: date | None = None,
    end: date | None = None,
) -> tuple[pd.DataFrame, dict]:
    s = settings or get_settings()
    s.region_processed_dir.mkdir(parents=True, exist_ok=True)
    s.raw_dir.mkdir(parents=True, exist_ok=True)

    if start is None or end is None:
        if days is not None:
            start, end = date_range_from_days(days)
        else:
            end = date(2024, 12, 31)
            start = date(2021, 1, 1)

    _ISO_NE_REGIONS = {"ISO-NE", "ISNE", ".Z.ISONE"}
    if s.data_region.upper() in {r.upper() for r in _ISO_NE_REGIONS}:
        load = fetch_iso_ne_load(
            start,
            end,
            region=s.data_region,
            raw_dir=s.raw_dir,
            username=s.iso_ne_username,
            password=s.iso_ne_password,
            use_synthetic_if_missing=s.use_synthetic_if_missing,
        )
    else:
        load = fetch_eia_load(
            start,
            end,
            region=s.data_region,
            raw_dir=s.raw_dir,
            api_key=s.eia_api_key,
            use_synthetic_if_missing=s.use_synthetic_if_missing,
        )
    load_index = pd.DatetimeIndex(load["timestamp"])
    weather = fetch_weather(
        start,
        end,
        provider=s.weather_provider,
        station=s.weather_station,
        raw_dir=s.raw_dir,
        token=s.noaa_token,
        use_synthetic_if_missing=s.use_synthetic_if_missing,
        load_index=load_index,
    )

    cfg = DataConfig(
        region=s.data_region,
        lags=tuple(s.lag_hours()),
        roll_windows=tuple(s.roll_hour_windows()),
        train_frac=s.train_frac,
        cal_frac=s.cal_frac,
    )
    features = build_features(load, weather, cfg)
    if len(features) < 8760 and days is not None and days >= 365:
        raise ValueError(f"Expected ≥8760 hourly rows for {days} days; got {len(features)}")

    report = assert_no_leakage(features)
    if not report.passed:
        raise ValueError(f"Leakage audit failed: {report.violations}")

    cfg_payload = {
        "region": cfg.region,
        "lags": cfg.lags,
        "roll_windows": cfg.roll_windows,
        "train_frac": cfg.train_frac,
        "cal_frac": cfg.cal_frac,
    }
    ch = config_hash(cfg_payload)
    splits = make_temporal_splits(features, cfg.train_frac, cfg.cal_frac, s.data_region, ch)
    splits.leakage_audit = "passed"

    features.to_parquet(s.features_path, index=False)
    save_splits(splits, s.splits_path)
    return features, splits.model_dump()
