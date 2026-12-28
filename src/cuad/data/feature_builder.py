from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from cuad.config.settings import Settings, get_settings
from cuad.data.cache import config_hash
from cuad.data.leakage_audit import assert_no_leakage
from cuad.data.regimes import REGIME_RULE, tag_regimes
from cuad.data.schemas import SplitSpec
from cuad.data.sources.calendar import build_calendar
from cuad.data.sources.eia import fetch_eia_load
from cuad.data.sources.iso_ne import fetch_iso_ne_load
from cuad.data.sources.weather import date_range_from_days, fetch_weather
from cuad.data.splits import make_calendar_splits, make_temporal_splits, save_splits, slice_by_split


@dataclass
class DataConfig:
    region: str = "ISO-NE"
    lags: tuple[int, ...] = (24, 48, 168)
    roll_windows: tuple[int, ...] = (24,)
    train_frac: float = 0.7
    cal_frac: float = 0.15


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
    # event_flag (regime labels) is added by build_dataset once the split is
    # known, because its thresholds are fitted on the train years only.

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
    """Fetch load + weather, build features, audit, split, tag regimes, write.

    Date range: ``days`` (the last N days) or ``start`` / ``end``, falling back
    to the study period in Settings (PANELCAST_DATA_START / _END, 2019-2024).
    Split: ``Settings.split_mode``. "calendar" (default) cuts at local midnight
    on cal_start and test_start; "fraction" uses train_frac / cal_frac.
    Regime thresholds (event_flag) are fitted on the train split only.
    """
    s = settings or get_settings()
    s.region_processed_dir.mkdir(parents=True, exist_ok=True)
    s.raw_dir.mkdir(parents=True, exist_ok=True)

    if days is not None:
        if start is not None or end is not None:
            raise ValueError("pass either days or start/end, not both")
        start, end = date_range_from_days(days)
    else:
        start = start or s.data_start
        end = end or s.data_end
    if start > end:
        raise ValueError(f"start ({start}) is after end ({end})")

    _ISO_NE_REGIONS = {"ISO-NE", "ISNE", ".Z.ISONE"}
    if s.data_region.upper() in {r.upper() for r in _ISO_NE_REGIONS}:
        load = fetch_iso_ne_load(
            start,
            end,
            region=s.data_region,
            raw_dir=s.raw_dir,
            username=s.iso_ne_username,
            password=s.iso_ne_password,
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
    # Weather is fetched by UTC day, but load days are US/Eastern: the last
    # local day runs to 04:00-05:00 UTC the next day. Ask for one more day so
    # those hours get weather, unless that day hasn't happened yet.
    weather_end = end + timedelta(days=1) if end + timedelta(days=1) < date.today() else end
    weather = fetch_weather(
        start,
        weather_end,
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

    mode = s.split_mode.strip().lower()
    cfg_payload = {
        "region": cfg.region,
        "lags": cfg.lags,
        "roll_windows": cfg.roll_windows,
        "start": start,
        "end": end,
        "split_mode": mode,
        "regime_rule": REGIME_RULE,
    }
    if mode == "calendar":
        cfg_payload.update(cal_start=s.cal_start, test_start=s.test_start)
        if s.test_end is not None:  # only when set, so the main run's hash is unchanged
            cfg_payload.update(test_end=s.test_end)
        splits = make_calendar_splits(
            features, s.cal_start, s.test_start, s.data_region, config_hash(cfg_payload),
            test_end=s.test_end,
        )
    elif mode == "fraction":
        cfg_payload.update(train_frac=cfg.train_frac, cal_frac=cfg.cal_frac)
        splits = make_temporal_splits(
            features, cfg.train_frac, cfg.cal_frac, s.data_region, config_hash(cfg_payload)
        )
    else:
        raise ValueError(f"PANELCAST_DATA_SPLIT_MODE must be 'calendar' or 'fraction', got {s.split_mode!r}")
    splits.leakage_audit = "passed"

    train_mask = pd.to_datetime(features["timestamp"], utc=True) <= pd.Timestamp(splits.train.end)
    features, splits.regime_thresholds = tag_regimes(features, train_mask)

    features.to_parquet(s.features_path, index=False)
    save_splits(splits, s.splits_path)
    return features, splits.model_dump()


def dataset_summary(features: pd.DataFrame, spec: SplitSpec) -> list[str]:
    """Human-readable lines describing a built dataset (printed by build-data)."""
    lines = []
    for name in ("train", "calibration", "test"):
        part = slice_by_split(features, spec, name)
        window = getattr(spec, name)
        imputed = int(part["imputed"].sum()) if "imputed" in part.columns else 0
        lines.append(f"  {name:<12}{len(part):>7} h   {window.start} -> {window.end}   imputed={imputed}")
    if "event_flag" in features.columns:
        test = slice_by_split(features, spec, "test")
        counts = test["event_flag"].fillna("normal").value_counts()
        lines.append("  test regime hours: " + ", ".join(f"{k}={v}" for k, v in counts.items()))
    if spec.regime_thresholds:
        lines.append(f"  regime thresholds (train split): {spec.regime_thresholds}")
    return lines
