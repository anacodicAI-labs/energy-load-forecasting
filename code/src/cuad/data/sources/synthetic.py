from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd


def generate_synthetic_load(
    start: datetime,
    hours: int = 8760,
    region: str = "ISO-NE",
    seed: int = 42,
) -> pd.DataFrame:
    """Demo hourly load when ISO-NE credentials or pulls are unavailable."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start=start, periods=hours, freq="h", tz="UTC")
    hour = idx.hour
    dow = idx.dayofweek
    base = 12000 + 2500 * np.sin(2 * np.pi * (hour / 24)) + 800 * (dow >= 5)
    temp = 10 + 12 * np.sin(2 * np.pi * (idx.dayofyear / 365)) + rng.normal(0, 2, hours)
    load = base + 180 * temp + rng.normal(0, 150, hours)
    return pd.DataFrame({"timestamp": idx, "region": region, "load_mw": load.astype(float)})


def generate_synthetic_weather(index: pd.DatetimeIndex, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 1)
    n = len(index)
    temp = 10 + 12 * np.sin(2 * np.pi * (index.dayofyear / 365)) + rng.normal(0, 2, n)
    return pd.DataFrame(
        {
            "timestamp": index,
            "temp_c": temp,
            "wind_ms": np.clip(rng.normal(5, 2, n), 0, None),
            "humidity": np.clip(rng.normal(60, 15, n), 0, 100),
            "precip": np.clip(rng.exponential(0.05, n), 0, None),
        }
    )
