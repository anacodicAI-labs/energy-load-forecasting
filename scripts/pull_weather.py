#!/usr/bin/env python3
"""Pull hourly weather into data/raw/weather/."""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cuad.config.settings import get_settings
from cuad.data.sources.weather import date_range_from_days, fetch_weather

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=400, help="Number of days to pull")
    args = parser.parse_args()
    s = get_settings()
    start, end = date_range_from_days(args.days)
    idx = pd.date_range(f"{start}T00:00:00Z", f"{end}T23:00:00Z", freq="h", tz="UTC")
    df = fetch_weather(
        start,
        end,
        provider=s.weather_provider,
        station=s.weather_station,
        raw_dir=s.raw_dir,
        token=s.noaa_token,
        use_synthetic_if_missing=s.use_synthetic_if_missing,
        load_index=idx,
    )
    print(f"Pulled {len(df)} weather rows ({start} → {end}) → {s.raw_dir / 'weather'}")
