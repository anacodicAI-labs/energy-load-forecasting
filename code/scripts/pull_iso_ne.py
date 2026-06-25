#!/usr/bin/env python3
"""Pull ISO-NE hourly load into data/raw/iso_ne/."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cuad.config.settings import get_settings
from cuad.data.sources.iso_ne import fetch_iso_ne_load
from cuad.data.sources.weather import date_range_from_days

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=400, help="Number of days to pull")
    args = parser.parse_args()
    s = get_settings()
    start, end = date_range_from_days(args.days)
    df = fetch_iso_ne_load(
        start,
        end,
        region=s.data_region,
        raw_dir=s.raw_dir,
        username=s.iso_ne_username,
        password=s.iso_ne_password,
        use_synthetic_if_missing=s.use_synthetic_if_missing,
    )
    print(f"Pulled {len(df)} load rows ({start} → {end}) → {s.raw_dir / 'iso_ne'}")
