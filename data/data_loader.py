"""
Energy Load Forecasting — Data Loader
======================================
Handles loading from:
  1. EIA API (multi-year electricity retail sales)
  2. NOAA CDO API (daily weather observations)
  3. Local FRED JSON files (macroeconomic indicators)

All fetched data is cached under data/processed/ for reuse.
"""

import json
import sys
import time
import logging
from pathlib import Path
from typing import Optional

import pandas as pd
import numpy as np
import requests

# Ensure project root is on path for config import
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def compare_and_update_cache(new_df: pd.DataFrame, cache_path: Path) -> pd.DataFrame:
    """
    Compare a freshly fetched DataFrame with the existing cache.
    Saves and updates the cache if differences are found.
    """
    if not cache_path.exists():
        new_df.to_csv(cache_path, index=False)
        log.info(f"Created new cache at {cache_path} with {len(new_df)} rows.")
        return new_df

    try:
        old_df = pd.read_csv(cache_path)
    except Exception as e:
        log.warning(f"Could not read existing cache file {cache_path} ({e}). Overwriting it.")
        new_df.to_csv(cache_path, index=False)
        return new_df

    # Align data types for robust comparison
    new_clean = new_df.copy()
    old_clean = old_df.copy()
    for df in [new_clean, old_clean]:
        for col in ["date", "period"]:
            if col in df.columns:
                df[col] = df[col].astype(str)

    # Simple comparison
    if new_clean.shape == old_clean.shape and new_clean.equals(old_clean):
        log.info(f"No changes detected compared to existing cache at {cache_path}.")
        return old_df

    log.info(f"New data detected! Updating cache at {cache_path}...")
    log.info(f"  Old shape: {old_df.shape} | New shape: {new_df.shape}")
    rows_added = len(new_df) - len(old_df)
    if rows_added > 0:
        log.info(f"  → Added {rows_added} new records.")
    elif rows_added < 0:
        log.info(f"  → Shape changed, removed/shifted {-rows_added} records.")

    new_df.to_csv(cache_path, index=False)
    return new_df


# ═══════════════════════════════════════════════════════════════════════════════
# 1. EIA API — Electricity Retail Sales (Monthly)
# ═══════════════════════════════════════════════════════════════════════════════

def fetch_eia_data(
    api_key: str = None,
    start: str = None,
    end: str = None,
    sectors: list = None,
    data_cols: list = None,
    cache_path: Optional[Path] = None,
    force_fetch: bool = True,
) -> pd.DataFrame:
    """
    Fetch monthly electricity retail-sales data from the EIA v2 API.

    Returns a DataFrame with columns:
        period, stateid, stateDescription, sectorid, sectorName,
        revenue, sales, price, customers
    """
    api_key = api_key or config.EIA_API_KEY
    start = start or config.EIA_START_DATE
    end = end or config.EIA_END_DATE
    sectors = sectors or config.EIA_SECTORS
    data_cols = data_cols or config.EIA_DATA_COLS

    if cache_path is None:
        cache_path = config.PROCESSED_DIR / "eia_cached.csv"

    # If cache exists and force_fetch is False, skip API entirely
    if not force_fetch and cache_path.exists():
        log.info(f"Loading cached EIA data directly from {cache_path}")
        return pd.read_csv(cache_path)

    # Check key before calling API
    if not api_key:
        log.warning("EIA API key not set. Falling back to cached data.")
        if cache_path.exists():
            return pd.read_csv(cache_path)
        raise ValueError(
            "EIA API key not set and no cached data is available."
        )

    log.info(f"Checking EIA API for updates: {start} → {end}, sectors={sectors}")

    try:
        all_rows = []
        offset = 0
        page_size = 5000  # EIA max per request

        while True:
            # Build URL manually to support repeated keys
            url = config.EIA_BASE_URL + f"?api_key={api_key}"
            url += f"&frequency={config.EIA_FREQUENCY}"
            url += f"&start={start}&end={end}"
            url += f"&offset={offset}&length={page_size}"
            url += "&sort[0][column]=period&sort[0][direction]=asc"

            for col in data_cols:
                url += f"&data[]={col}"

            for sec in sectors:
                url += f"&facets[sectorid][]={sec}"

            log.info(f"  → Requesting offset={offset}...")
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            data = resp.json()

            response_data = data.get("response", {}).get("data", [])
            if not response_data:
                break

            all_rows.extend(response_data)
            log.info(f"  → Got {len(response_data)} rows (total: {len(all_rows)})")

            # Check if there are more pages
            total = int(data.get("response", {}).get("total", 0))
            offset += page_size
            if offset >= total:
                break

            time.sleep(0.3)  # Rate limiting

        df = pd.DataFrame(all_rows)
        log.info(f"EIA data loaded from API: {df.shape[0]} rows, {df.shape[1]} columns")

        # Compare and update cache
        return compare_and_update_cache(df, cache_path)

    except Exception as e:
        log.warning(f"EIA API fetch failed: {e}. Falling back to cached data.")
        if cache_path.exists():
            return pd.read_csv(cache_path)
        raise


def load_eia_local() -> pd.DataFrame:
    """Load the existing local EIA CSV file (2023 only)."""
    path = config.RAW_DIR / "eia.csv"
    log.info(f"Loading local EIA data from {path}")
    df = pd.read_csv(path)
    log.info(f"Local EIA: {df.shape[0]} rows, periods: {df['period'].nunique()}")
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# 2. NOAA CDO API — Daily Weather Observations
# ═══════════════════════════════════════════════════════════════════════════════

def fetch_noaa_data(
    token: str = None,
    station_id: str = None,
    start_date: str = None,
    end_date: str = None,
    datatypes: list = None,
    cache_path: Optional[Path] = None,
    force_fetch: bool = True,
) -> pd.DataFrame:
    """
    Fetch daily weather data from the NOAA Climate Data Online API.

    The API has a 1-year limit per request, so we chunk by year.
    Also limited to 1000 results per request, so we paginate.

    Returns a DataFrame with columns: date, datatype, value, station
    """
    token = token or config.NOAA_TOKEN
    station_id = station_id or config.NOAA_STATION_ID
    start_date = start_date or config.NOAA_START_DATE
    end_date = end_date or config.NOAA_END_DATE
    datatypes = datatypes or config.NOAA_DATATYPES

    if cache_path is None:
        cache_path = config.PROCESSED_DIR / "noaa_cached.csv"

    # If cache exists and force_fetch is False, skip API entirely
    if not force_fetch and cache_path.exists():
        log.info(f"Loading cached NOAA data directly from {cache_path}")
        return pd.read_csv(cache_path)

    # Check key before calling API
    if not token:
        log.warning("NOAA token not set. Falling back to cached data.")
        if cache_path.exists():
            return pd.read_csv(cache_path)
        raise ValueError(
            "NOAA token not set and no cached data is available."
        )

    log.info(f"Checking NOAA API for updates: {start_date} → {end_date}")

    try:
        headers = {"token": token}
        start_dt = pd.Timestamp(start_date)
        end_dt = pd.Timestamp(end_date)
        all_rows = []

        # NOAA API limits to 1 year per request — chunk by year
        current_start = start_dt
        while current_start <= end_dt:
            current_end = min(
                current_start + pd.DateOffset(years=1) - pd.DateOffset(days=1),
                end_dt,
            )

            log.info(
                f"Fetching NOAA: {current_start.strftime('%Y-%m-%d')} → "
                f"{current_end.strftime('%Y-%m-%d')}"
            )

            offset = 1  # NOAA uses 1-based offset
            while True:
                params = {
                    "datasetid": config.NOAA_DATASET_ID,
                    "stationid": station_id,
                    "startdate": current_start.strftime("%Y-%m-%d"),
                    "enddate": current_end.strftime("%Y-%m-%d"),
                    "datatypeid": ",".join(datatypes),
                    "units": "metric",
                    "limit": 1000,
                    "offset": offset,
                }

                resp = requests.get(
                    config.NOAA_BASE_URL, headers=headers, params=params, timeout=30
                )

                if resp.status_code == 429:
                    log.warning("Rate limited — waiting 2 seconds...")
                    time.sleep(2)
                    continue

                resp.raise_for_status()
                data = resp.json()

                results = data.get("results", [])
                if not results:
                    break

                all_rows.extend(results)
                log.info(f"  → Got {len(results)} records (total: {len(all_rows)})")

                # Check for more pages
                metadata = data.get("metadata", {}).get("resultset", {})
                total_count = metadata.get("count", 0)
                offset += 1000

                if offset > total_count:
                    break

                time.sleep(0.25)  # 5 req/sec limit

            current_start = current_end + pd.DateOffset(days=1)

        df = pd.DataFrame(all_rows)
        if not df.empty:
            df["date"] = pd.to_datetime(df["date"])
        log.info(f"NOAA data loaded from API: {df.shape[0]} rows")

        # Compare and update cache
        return compare_and_update_cache(df, cache_path)

    except Exception as e:
        log.warning(f"NOAA API fetch failed: {e}. Falling back to cached data.")
        if cache_path.exists():
            return pd.read_csv(cache_path)
        raise


def load_noaa_local() -> pd.DataFrame:
    """Load the existing local NOAA CSV file (Jan–Feb 2022)."""
    path = config.RAW_DIR / "NOAA.csv"
    log.info(f"Loading local NOAA data from {path}")
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    log.info(f"Local NOAA: {df.shape[0]} rows, dates: {df['date'].nunique()}")
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# 3. FRED — Macroeconomic Indicators (Local JSON Files)
# ═══════════════════════════════════════════════════════════════════════════════

def load_fred_series(name: str) -> pd.DataFrame:
    """
    Load a single FRED JSON file and return as a clean DataFrame.

    Parameters
    ----------
    name : str
        Short name from config.FRED_FILES (e.g. "unemployment_rate")

    Returns
    -------
    pd.DataFrame with columns: date, {name}
    """
    filename = config.FRED_FILES.get(name)
    if filename is None:
        raise ValueError(
            f"Unknown FRED series: {name}. "
            f"Available: {list(config.FRED_FILES.keys())}"
        )

    filepath = config.FRED_DIR / filename
    if not filepath.exists():
        raise FileNotFoundError(f"FRED file not found: {filepath}")

    with open(filepath) as f:
        data = json.load(f)

    observations = data.get("observations", [])
    if not observations:
        log.warning(f"No observations in {filename}")
        return pd.DataFrame(columns=["date", name])

    df = pd.DataFrame(observations)[["date", "value"]]
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")  # '.' → NaN
    df = df.rename(columns={"value": name})
    df = df.dropna(subset=[name])

    log.info(
        f"FRED [{name}]: {len(df)} records, "
        f"{df['date'].min().strftime('%Y-%m')} → {df['date'].max().strftime('%Y-%m')}"
    )

    return df


def load_all_fred() -> pd.DataFrame:
    """
    Load all FRED series and merge into a single DataFrame on 'date'.

    Handles mixed frequencies by resampling everything to monthly and
    forward-filling quarterly data.
    """
    log.info("Loading all FRED series...")

    merged = None
    for name in config.FRED_FILES:
        try:
            df = load_fred_series(name)
        except FileNotFoundError as e:
            log.warning(f"Skipping {name}: {e}")
            continue

        # Resample to monthly (start of month)
        df = df.set_index("date")
        df = df.resample("MS").mean()  # Monthly Start; average for daily data

        if merged is None:
            merged = df
        else:
            merged = merged.join(df, how="outer")

    if merged is not None:
        # Forward-fill quarterly gaps (GDP, CPI, etc.)
        merged = merged.ffill()
        merged = merged.reset_index()
        log.info(
            f"All FRED merged: {merged.shape[0]} rows × {merged.shape[1]} columns"
        )

    return merged


# ═══════════════════════════════════════════════════════════════════════════════
# Quick Test
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # Test FRED loading (always works — local files)
    fred_df = load_all_fred()
    print("\n=== FRED Data Sample ===")
    print(fred_df.head())
    print(f"\nShape: {fred_df.shape}")
    print(f"Date range: {fred_df['date'].min()} → {fred_df['date'].max()}")

    # Test local EIA
    eia_df = load_eia_local()
    print("\n=== EIA Local Sample ===")
    print(eia_df.head())

    # Test local NOAA
    noaa_df = load_noaa_local()
    print("\n=== NOAA Local Sample ===")
    print(noaa_df.head())

    # Test API calls (only if keys are set)
    if config.EIA_API_KEY:
        print("\n--- Fetching EIA API data ---")
        eia_api_df = fetch_eia_data()
        print(f"EIA API: {eia_api_df.shape}")

    if config.NOAA_TOKEN:
        print("\n--- Fetching NOAA API data ---")
        noaa_api_df = fetch_noaa_data()
        print(f"NOAA API: {noaa_api_df.shape}")
