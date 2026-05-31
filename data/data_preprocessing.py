"""
Energy Load Forecasting — Data Preprocessing
===============================================
Merges all raw data sources (FRED, EIA, NOAA) into a single
monthly DataFrame and applies feature engineering.

Called by train_model.py via:
    from data.data_preprocessing import build_dataset
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from data.data_loader import (
    fetch_eia_data,
    fetch_noaa_data,
    load_eia_local,
    load_noaa_local,
    load_all_fred,
)
from features.feature_engineering import (
    add_temporal_features,
    add_lag_features,
    add_rolling_features,
    add_pct_change_features,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# EIA → Monthly Aggregate
# ═══════════════════════════════════════════════════════════════════════════════

def _aggregate_eia(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate EIA retail-sales data to national monthly totals.

    Input columns vary between the local CSV and the API-cached CSV:
      - Local:  period, stateid, sectorid, revenue, ...  (no 'sales' column)
      - Cached: period, stateid, sectorid, revenue, sales, price, customers, ...

    Returns a DataFrame with columns: date, eia_total_sales, eia_total_revenue,
    eia_avg_price, eia_total_customers  (whichever are available).
    """
    df = df.copy()

    # Normalise period → date
    df["date"] = pd.to_datetime(df["period"], format="mixed")

    # Filter out 'ALL' and 'OTH' sectors to avoid double-counting
    if "sectorid" in df.columns:
        df = df[df["sectorid"].isin(config.EIA_SECTORS)]

    # Convert numeric columns (they may be strings from CSV)
    numeric_cols = ["revenue", "sales", "price", "customers"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # --- Aggregate to national monthly totals ---
    agg_dict = {}
    if "sales" in df.columns:
        agg_dict["sales"] = "sum"
    if "revenue" in df.columns:
        agg_dict["revenue"] = "sum"
    if "price" in df.columns:
        agg_dict["price"] = "mean"       # average across states/sectors
    if "customers" in df.columns:
        agg_dict["customers"] = "sum"

    if not agg_dict:
        log.warning("No numeric EIA columns found to aggregate.")
        return pd.DataFrame(columns=["date"])

    monthly = df.groupby("date").agg(agg_dict).reset_index()

    # Rename to namespaced columns
    rename_map = {
        "sales": "eia_total_sales",
        "revenue": "eia_total_revenue",
        "price": "eia_avg_price",
        "customers": "eia_total_customers",
    }
    monthly = monthly.rename(columns={k: v for k, v in rename_map.items() if k in monthly.columns})

    log.info(
        f"EIA aggregated: {len(monthly)} months, "
        f"columns={list(monthly.columns)}"
    )
    return monthly


# ═══════════════════════════════════════════════════════════════════════════════
# NOAA → Monthly Aggregate
# ═══════════════════════════════════════════════════════════════════════════════

def _aggregate_noaa(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pivot daily NOAA weather observations into monthly averages.

    Input shape (long format):  date, datatype, value, ...
    Output columns:  date, TAVG, TMAX, TMIN, PRCP, AWND, RHAV, SNOW
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")

    # Pivot: one column per datatype
    pivoted = df.pivot_table(
        index="date", columns="datatype", values="value", aggfunc="mean"
    )

    # Resample to monthly average
    monthly = pivoted.resample("MS").mean()
    monthly = monthly.reset_index()

    # Prefix columns with 'weather_' for clarity
    rename = {col: f"weather_{col.lower()}" for col in monthly.columns if col != "date"}
    monthly = monthly.rename(columns=rename)

    log.info(
        f"NOAA aggregated: {len(monthly)} months, "
        f"columns={list(monthly.columns)}"
    )
    return monthly


# ═══════════════════════════════════════════════════════════════════════════════
# Main Build Function
# ═══════════════════════════════════════════════════════════════════════════════

def build_dataset(
    use_api: bool = False,
    target_col: str = None,
) -> pd.DataFrame:
    """
    Build the full merged dataset for modelling.

    Steps:
        1. Load FRED macro data (always available locally)
        2. Load EIA electricity data (API or local)
        3. Load NOAA weather data (API or local)
        4. Merge all on monthly date
        5. Apply feature engineering
        6. Drop initial NaN rows from lagging/rolling

    Parameters
    ----------
    use_api : bool
        If True, fetch EIA + NOAA from APIs (requires keys).
        If False, use local/cached files.
    target_col : str
        Target variable name.  Used for lag/rolling feature engineering.
        Defaults to config.TARGET_VARIABLE.

    Returns
    -------
    pd.DataFrame — clean, feature-enriched monthly DataFrame
    """
    target_col = target_col or config.TARGET_VARIABLE

    # ── 1. FRED (local JSON files) ────────────────────────────────────────────
    log.info("Loading FRED macroeconomic indicators...")
    fred_df = load_all_fred()

    if fred_df is None or fred_df.empty:
        log.error("FRED data is empty — cannot proceed.")
        raise RuntimeError("FRED data failed to load.")

    merged = fred_df.copy()
    log.info(f"FRED base: {merged.shape[0]} rows × {merged.shape[1]} cols")

    # ── 2. EIA electricity data ───────────────────────────────────────────────
    eia_df = None
    try:
        if use_api:
            log.info("Fetching EIA data from API...")
            raw_eia = fetch_eia_data()
        else:
            # Try cached first, then fall back to local
            cache = config.PROCESSED_DIR / "eia_cached.csv"
            if cache.exists():
                log.info(f"Loading cached EIA data from {cache}")
                raw_eia = pd.read_csv(cache)
            else:
                log.info("No cached EIA — loading local EIA CSV...")
                raw_eia = load_eia_local()

        eia_df = _aggregate_eia(raw_eia)
    except Exception as e:
        log.warning(f"EIA data unavailable ({e}). Continuing without it.")

    if eia_df is not None and not eia_df.empty:
        merged = pd.merge(merged, eia_df, on="date", how="outer")
        log.info(f"After EIA merge: {merged.shape[0]} rows × {merged.shape[1]} cols")

    # ── 3. NOAA weather data ──────────────────────────────────────────────────
    noaa_df = None
    try:
        if use_api:
            log.info("Fetching NOAA data from API...")
            raw_noaa = fetch_noaa_data()
        else:
            cache = config.PROCESSED_DIR / "noaa_cached.csv"
            if cache.exists():
                log.info(f"Loading cached NOAA data from {cache}")
                raw_noaa = pd.read_csv(cache)
            else:
                log.info("No cached NOAA — loading local NOAA CSV...")
                raw_noaa = load_noaa_local()

        noaa_df = _aggregate_noaa(raw_noaa)
    except Exception as e:
        log.warning(f"NOAA data unavailable ({e}). Continuing without it.")

    if noaa_df is not None and not noaa_df.empty:
        merged = pd.merge(merged, noaa_df, on="date", how="outer")
        log.info(f"After NOAA merge: {merged.shape[0]} rows × {merged.shape[1]} cols")

    # ── 4. Sort and validate target ───────────────────────────────────────────
    merged = merged.sort_values("date").reset_index(drop=True)

    if target_col not in merged.columns:
        log.error(
            f"Target '{target_col}' not found after merge. "
            f"Available: {sorted(merged.columns)}"
        )
        raise KeyError(f"Target column '{target_col}' not in merged dataset.")

    # Drop rows where target is NaN
    before = len(merged)
    merged = merged.dropna(subset=[target_col])
    if len(merged) < before:
        log.info(f"Dropped {before - len(merged)} rows with NaN target.")

    # ── 5. Feature Engineering ────────────────────────────────────────────────
    log.info("Applying feature engineering...")

    # Temporal features (month, quarter, sin/cos, seasonal flags)
    merged = add_temporal_features(merged)

    # Lag features on the target
    merged = add_lag_features(merged, target_col)

    # Rolling statistics on the target
    merged = add_rolling_features(merged, target_col)

    # Percent-change for key economic indicators
    econ_cols = [
        col for col in [
            "real_gdp", "cpi_energy", "crude_oil_wti", "nat_gas_price",
            "industrial_production", "unemployment_rate", "real_pce",
        ]
        if col in merged.columns
    ]
    if econ_cols:
        merged = add_pct_change_features(merged, econ_cols)

    # ── 6. Final Cleanup ──────────────────────────────────────────────────────
    # Drop the first few rows that are NaN due to lagging (up to max lag = 12)
    merged = merged.dropna(subset=[f"{target_col}_lag12"]).reset_index(drop=True)

    # Replace any remaining infinities from pct_change
    merged = merged.replace([np.inf, -np.inf], np.nan)

    log.info(
        f"Final dataset: {merged.shape[0]} rows × {merged.shape[1]} cols, "
        f"date range: {merged['date'].min()} → {merged['date'].max()}"
    )

    return merged


# ═══════════════════════════════════════════════════════════════════════════════
# Quick Test
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    df = build_dataset(use_api=False, target_col="nat_gas_consumption")
    print(f"\nShape: {df.shape}")
    print(f"Columns: {sorted(df.columns)}")
    print(f"\nFirst 5 rows:")
    print(df.head())
    print(f"\nTarget stats:")
    print(df["nat_gas_consumption"].describe())
