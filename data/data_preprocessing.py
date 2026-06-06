"""
Energy Load Forecasting — Data Preprocessing
===============================================
Provides two distinct pipeline stages:

  1. load_raw_data(use_api, target_col)
       Loads and merges FRED + EIA + NOAA into a clean monthly DataFrame.
       No feature engineering is applied here.

  2. apply_feature_engineering(df, target_col)
       Takes the merged raw DataFrame and produces temporal, lag, rolling,
       and percent-change features, then drops initial NaN rows.

  build_dataset()  — thin wrapper that calls both stages sequentially
                     (retained for backward compatibility with Colab notebook).

Called by train_model.py via:
    from data.data_preprocessing import load_raw_data, apply_feature_engineering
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

# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 1 — Data Loading & Merging
# ═══════════════════════════════════════════════════════════════════════════════

def load_raw_data(
    use_api: bool = False,
    target_col: str = None,
) -> pd.DataFrame:
    """
    STAGE 1: Load and merge all raw data sources.

    Loads FRED macroeconomic indicators, EIA electricity retail-sales data,
    and NOAA weather observations. Merges them into a single monthly DataFrame
    aligned on 'date'. Validates that the target column is present and drops
    any rows where the target is NaN.

    No feature engineering is applied here — the returned DataFrame contains
    only the original source columns.

    Parameters
    ----------
    use_api : bool
        If True, fetch EIA + NOAA from live APIs (requires API keys in .env).
        If False, use local/cached CSV files (default).
    target_col : str
        Target variable to forecast. Used for NaN-target validation.
        Defaults to config.TARGET_VARIABLE.

    Returns
    -------
    pd.DataFrame — clean, merged monthly DataFrame (no engineered features)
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

    log.info(
        f"Raw dataset: {merged.shape[0]} rows × {merged.shape[1]} cols, "
        f"date range: {merged['date'].min()} → {merged['date'].max()}"
    )
    return merged


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 2 — Feature Engineering
# ═══════════════════════════════════════════════════════════════════════════════

def apply_feature_engineering(
    df: pd.DataFrame,
    target_col: str = None,
) -> pd.DataFrame:
    """
    STAGE 2: Apply all feature engineering transforms to the merged DataFrame.

    Produces:
      - Temporal features: month, quarter, year, cyclical sin/cos encodings,
        seasonal flags (is_summer, is_winter)
      - Lag features: target at t-1, t-2, t-3, t-6, t-12
      - Rolling features: rolling mean and std over 3, 6, 12-month windows
      - Percent-change features: MoM, QoQ, YoY change for economic indicators

    Then drops the first rows made NaN by lag creation (up to lag-12 window)
    and replaces infinities introduced by percent-change calculations.

    Parameters
    ----------
    df : pd.DataFrame
        Clean merged DataFrame as returned by load_raw_data().
    target_col : str
        Target variable name. Defaults to config.TARGET_VARIABLE.

    Returns
    -------
    pd.DataFrame — fully feature-enriched DataFrame ready for modelling
    """
    target_col = target_col or config.TARGET_VARIABLE
    df = df.copy()

    log.info(f"Input shape: {df.shape[0]} rows × {df.shape[1]} cols")

    # ── Temporal features ─────────────────────────────────────────────────────
    df = add_temporal_features(df)
    log.info(f"After temporal features: {df.shape[1]} cols")

    # ── Lag features ──────────────────────────────────────────────────────────
    df = add_lag_features(df, target_col)
    log.info(f"After lag features: {df.shape[1]} cols")

    # ── Rolling statistics ────────────────────────────────────────────────────
    df = add_rolling_features(df, target_col)
    log.info(f"After rolling features: {df.shape[1]} cols")

    # ── Percent-change for economic indicators ────────────────────────────────
    econ_cols = [
        col for col in [
            "real_gdp", "cpi_energy", "crude_oil_wti", "nat_gas_price",
            "industrial_production", "unemployment_rate", "real_pce",
        ]
        if col in df.columns
    ]
    if econ_cols:
        df = add_pct_change_features(df, econ_cols)
        log.info(f"After pct-change features ({len(econ_cols)} indicators): {df.shape[1]} cols")

    # ── Final cleanup ─────────────────────────────────────────────────────────
    # Drop first rows that are NaN because of the lag-12 window
    before = len(df)
    df = df.dropna(subset=[f"{target_col}_lag12"]).reset_index(drop=True)
    log.info(f"Dropped {before - len(df)} initial rows (lag-12 warm-up)")

    # Replace any infinities from pct_change divisions
    df = df.replace([np.inf, -np.inf], np.nan)

    log.info(
        f"Final feature set: {df.shape[0]} rows × {df.shape[1]} cols, "
        f"date range: {df['date'].min()} → {df['date'].max()}"
    )
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# Backward-Compat Wrapper
# ═══════════════════════════════════════════════════════════════════════════════

def build_dataset(
    use_api: bool = False,
    target_col: str = None,
) -> pd.DataFrame:
    """
    Convenience wrapper: runs Stage 1 (load_raw_data) then Stage 2
    (apply_feature_engineering) in sequence.

    Retained for backward compatibility with the Colab notebook and any
    scripts that imported build_dataset directly.
    """
    target_col = target_col or config.TARGET_VARIABLE
    df = load_raw_data(use_api=use_api, target_col=target_col)
    df = apply_feature_engineering(df, target_col=target_col)
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# Quick Test
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    raw = load_raw_data(use_api=False, target_col="nat_gas_consumption")
    print(f"\nRaw shape: {raw.shape}")

    featured = apply_feature_engineering(raw, target_col="nat_gas_consumption")
    print(f"Featured shape: {featured.shape}")
    print(f"Columns: {sorted(featured.columns)}")
    print(f"\nFirst 5 rows:")
    print(featured.head())
    print(f"\nTarget stats:")
    print(featured["nat_gas_consumption"].describe())
