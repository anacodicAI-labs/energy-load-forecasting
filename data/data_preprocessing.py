"""
Energy Load Forecasting — Data Preprocessing
==============================================
Handles merging, cleaning, and resampling of raw data.
Feature engineering is delegated to features/feature_engineering.py.
"""

import sys
import logging
from pathlib import Path

import numpy as np
import pandas as pd

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from data.data_loader import (
    load_all_fred,
    fetch_eia_data,
    fetch_noaa_data,
    load_eia_local,
    load_noaa_local,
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
# 1. EIA Processing — Aggregate to National Monthly
# ═══════════════════════════════════════════════════════════════════════════════

def process_eia(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate EIA state-level data to national monthly totals.

    Input columns: period, stateid, sectorid, sectorName, revenue, sales, price, customers
    Output columns: date, eia_total_revenue, eia_total_sales, eia_avg_price,
                    eia_total_customers, eia_res_sales, eia_com_sales, eia_ind_sales
    """
    log.info("Processing EIA data...")

    df = df.copy()
    df["date"] = pd.to_datetime(df["period"], format="mixed")

    # Convert numeric columns
    for col in ["revenue", "sales", "price", "customers"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # National aggregates by sector per month
    result_frames = []

    # Build aggregation dict dynamically based on available columns
    agg_dict = {}
    if "revenue" in df.columns:
        agg_dict["eia_total_revenue"] = ("revenue", "sum")
    if "sales" in df.columns:
        agg_dict["eia_total_sales"] = ("sales", "sum")
    if "price" in df.columns:
        agg_dict["eia_avg_price"] = ("price", "mean")
    if "customers" in df.columns:
        agg_dict["eia_total_customers"] = ("customers", "sum")

    if agg_dict:
        total = df.groupby("date").agg(**agg_dict).reset_index()
        result_frames.append(total)

    # Per-sector breakdown (use sales if available, else revenue)
    value_col = "sales" if "sales" in df.columns else "revenue"
    for sector_id, label in [("RES", "res"), ("COM", "com"), ("IND", "ind")]:
        sector_df = df[df["sectorid"] == sector_id]
        if not sector_df.empty:
            sec_agg = (
                sector_df.groupby("date")
                .agg(**{f"eia_{label}_{value_col}": (value_col, "sum")})
                .reset_index()
            )
            result_frames.append(sec_agg)

    # Merge all
    merged = result_frames[0]
    for frame in result_frames[1:]:
        merged = merged.merge(frame, on="date", how="outer")

    merged = merged.sort_values("date").reset_index(drop=True)
    log.info(
        f"EIA processed: {merged.shape}, "
        f"range: {merged['date'].min()} → {merged['date'].max()}"
    )

    return merged


# ═══════════════════════════════════════════════════════════════════════════════
# 2. NOAA Processing — Daily → Monthly Weather Features
# ═══════════════════════════════════════════════════════════════════════════════

def process_noaa(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert long-format daily NOAA data into wide-format monthly averages.

    Produces columns: date, weather_tavg, weather_tmax, weather_tmin,
                      weather_prcp, weather_awnd, weather_rhav, weather_snow,
                      weather_hdd (heating degree days),
                      weather_cdd (cooling degree days)
    """
    log.info("Processing NOAA data...")

    df = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        df["date"] = pd.to_datetime(df["date"])

    df["value"] = pd.to_numeric(df["value"], errors="coerce")

    # Pivot: each datatype becomes a column
    daily = df.pivot_table(
        index="date", columns="datatype", values="value", aggfunc="mean"
    ).reset_index()

    # Rename columns to lowercase
    daily.columns = [c.lower() for c in daily.columns]

    # Scale NOAA values (tenths of degrees → degrees, etc.)
    scale_map = {
        "tavg": 0.1,   # tenths of °C → °C
        "tmax": 0.1,
        "tmin": 0.1,
        "prcp": 0.1,   # tenths of mm → mm
        "awnd": 0.1,   # tenths of m/s → m/s
        "adpt": 0.1,
        "awbt": 0.1,
    }
    for col, factor in scale_map.items():
        if col in daily.columns:
            daily[col] = daily[col] * factor

    # Compute Heating Degree Days (HDD) and Cooling Degree Days (CDD)
    # These are critical energy demand drivers
    if "tavg" in daily.columns:
        base_temp = 18.3  # 65°F standard base
        daily["hdd"] = np.maximum(base_temp - daily["tavg"], 0)
        daily["cdd"] = np.maximum(daily["tavg"] - base_temp, 0)

    # Resample to monthly
    daily = daily.set_index("date")
    monthly = daily.resample("MS").agg({
        col: "mean" if col not in ["prcp", "snow", "hdd", "cdd"] else "sum"
        for col in daily.columns
    }).reset_index()

    # Prefix columns
    rename_map = {c: f"weather_{c}" for c in monthly.columns if c != "date"}
    monthly = monthly.rename(columns=rename_map)

    log.info(
        f"NOAA processed: {monthly.shape}, "
        f"range: {monthly['date'].min()} → {monthly['date'].max()}"
    )

    return monthly


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Master Pipeline — Merge Everything
# ═══════════════════════════════════════════════════════════════════════════════

def build_dataset(
    use_api: bool = False,
    target_col: str = None,
) -> pd.DataFrame:
    """
    Build the complete merged dataset for modeling.

    Pipeline:
        1. Load FRED (local JSON) → monthly
        2. Load EIA (API or local) → national monthly
        3. Load NOAA (API or local) → monthly weather
        4. Merge all on date
        5. Apply feature engineering (from features/ module)
        6. Save to data/processed/

    Parameters
    ----------
    use_api : bool
        If True, fetch fresh data from EIA & NOAA APIs.
        If False, use local files only.
    target_col : str
        Name of the target variable column (default from config).

    Returns
    -------
    pd.DataFrame — fully merged, feature-engineered, ready for modeling.
    """
    target_col = target_col or config.TARGET_VARIABLE

    # ── 1. Load FRED (always local) ──
    fred_df = load_all_fred()

    # ── 2. Load EIA ──
    if use_api and config.EIA_API_KEY:
        eia_raw = fetch_eia_data()
        eia_df = process_eia(eia_raw)
    else:
        eia_raw = load_eia_local()
        eia_df = process_eia(eia_raw)

    # ── 3. Load NOAA ──
    if use_api and config.NOAA_TOKEN:
        noaa_raw = fetch_noaa_data()
        noaa_df = process_noaa(noaa_raw)
    else:
        noaa_raw = load_noaa_local()
        noaa_df = process_noaa(noaa_raw)

    # ── 4. Merge everything on date ──
    log.info("Merging all datasets...")

    # Start with FRED (largest date range)
    merged = fred_df.copy()

    # Merge EIA
    merged = merged.merge(eia_df, on="date", how="left")

    # Merge NOAA weather
    merged = merged.merge(noaa_df, on="date", how="left")

    # ── 5. Sort by date ──
    merged = merged.sort_values("date").reset_index(drop=True)

    # ── 6. Add temporal features ──
    merged = add_temporal_features(merged)

    # ── 7. Add lag & rolling features for the target ──
    if target_col in merged.columns:
        merged = add_lag_features(merged, target_col)
        merged = add_rolling_features(merged, target_col)

        # Percentage change features for key economic indicators
        econ_cols = [
            "real_gdp", "industrial_production", "unemployment_rate",
            "crude_oil_wti", "nat_gas_price", "cpi_energy",
        ]
        econ_cols = [c for c in econ_cols if c in merged.columns]
        merged = add_pct_change_features(merged, econ_cols)
    else:
        log.warning(
            f"Target column '{target_col}' not found in merged data. "
            f"Available: {list(merged.columns)}"
        )

    # ── 8. Drop rows with NaN from lagging (first few rows) ──
    initial_len = len(merged)
    merged = merged.dropna(
        subset=[target_col] if target_col in merged.columns else []
    )
    log.info(f"Dropped {initial_len - len(merged)} rows with NaN target values")

    # ── 9. Final info ──
    log.info(
        f"\n{'='*60}\n"
        f"FINAL DATASET\n"
        f"{'='*60}\n"
        f"Shape: {merged.shape}\n"
        f"Date range: {merged['date'].min()} → {merged['date'].max()}\n"
        f"Features: {merged.shape[1] - 1}\n"
        f"Target: {target_col}\n"
        f"{'='*60}"
    )

    # Save to data/processed/
    output_path = config.PROCESSED_DIR / "merged_dataset.csv"
    merged.to_csv(output_path, index=False)
    log.info(f"Saved merged dataset to {output_path}")

    return merged


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # Note: eia_total_sales requires API data. 
    # If running with local eia.csv (which only has revenue), use target_col="eia_total_revenue"
    df = build_dataset(use_api=False, target_col="eia_total_sales")
    print("\n=== Final Dataset ===")
    print(df.head(10))
    print(f"\nColumns ({len(df.columns)}):")
    for c in sorted(df.columns):
        print(f"  {c}")
