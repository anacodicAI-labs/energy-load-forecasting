"""
Energy Load Forecasting — Feature Engineering
===============================================
All feature engineering functions extracted into a dedicated module.

Features produced:
  - Temporal: month/quarter sin/cos encoding, year
  - Lag: target at t-1, t-2, t-3, t-6, t-12
  - Rolling: mean & std over 3, 6, 12 month windows
  - Percent change: 1-month, 3-month, 12-month changes for economic indicators
"""

import numpy as np
import pandas as pd


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Temporal Features
# ═══════════════════════════════════════════════════════════════════════════════

def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add time-based features from the date column.

    Creates:
      - month, year, quarter (integer)
      - month_sin, month_cos (cyclical — captures Jan ≈ Dec)
      - quarter_sin, quarter_cos (cyclical)
      - is_summer, is_winter (seasonal flags)
    """
    df = df.copy()
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year
    df["quarter"] = df["date"].dt.quarter

    # Cyclical encoding for month (captures Jan≈Dec proximity)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    # Cyclical encoding for quarter
    df["quarter_sin"] = np.sin(2 * np.pi * df["quarter"] / 4)
    df["quarter_cos"] = np.cos(2 * np.pi * df["quarter"] / 4)

    # Seasonal flags
    df["is_summer"] = df["month"].isin([6, 7, 8]).astype(int)  # June, July, August
    df["is_winter"] = df["month"].isin([12, 1, 2]).astype(int)  # December, January, February

    return df


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Lag Features
# ═══════════════════════════════════════════════════════════════════════════════

def add_lag_features(
    df: pd.DataFrame, target_col: str, lags: list = None
) -> pd.DataFrame:
    """
    Add lagged values of the target variable.

    Default lags: [1, 2, 3, 6, 12] (months).
    Produces columns: {target}_lag1, {target}_lag2, ...
    """
    if lags is None:
        lags = [1, 2, 3, 6, 12]

    df = df.copy()
    for lag in lags:
        df[f"{target_col}_lag{lag}"] = df[target_col].shift(lag)

    return df


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Rolling Window Features
# ═══════════════════════════════════════════════════════════════════════════════

def add_rolling_features(
    df: pd.DataFrame, target_col: str, windows: list = None
) -> pd.DataFrame:
    """
    Add rolling mean and standard deviation for the target variable.

    Default windows: [3, 6, 12] (months).
    Produces columns: {target}_roll_mean_3, {target}_roll_std_3, ...
    """
    if windows is None:
        windows = [3, 6, 12]

    df = df.copy()
    for w in windows:
        df[f"{target_col}_roll_mean_{w}"] = (
            df[target_col].rolling(window=w, min_periods=1).mean()
        )
        df[f"{target_col}_roll_std_{w}"] = (
            df[target_col].rolling(window=w, min_periods=1).std()
        )

    return df


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Percentage Change Features
# ═══════════════════════════════════════════════════════════════════════════════

def add_pct_change_features(
    df: pd.DataFrame, cols: list, periods: list = None
) -> pd.DataFrame:
    """
    Add percentage change features for the given columns.

    Default periods: [1, 3, 12] (month-over-month, quarter, year-over-year).
    Produces columns: {col}_pct1, {col}_pct3, {col}_pct12
    """
    if periods is None:
        periods = [1, 3, 12]

    df = df.copy()
    for col in cols:
        if col in df.columns:
            for p in periods:
                df[f"{col}_pct{p}"] = df[col].pct_change(periods=p)

    return df
