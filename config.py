"""
Energy Load Forecasting — Configuration
========================================
Central config for paths, API keys, hyperparameters, and feature definitions.
"""

import os
from pathlib import Path

# Load environment variables from .env if python-dotenv is installed
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ─── Project Paths ────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent

# Data paths
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
FRED_DIR = RAW_DIR / "fred-data"

# Output paths
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "saved_models"

# Create output directories
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# ─── API Keys (set via environment variables for security) ────────────────────
# Usage:  export EIA_API_KEY="your-key-here"
#         export NOAA_TOKEN="your-token-here"
EIA_API_KEY = os.environ.get("EIA_API_KEY", "")
NOAA_TOKEN = os.environ.get("NOAA_TOKEN", "")

# ─── EIA API Configuration ───────────────────────────────────────────────────
EIA_BASE_URL = "https://api.eia.gov/v2/electricity/retail-sales/data/"
EIA_START_DATE = "2015-01"
EIA_END_DATE = "2024-12"
EIA_FREQUENCY = "monthly"
# Sectors to pull (excluding 'ALL' to avoid double-counting)
EIA_SECTORS = ["RES", "COM", "IND"]
# States to focus on (None = all states; set to list for subset)
EIA_STATES = None
# Data columns to request
EIA_DATA_COLS = ["revenue", "sales", "price", "customers"]

# ─── NOAA API Configuration ──────────────────────────────────────────────────
NOAA_BASE_URL = "https://www.ncei.noaa.gov/cdo-web/api/v2/data"
NOAA_DATASET_ID = "GHCND"
# USW00014739 = Boston Logan Airport — change to your target region
NOAA_STATION_ID = "GHCND:USW00014739"
NOAA_START_DATE = "2015-01-01"
NOAA_END_DATE = "2024-12-31"
# Key weather variables for energy demand
NOAA_DATATYPES = [
    "TAVG",  # Average temperature
    "TMAX",  # Max temperature
    "TMIN",  # Min temperature
    "PRCP",  # Precipitation
    "AWND",  # Average wind speed
    "RHAV",  # Average relative humidity
    "SNOW",  # Snowfall
]

# ─── FRED Data Files ─────────────────────────────────────────────────────────
# Mapping: short name → filename
FRED_FILES = {
    "nonfarm_employees":      "All Employees, Total Nonfarm.json",
    "cap_util_mfg":           "Capacity Utilization_ Manufacturing.json",
    "cap_util_total":         "Capacity Utilization_ Total Index.json",
    "cpi_energy":             "Consumer Price Index for All Urban Consumers_ Energy in U.S. City Average.json",
    "crude_oil_wti":          "Crude Oil Prices_ West Texas Intermediate (WTI) - Cushing, Oklahoma.json",
    "employment_level":       "Employment Level.json",
    "real_gdp":               "FRED_Real Gross Domestic Product.json",
    "gdpnow":                 "GDPNow.json",
    "nat_gas_price":          "Henry Hub Natural Gas Spot Price.json",
    "industrial_production":  "Industrial Production_ Total Index.json",
    "nat_gas_consumption":    "Natural Gas Consumption.json",
    "housing_starts":         "New Privately-Owned Housing Units Started_ Total Units.json",
    "population":             "Population Level.json",
    "ppi_electric":           "Producer Price Index by Commodity_ Fuels and Related Products and Power_ Electric Power.json",
    "real_pce":               "Real Personal Consumption Expenditures.json",
    "construction_spending":  "Total Construction Spending_ Total Construction in the United States.json",
    "unemployment_rate":      "Unemployment Rate.json",
}

# ─── Modeling Configuration ──────────────────────────────────────────────────
# Target variable — which FRED series or EIA column to forecast
# Options: "nat_gas_consumption", "industrial_production", "eia_total_sales"
TARGET_VARIABLE = "eia_total_sales"

# Train/Test split
TRAIN_RATIO = 0.8

# Sequence length for deep learning models (months of lookback)
LOOKBACK_WINDOW = 12

# Random seed for reproducibility
RANDOM_SEED = 42

# ─── Deep Learning Hyperparameters ───────────────────────────────────────────
DL_CONFIG = {
    "lstm": {
        "units_1": 128,
        "units_2": 64,
        "dropout": 0.2,
        "epochs": 100,
        "batch_size": 16,
        "learning_rate": 0.001,
        "patience": 15,  # early stopping
    },
    "cnn": {
        "filters_1": 64,
        "filters_2": 32,
        "kernel_size": 3,
        "pool_size": 2,
        "dropout": 0.2,
        "epochs": 100,
        "batch_size": 16,
        "learning_rate": 0.001,
        "patience": 15,
    },
    "gru": {
        "units_1": 128,
        "units_2": 64,
        "dropout": 0.2,
        "epochs": 100,
        "batch_size": 16,
        "learning_rate": 0.001,
        "patience": 15,
    },
}
