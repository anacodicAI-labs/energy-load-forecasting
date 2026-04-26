# Running the Data Pipeline — Standalone Guide

> All commands tested and verified ✅

---

## 1. One-Time Setup (venv + dependencies)

```bash
# Navigate to the project root
cd "/Users/kavachshah/Downloads/degrees/PROJ__NLP/untitled folder 6/energy-ra/current"

# Create virtual environment
python3 -m venv .venv

# Activate it
source .venv/bin/activate

# Install dependencies
pip install pandas numpy matplotlib scikit-learn statsmodels requests

# (Optional) For deep learning models later:
# pip install tensorflow
```

> [!IMPORTANT]
> Every time you open a new terminal, you must re-activate the venv:
> ```bash
> source .venv/bin/activate
> ```
> You'll see `(.venv)` in your prompt when it's active.

---

## 2. Running `data_loader.py` Independently

**What it does:** Loads all 3 raw data sources (FRED, EIA, NOAA) and prints summaries.

```bash
# Make sure you're in the project root with venv active
cd "/Users/kavachshah/Downloads/degrees/PROJ__NLP/untitled folder 6/energy-ra/current"
source .venv/bin/activate

# Run it
python -m data.data_loader
```

**Expected output:**
```
=== FRED Data Sample ===
  → 17 series loaded, 951 rows × 18 columns
  → Date range: 1947 → 2026

=== EIA Local Sample ===
  → 4,464 rows, 12 monthly periods (2023 only)

=== NOAA Local Sample ===
  → 1,000 rows, 57 days (Jan–Feb 2022)
```

### With API Keys (fetch 10 years of data):
```bash
# Set your keys first
export EIA_API_KEY="your-eia-key-here"
export NOAA_TOKEN="your-noaa-token-here"

# Then run — it will auto-fetch and cache
python -m data.data_loader
```

After the first run, data is cached in:
- `data/processed/eia_cached.csv`
- `data/processed/noaa_cached.csv`

Subsequent runs load from cache instantly. **Delete these files to force re-fetch.**

---

## 3. Running `data_preprocessing.py` Independently

**What it does:** Loads ALL data → merges → engineers features → saves final dataset.

```bash
cd "/Users/kavachshah/Downloads/degrees/PROJ__NLP/untitled folder 6/energy-ra/current"
source .venv/bin/activate

# Run with local data (no API keys needed)
python -m data.data_preprocessing
```

**Expected output:**
```
FINAL DATASET
============================================================
Shape: (315, 83)
Date range: 2000-01-01 → 2026-03-01
Features: 82
Target: nat_gas_consumption
============================================================
Saved merged dataset to data/processed/merged_dataset.csv
```

### With API Keys (full 10-year dataset):
```bash
export EIA_API_KEY="your-eia-key-here"
export NOAA_TOKEN="your-noaa-token-here"

# Edit the __main__ block target or run:
python -c "
import sys; sys.path.insert(0, '.')
from data.data_preprocessing import build_dataset
df = build_dataset(use_api=True, target_col='eia_total_sales')
print(df.shape)
"
```

---

## 4. What Gets Produced

| Command | Output File | Contents |
|---|---|---|
| `python -m data.data_loader` | (prints to console) | Raw data summaries |
| `python -m data.data_loader` (with API keys) | `data/processed/eia_cached.csv` | Cached EIA API data |
| `python -m data.data_loader` (with API keys) | `data/processed/noaa_cached.csv` | Cached NOAA API data |
| `python -m data.data_preprocessing` | `data/processed/merged_dataset.csv` | Final 83-column dataset |

---

## 5. Running Individual Functions (Python REPL)

```bash
cd "/Users/kavachshah/Downloads/degrees/PROJ__NLP/untitled folder 6/energy-ra/current"
source .venv/bin/activate
python
```

```python
# Load just FRED data
from data.data_loader import load_all_fred
fred = load_all_fred()
print(fred.columns.tolist())   # 17 economic indicators
print(fred.shape)               # (951, 18)

# Load just one FRED series
from data.data_loader import load_fred_series
gdp = load_fred_series("real_gdp")
print(gdp.tail())

# Load & process local EIA
from data.data_loader import load_eia_local
from data.data_preprocessing import process_eia
eia_raw = load_eia_local()
eia = process_eia(eia_raw)
print(eia.head())

# Load & process local NOAA
from data.data_loader import load_noaa_local
from data.data_preprocessing import process_noaa
noaa_raw = load_noaa_local()
weather = process_noaa(noaa_raw)
print(weather.columns.tolist())  # weather_tavg, weather_hdd, etc.
```

---

## 6. Quick Reference

```bash
# ── Always start with ──
cd "/Users/kavachshah/Downloads/degrees/PROJ__NLP/untitled folder 6/energy-ra/current"
source .venv/bin/activate

# ── Data files only ──
python -m data.data_loader           # Load & print summaries

# ── Full merge + features ──
python -m data.data_preprocessing    # Build 83-col dataset

# ── Feature engineering only ──
python -c "
from features.feature_engineering import *
import pandas as pd
df = pd.read_csv('data/processed/merged_dataset.csv', parse_dates=['date'])
print('Loaded:', df.shape)
"

# ── Full training pipeline ──
python train_model.py --target nat_gas_consumption --skip-dl    # Classical only
python train_model.py --target nat_gas_consumption --quick      # All models, fast
python train_model.py --target eia_total_sales --use-api        # With API data
```

> [!NOTE]
> **Why `python -m data.data_loader` instead of `python data/data_loader.py`?**
> Using `-m` runs as a module, which correctly resolves package imports (`from data.xxx import ...`, `from features.xxx import ...`). Running the file directly would fail on cross-package imports.
