# Running the Data Pipeline — Standalone Guide

> All commands tested and verified ✅

---

## 1. One-Time Setup (venv + dependencies)

```bash
# Create virtual environment
python3 -m venv .venv

# Activate it
source .venv/bin/activate

# Install dependencies
pip install pandas numpy matplotlib scikit-learn statsmodels requests

# (Optional) For deep learning models later:
# pip install tensorflow
```


## 2. Running `data_loader.py` Independently

**What it does:** Loads all 3 raw data sources (FRED, EIA, NOAA) and prints summaries.

```bash
# Run it
python -m data.data_loader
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
