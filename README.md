## 1. One-Time Setup (venv + dependencies)

```bash
# Create virtual environment
python3 -m venv .venv

# Activate it
source .venv/bin/activate

# Install dependencies
pip install pandas numpy matplotlib scikit-learn statsmodels requests python-dotenv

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
Create a `.env` file in the root directory and add your keys:
```env
EIA_API_KEY="your-eia-key-here"
NOAA_TOKEN="your-noaa-token-here"
```

Then run — it will auto-fetch and cache:
```bash
python -m data.data_loader
```

After the first run, data is cached in:
- `data/processed/eia_cached.csv`
- `data/processed/noaa_cached.csv`

Subsequent runs load from cache instantly. **Delete these files to force re-fetch.**

---

## 3. Running Model Training

After data is loaded, you can run the model training orchestrator (`train_model.py`). This script will automatically combine data from FRED, EIA, and NOAA, run feature engineering, train multiple models, and evaluate them.

**Full pipeline including deep learning (~5-10 min):**
```bash
python train_model.py --target eia_total_sales
```
*(Note: requires `tensorflow` to be installed.)*

**Classical + LightGBM only (Fast, ~1 min):**
```bash
python train_model.py --target eia_total_sales --skip-dl
```

**Quick test with fewer deep learning epochs:**
```bash
python train_model.py --target eia_total_sales --quick
```

### Outputs
After training, all results are saved in the `results/` directory:
- `metrics.json` — Evaluation metrics (MAE, RMSE, MAPE, R²) for all models
- `model_comparison.png` — Horizontal bar chart comparing all models
- `model_predictions.png` — Actual vs. Predicted plots for the test set
- `training_history.png` — Loss curves for deep learning models
- `predictions.csv` — Raw prediction data
