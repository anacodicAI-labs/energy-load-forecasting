# ⚡ Energy Load Forecasting System

An end-to-end framework for forecasting energy load and consumption, designed to run seamlessly on both local environments (CPU-friendly classical & ML models) and Google Colab (GPU-accelerated Deep Learning sequence models).

This system aggregates data from multiple sources (**FRED, EIA, NOAA**), computes robust temporal, lag, and rolling features, and evaluates a suite of 7 models ranging from classical time-series to advanced deep learning networks.

---

## 🏗️ 4-Phase Pipeline Architecture

The forecasting orchestrator (`train_model.py`) runs in four clearly defined, logged stages:

```mermaid
graph TD
    A["Raw Source Data (FRED, EIA, NOAA)"] -->|Phase 1: DATA| B["Merged Raw DataFrame (merged_raw.csv)"]
    B -->|Phase 2: FEATURE ENGINEERING| C["Feature-Engineered DataFrame (features.csv)"]
    C -->|Phase 3: TRAINING| D["Model Suite (Ridge, Holt-Winters, SARIMA, LightGBM, LSTM, CNN, GRU)"]
    D -->|Phase 4: EVALUATION| E["Outputs and Visualizations (metrics.json, predictions.csv, plots)"]
```

### 1. PHASE 1  DATA (`load_raw_data`)
*   Loads source datasets from FRED, EIA, and NOAA.
*   Validates and cleans the specified target variable.
*   Merges data chronologically into a monthly DataFrame.
*   Saves the intermediate output to `data/processed/merged_raw.csv`.

### 2. PHASE 2  FEATURE ENGINEERING (`apply_feature_engineering`)
*   Generates temporal features (month, quarter, season).
*   Computes chronological lag features, rolling statistics (means, standard deviations), and percentage changes.
*   Handles extreme values, fills missing indicators, and saves the engineered dataset to `data/processed/features.csv`.

### 3. PHASE 3  TRAINING (`prepare_data` & train helpers)
*   Splits the data chronologically into train and test sets (default split ratio is configured in `config.py`).
*   Trains up to 7 distinct forecasting models:
    *   **Classical Time-Series / Linear Models:** Ridge Regression, Holt-Winters Exponential Smoothing, SARIMA.
    *   **Machine Learning:** LightGBM (with early stopping).
    *   **Deep Learning:** LSTM, 1D-CNN, GRU (using TensorFlow/Keras).

### 4. PHASE 4  EVALUATION & VISUALIZATION (`compare_models` & visualize helpers)
*   Evaluates forecast predictions using MAE, RMSE, MAPE, and R².
*   Saves final predictions to `results/predictions.csv` and comparative performance metrics to `results/metrics.json`.
*   Generates plots for predictions, loss training history (for deep learning), and a metrics comparison bar chart.

---

## 🛠️ Setup & Installation

### 1. Local Environment Setup
Create a virtual environment and install standard dependencies (TensorFlow is omitted locally to avoid dependency conflicts):

```bash
# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install core packages
pip install -r requirements.txt
```

*(Note: If you wish to run deep learning models locally, you can install TensorFlow manually via `pip install tensorflow`)*

### 2. Configure API Keys (Optional)
By default, the pipeline queries the live EIA and NOAA APIs to check for fresh data. If a local cache is present, the script compares the API response with the cached version and updates/caches the data only if changes are detected.

Set your keys in a `.env` file in the root of the project:

```env
EIA_API_KEY="your-eia-key-here"
NOAA_TOKEN="your-noaa-token-here"
```

*(Note: If API keys are not provided or the request fails, the script will print a warning and fall back to loading from the local cached CSV files automatically).*

### 3. Pipeline Phases Execution Guide
The main script `train_model.py` automatically coordinates the execution of all 4 pipeline phases sequentially:

1. **PHASE 1: DATA**
   * **What it does**: Queries/loads raw FRED, EIA, and NOAA source files and merges them.
   * **Output**: Saves the raw merged DataFrame to `data/processed/merged_raw.csv`.
2. **PHASE 2: FEATURE ENGINEERING**
   * **What it does**: Computes chronological lag features, rolling statistics, and temporal encodings.
   * **Output**: Saves the fully feature-engineered DataFrame to `data/processed/features.csv`.
3. **PHASE 3: TRAINING**
   * **What it does**: Splits data into train/test sets and fits all selected forecasting models.
   * **Output**: Trains classical, ML (LightGBM), and deep learning sequence models (LSTM, CNN, GRU).
4. **PHASE 4: EVALUATION**
   * **What it does**: Computes prediction metrics (MAE, RMSE, R²) and plots validation curves.
   * **Output**: Saves metrics to `results/metrics.json` and prediction CSVs/plots to `results/`.

---

## 🚀 Running the Pipeline

### Option A: Local Run (Classical & LightGBM only)
To execute all 4 phases sequentially on your local machine (skipping deep learning models to avoid local TensorFlow dependency issues):
```bash
python train_model.py --target eia_total_sales --skip-dl
```

### Option B: Cloud Run (Full Pipeline with Deep Learning)
For GPU-accelerated neural networks (LSTM, CNN, GRU), run the pipeline on Google Colab:
1. Open the [colab_notebook.ipynb] notebook in Colab.
2. Clone the repository or upload your zipped project folder.
3. Run the setup and verify cells to check datasets.
4. Execute the training cell to run all 7 models.
5. Download the packaged `results/` archive directly from the browser.

### Option C: Standalone Phase Runs
You can run each phase of the pipeline individually. Standalone phases load the intermediate data generated by the previous phase from disk:

```bash
# Phase 1 only: Fetch/load raw data and save merged output
python train_model.py --phase data --target eia_total_sales

# Phase 2 only: Load merged raw data and generate features
python train_model.py --phase features --target eia_total_sales

# Phase 3 only: Load features and train models (skipping deep learning locally)
python train_model.py --phase train --target eia_total_sales --skip-dl

# Phase 4 only: Load trained predictions and generate evaluation metrics/plots
python train_model.py --phase eval --target eia_total_sales
```

### Command-Line Arguments
Configure the orchestrator via the following command line options:

| Argument | Description | Default |
| :--- | :--- | :--- |
| `--target` | Target variable to forecast (e.g., `eia_total_sales`, `nat_gas_consumption`) | `eia_total_sales` (from `config.py`) |
| `--phase` | Specify a standalone phase to run individually (`all`, `data` or `1`, `features` or `2`, `train` or `3`, `eval` or `4`) | `all` |
| `--skip-api` | Skip live API queries and read directly from local cached files | `False` |
| `--skip-dl` | Skip training deep learning sequence models (LSTM, CNN, GRU) | `False` |
| `--quick` | Run deep learning training with fewer epochs (20 epochs) for speed testing | `False` |
| `--lookback` | Number of historical months (lag steps) to use for sequence models | `12` |

---

## 📊 Outputs & Results

After execution, all outcomes are compiled into the `results/` folder:
*   **`metrics.json`**: Evaluation metrics for all models sorted by performance (lowest RMSE).
*   **`predictions.csv`**: Contains chronological columns for `date`, `actual` target values, and predictions for each trained model.
*   **`model_comparison.png`**: Multi-panel bar chart comparing models side-by-side across MAE, RMSE, and R².
*   **`model_predictions.png`**: Visual comparison showing actual target values vs. each model's prediction curves.
*   **`training_history.png`**: Training and validation loss curves (MSE) over epochs for LSTM, CNN, and GRU models.
