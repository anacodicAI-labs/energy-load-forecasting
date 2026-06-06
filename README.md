# ⚡ Energy Load Forecasting

A comprehensive end-to-end framework for forecasting energy load and consumption. This project integrates multiple data sources (FRED, EIA, NOAA), implements robust temporal, lag, and rolling features, and evaluates models ranging from classical time-series to deep learning sequence models.



## 🛠️ Installation & Setup

### 1. Local Environment Setup

Create a virtual environment and install the required dependencies:

```bash
# Create virtual environment
python3 -m venv .venv

# Activate the virtual environment
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

*(Note: TensorFlow is omitted from the default local environment requirements to prevent local installation issues. If you wish to run deep learning models locally, you can install TensorFlow via `pip install tensorflow`).*

### 2. Configure API Keys (Optional)

Create a `.env` file in the root of the project:

```env
EIA_API_KEY="your-eia-key-here"
NOAA_TOKEN="your-noaa-token-here"
```

If these keys are provided, running the data pipeline with `--use-api` will fetch fresh 10-year historical data and cache it locally.

---

## 🚀 Running the Pipeline

### Option A: Local Run (Classical & LightGBM)
If TensorFlow is not installed locally, or to get fast results (~1 min), skip the deep learning models:

```bash
python train_model.py --target eia_total_sales --skip-dl
```

### Option B: Cloud Run (Full Pipeline with Deep Learning)
For training deep learning models (LSTM, CNN, GRU) with GPU acceleration, use Google Colab:

1. Open **[colab_notebook.ipynb]in Colab.
2. Clone the repository or upload your zipped project folder.
3. Run the notebook cells to train all 7 models.
4. Download the compiled `results/` archive automatically.

### Command-Line Arguments for `train_model.py`

| Argument | Description | Default |
| :--- | :--- | :--- |
| `--target` | Target column to forecast (e.g., `eia_total_sales`, `nat_gas_consumption`) | *Required* |
| `--use-api` | Force pipeline to fetch fresh data from EIA and NOAA APIs | `False` |
| `--skip-dl` | Skip training LSTM, CNN, and GRU models | `False` |
| `--quick` | Run deep learning models with fewer epochs for speed testing | `False` |
| `--lookback` | Number of historical months/steps to use for sequence models | `12` |

---

## 📊 Outputs & Results

All training outputs are compiled into the `results/` folder:
- **`metrics.json`**: Evaluation metrics (MAE, RMSE, MAPE, R²) sorted by performance.
- **`predictions.csv`**: Actual values and model-by-model forecasts.
- **`model_comparison.png`**: Visual comparison of model performance.
- **`model_predictions.png`**: Actual vs. Predicted curves for test set validation.
- **`training_history.png`**: Neural network loss and validation loss curves.
