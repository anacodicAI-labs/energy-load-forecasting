"""
Energy Load Forecasting — Training Orchestrator
==================================================
Runs the full 4-stage pipeline:

  PHASE 1 — DATA
      Load and merge FRED + EIA + NOAA into a clean monthly DataFrame.

  PHASE 2 — FEATURE ENGINEERING
      Apply temporal, lag, rolling, and percent-change features.

  PHASE 3 — TRAINING
      Train all models: Ridge, Holt-Winters, SARIMA, LightGBM
      (and optionally LSTM, CNN, GRU on Colab / with TensorFlow).

  PHASE 4 — EVALUATION
      Compute metrics, generate plots, save predictions CSV.

Usage:
    # Classical + LightGBM only (no TensorFlow required):
    python train_model.py --target eia_total_sales --skip-dl

    # Full pipeline with deep learning (requires TensorFlow):
    python train_model.py --target eia_total_sales

    # Fetch fresh data from EIA & NOAA APIs:
    python train_model.py --target eia_total_sales --use-api

    # Quick test with fewer DL epochs:
    python train_model.py --target eia_total_sales --quick
"""

import argparse
import json
import logging
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

class HistoryWrapper:
    """A wrapper for deep learning history dictionaries to mimic keras History."""
    def __init__(self, history_dict):
        self.history = history_dict

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
from data.data_preprocessing import load_raw_data, apply_feature_engineering
from models.classical_models import (
    LinearRegressionModel,
    ExponentialSmoothingModel,
    SARIMAModel,
)
from models.deep_learning_models import (
    LSTMModel,
    CNNModel,
    GRUModel,
    TimeSeriesScaler,
    create_sequences,
)
from models.ml_models import LightGBMModel
from evaluation.evaluate import evaluate_forecast, compare_models
from evaluation.visualize import (
    plot_predictions,
    plot_training_history,
    plot_comparison_bar,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# Data Preparation
# ═══════════════════════════════════════════════════════════════════════════════

def prepare_data(df: pd.DataFrame, target_col: str, lookback: int):
    """
    Split data into train/test and prepare for all model types.

    Returns a dict with all the data variants needed.
    """
    # Drop date and non-numeric columns for features
    feature_cols = [
        c for c in df.columns
        if c not in ["date", target_col]
        and pd.api.types.is_numeric_dtype(df[c])
    ]

    # Drop columns that are entirely NaN
    valid_cols = [c for c in feature_cols if df[c].notna().sum() > 0]

    log.info(
        f"Features: {len(valid_cols)} "
        f"(dropped {len(feature_cols) - len(valid_cols)} all-NaN)"
    )

    X = df[valid_cols].copy()
    y = df[target_col].copy()
    dates = df["date"].copy()

    # Fill remaining NaN with column median
    X = X.fillna(X.median())

    # Chronological train/test split
    split_idx = int(len(df) * config.TRAIN_RATIO)

    data = {
        "X_train": X.iloc[:split_idx],
        "X_test": X.iloc[split_idx:],
        "y_train": y.iloc[:split_idx],
        "y_test": y.iloc[split_idx:],
        "dates_train": dates.iloc[:split_idx],
        "dates_test": dates.iloc[split_idx:],
        "feature_cols": valid_cols,
        "split_idx": split_idx,
        "lookback": lookback,
    }

    log.info(
        f"Train: {split_idx} samples "
        f"({dates.iloc[0]} → {dates.iloc[split_idx-1]})"
    )
    log.info(
        f"Test:  {len(df) - split_idx} samples "
        f"({dates.iloc[split_idx]} → {dates.iloc[-1]})"
    )

    return data


# ═══════════════════════════════════════════════════════════════════════════════
# Training Functions
# ═══════════════════════════════════════════════════════════════════════════════

def train_linear_regression(data: dict, target_col: str) -> dict:
    """Train and evaluate Linear Regression."""
    log.info("\n" + "=" * 60)
    log.info("TRAINING: Linear Regression (Ridge)")
    log.info("=" * 60)

    model = LinearRegressionModel(variant="ridge", alpha=1.0)
    model.fit(data["X_train"], data["y_train"])

    y_pred = model.predict(data["X_test"])
    metrics = evaluate_forecast(
        data["y_test"].values, y_pred, "Linear Regression (Ridge)"
    )

    # Feature importance
    importance = model.get_feature_importance()
    log.info("\nTop 10 Features:")
    for _, row in importance.head(10).iterrows():
        log.info(f"  {row['feature']:40s} | coeff={row['coefficient']:.4f}")

    return {
        "model": model,
        "predictions": y_pred,
        "metrics": metrics,
        "importance": importance,
    }


def train_exponential_smoothing(data: dict, target_col: str) -> dict:
    """Train and evaluate Holt-Winters Exponential Smoothing."""
    log.info("\n" + "=" * 60)
    log.info("TRAINING: Exponential Smoothing (Holt-Winters)")
    log.info("=" * 60)

    test_len = len(data["y_test"])

    model = ExponentialSmoothingModel(
        seasonal_periods=12, trend="add", seasonal="add", damped_trend=True
    )

    try:
        model.fit(data["y_train"])
        y_pred = model.predict(steps=test_len)
        metrics = evaluate_forecast(
            data["y_test"].values, y_pred, "Holt-Winters (Triple ES)"
        )
    except Exception as e:
        log.warning(f"Holt-Winters failed: {e}")
        log.info("Falling back to additive trend, no seasonality...")

        model = ExponentialSmoothingModel(
            seasonal_periods=12, trend="add", seasonal=None, damped_trend=True
        )
        model.fit(data["y_train"])
        y_pred = model.predict(steps=test_len)
        metrics = evaluate_forecast(
            data["y_test"].values, y_pred, "Holt (Double ES)"
        )

    return {"model": model, "predictions": y_pred, "metrics": metrics}


def train_sarima(data: dict, target_col: str, auto: bool = False) -> dict:
    """Train and evaluate SARIMA."""
    log.info("\n" + "=" * 60)
    log.info("TRAINING: SARIMA")
    log.info("=" * 60)

    test_len = len(data["y_test"])

    model = SARIMAModel(
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 12),
        auto_select=auto,
    )

    try:
        model.fit(data["y_train"])
        y_pred = model.predict(steps=test_len)
        metrics = evaluate_forecast(
            data["y_test"].values, y_pred, "SARIMA"
        )
    except Exception as e:
        log.warning(f"SARIMA failed: {e}")
        y_pred = np.full(test_len, data["y_train"].mean())
        metrics = evaluate_forecast(
            data["y_test"].values, y_pred, "SARIMA (fallback=mean)"
        )

    return {"model": model, "predictions": y_pred, "metrics": metrics}


def train_lightgbm(data: dict, target_col: str) -> dict:
    """Train and evaluate LightGBM."""
    log.info("\n" + "=" * 60)
    log.info("TRAINING: LightGBM")
    log.info("=" * 60)

    model = LightGBMModel(
        n_estimators=1000,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=0.1,
        random_state=42
    )

    # Use a small portion of training data for validation to enable early stopping
    # Take last 20% of training data as validation
    n_train = len(data["X_train"])
    val_size = int(0.2 * n_train)

    if val_size > 0:
        X_train = data["X_train"].iloc[:-val_size]
        y_train = data["y_train"].iloc[:-val_size]
        X_valid = data["X_train"].iloc[-val_size:]
        y_valid = data["y_train"].iloc[-val_size:]
    else:
        X_train = data["X_train"]
        y_train = data["y_train"]
        X_valid = None
        y_valid = None

    model.fit(X_train, y_train, X_valid, y_valid, early_stopping_rounds=50, verbose=100)

    y_pred = model.predict(data["X_test"])
    metrics = evaluate_forecast(
        data["y_test"].values, y_pred, "LightGBM"
    )

    # Feature importance
    importance = model.get_feature_importance()
    log.info("\nTop 10 Features:")
    for _, row in importance.head(10).iterrows():
        log.info(f"  {row['feature']:40s} | importance={row['importance']:.0f}")

    return {
        "model": model,
        "predictions": y_pred,
        "metrics": metrics,
        "importance": importance,
    }


def train_deep_model(
    ModelClass, model_name: str, data: dict, target_col: str, dl_config: dict
) -> dict:
    """Generic training function for LSTM/CNN/GRU."""
    log.info("\n" + "=" * 60)
    log.info(f"TRAINING: {model_name}")
    log.info("=" * 60)

    lookback = data["lookback"]

    # Scale data
    scaler = TimeSeriesScaler()
    X_train_sc, y_train_sc = scaler.fit_transform(
        data["X_train"].values, data["y_train"].values
    )
    X_test_sc, y_test_sc = scaler.transform(
        data["X_test"].values, data["y_test"].values
    )

    # Combine for sequence creation
    X_all = np.vstack([X_train_sc, X_test_sc])
    y_all = np.concatenate([y_train_sc, y_test_sc])

    # Create sequences from full data
    X_seq, y_seq = create_sequences(X_all, y_all, lookback)

    # Re-split sequences
    train_seq_len = len(X_train_sc) - lookback
    if train_seq_len <= 0:
        log.warning(
            f"Not enough training data for lookback={lookback}. "
            f"Skipping {model_name}."
        )
        return None

    X_train_seq = X_seq[:train_seq_len]
    y_train_seq = y_seq[:train_seq_len]
    X_test_seq = X_seq[train_seq_len:]
    y_test_seq = y_seq[train_seq_len:]

    if len(X_test_seq) == 0:
        log.warning(f"No test sequences available. Skipping {model_name}.")
        return None

    input_shape = (lookback, X_train_seq.shape[2])

    # Build and train
    model = ModelClass(config=dl_config)
    model.build(input_shape)
    model.fit(X_train_seq, y_train_seq, X_test_seq, y_test_seq)

    # Predict and inverse-scale
    y_pred_scaled = model.predict(X_test_seq)
    y_pred = scaler.inverse_transform_y(y_pred_scaled)
    y_true = scaler.inverse_transform_y(y_test_seq)

    metrics = evaluate_forecast(y_true, y_pred, model_name)

    return {
        "model": model,
        "predictions": y_pred,
        "y_true": y_true,
        "metrics": metrics,
        "history": model.history,
        "scaler": scaler,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Main Training Pipeline
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Energy Load Forecasting — Train All Models"
    )
    parser.add_argument(
        "--target", type=str, default=config.TARGET_VARIABLE,
        help="Target variable to forecast (default: %(default)s)",
    )
    parser.add_argument(
        "--skip-api", action="store_true",
        help="Skip API fetching and only use local cached data",
    )
    parser.add_argument(
        "--quick", action="store_true",
        help="Quick mode: fewer epochs for deep learning",
    )
    parser.add_argument(
        "--skip-dl", action="store_true",
        help="Skip deep learning models (classical only)",
    )
    parser.add_argument(
        "--lookback", type=int, default=config.LOOKBACK_WINDOW,
        help="Lookback window for sequence models (default: %(default)s)",
    )
    parser.add_argument(
        "--phase", type=str, default="all",
        choices=["all", "data", "features", "train", "eval", "1", "2", "3", "4"],
        help="Pipeline phase to run individually (default: all)"
    )
    args = parser.parse_args()

    target_col = args.target
    lookback = args.lookback
    phase = args.phase.lower()
    use_api = not args.skip_api

    # ════════════════════════════════════════════════════════════════════════════
    # PHASE 1 — DATA
    # ════════════════════════════════════════════════════════════════════════════
    run_phase_1 = (phase in ["all", "data", "1"])
    raw_df = None

    if run_phase_1:
        log.info("\n" + "█" * 60)
        log.info("PHASE 1: DATA")
        log.info("  Load & merge FRED + EIA + NOAA into a clean monthly DataFrame")
        log.info("█" * 60)

        raw_df = load_raw_data(use_api=use_api, target_col=target_col)

        if target_col not in raw_df.columns:
            log.error(
                f"Target '{target_col}' not found in dataset. "
                f"Available columns: {sorted(raw_df.columns)}"
            )
            sys.exit(1)

        log.info(
            f"✓ Data loaded: {raw_df.shape[0]} rows × {raw_df.shape[1]} cols "
            f"({raw_df['date'].min().date()} → {raw_df['date'].max().date()})"
        )

        # Save Phase 1 intermediate result
        raw_df_path = config.PROCESSED_DIR / "merged_raw.csv"
        raw_df.to_csv(raw_df_path, index=False)
        log.info(f"Phase 1 output saved to {raw_df_path}")

        if phase in ["data", "1"]:
            log.info("\n✅ Phase 1 complete! Stopping individually as requested.")
            return

    # ════════════════════════════════════════════════════════════════════════════
    # PHASE 2 — FEATURE ENGINEERING
    # ════════════════════════════════════════════════════════════════════════════
    run_phase_2 = (phase in ["all", "features", "2"])
    df = None

    if run_phase_2:
        log.info("\n" + "█" * 60)
        log.info("PHASE 2: FEATURE ENGINEERING")
        log.info("  Temporal · Lag · Rolling · Percent-change features")
        log.info("█" * 60)

        if raw_df is None:
            raw_df_path = config.PROCESSED_DIR / "merged_raw.csv"
            if not raw_df_path.exists():
                log.error(f"Required Phase 1 output not found at {raw_df_path}. Run Phase 1 first.")
                sys.exit(1)
            log.info(f"Loading Phase 1 raw data from {raw_df_path}...")
            raw_df = pd.read_csv(raw_df_path)
            raw_df["date"] = pd.to_datetime(raw_df["date"])

        df = apply_feature_engineering(raw_df, target_col=target_col)

        log.info(
            f"✓ Features ready: {df.shape[0]} rows × {df.shape[1]} cols "
            f"(+{df.shape[1] - raw_df.shape[1]} engineered features)"
        )

        # Save Phase 2 intermediate result
        features_path = config.PROCESSED_DIR / "features.csv"
        df.to_csv(features_path, index=False)
        log.info(f"Phase 2 output saved to {features_path}")

        if phase in ["features", "2"]:
            log.info("\n✅ Phase 2 complete! Stopping individually as requested.")
            return

    # ════════════════════════════════════════════════════════════════════════════
    # PHASE 3 — TRAINING
    # ════════════════════════════════════════════════════════════════════════════
    run_phase_3 = (phase in ["all", "train", "3"])
    data = None
    results = {}
    all_metrics = []

    if run_phase_3:
        log.info("\n" + "█" * 60)
        log.info("PHASE 3: TRAINING")
        log.info("  Ridge · Holt-Winters · SARIMA · LightGBM" +
                 ("" if args.skip_dl else " · LSTM · CNN · GRU"))
        log.info("█" * 60)

        if df is None:
            features_path = config.PROCESSED_DIR / "features.csv"
            if not features_path.exists():
                log.error(f"Required Phase 2 output not found at {features_path}. Run Phase 2 first.")
                sys.exit(1)
            log.info(f"Loading Phase 2 features from {features_path}...")
            df = pd.read_csv(features_path)
            df["date"] = pd.to_datetime(df["date"])

        data = prepare_data(df, target_col, lookback)

        # ── Classical models ──────────────────────────────────────────────────────
        lr_result = train_linear_regression(data, target_col)
        results["Linear Regression (Ridge)"] = lr_result
        all_metrics.append(lr_result["metrics"])

        es_result = train_exponential_smoothing(data, target_col)
        results[es_result["metrics"]["model"]] = es_result
        all_metrics.append(es_result["metrics"])

        sarima_result = train_sarima(data, target_col, auto=False)
        results["SARIMA"] = sarima_result
        all_metrics.append(sarima_result["metrics"])

        # ── Machine learning ──────────────────────────────────────────────────────
        lgb_result = train_lightgbm(data, target_col)
        results["LightGBM"] = lgb_result
        all_metrics.append(lgb_result["metrics"])

        # ── Deep learning (optional) ──────────────────────────────────────────────
        if not args.skip_dl:
            dl_configs = config.DL_CONFIG.copy()
            if args.quick:
                for model_key in dl_configs:
                    dl_configs[model_key]["epochs"] = 20
                    dl_configs[model_key]["patience"] = 5

            lstm_result = train_deep_model(
                LSTMModel, "LSTM", data, target_col, dl_configs["lstm"]
            )
            if lstm_result:
                results["LSTM"] = lstm_result
                all_metrics.append(lstm_result["metrics"])

            cnn_result = train_deep_model(
                CNNModel, "CNN", data, target_col, dl_configs["cnn"]
            )
            if cnn_result:
                results["CNN"] = cnn_result
                all_metrics.append(cnn_result["metrics"])

            gru_result = train_deep_model(
                GRUModel, "GRU", data, target_col, dl_configs["gru"]
            )
            if gru_result:
                results["GRU"] = gru_result
                all_metrics.append(gru_result["metrics"])

        log.info(f"✓ Training complete: {len(results)} model(s) trained")

        # Save Phase 3 output bundle
        # Strip unpickleable components like Keras model instance to allow clean serialization
        pickleable_results = {}
        for name, result in results.items():
            if result is None:
                continue
            p_res = {
                "predictions": result["predictions"],
                "metrics": result["metrics"]
            }
            if "y_true" in result:
                p_res["y_true"] = result["y_true"]
            if "importance" in result:
                p_res["importance"] = result["importance"]
            if "history" in result and result["history"]:
                hist_dict = result["history"].history if hasattr(result["history"], "history") else result["history"]
                p_res["history"] = HistoryWrapper(hist_dict)
            pickleable_results[name] = p_res

        training_bundle = {
            "results": pickleable_results,
            "all_metrics": all_metrics,
            "dates_test": data["dates_test"],
            "y_test": data["y_test"]
        }
        bundle_path = config.PROCESSED_DIR / "training_bundle.pkl"
        with open(bundle_path, "wb") as f:
            pickle.dump(training_bundle, f)
        log.info(f"Phase 3 output saved to {bundle_path}")

        if phase in ["train", "3"]:
            log.info("\n✅ Phase 3 complete! Stopping individually as requested.")
            return

    # ════════════════════════════════════════════════════════════════════════════
    # PHASE 4 — EVALUATION
    # ════════════════════════════════════════════════════════════════════════════
    run_phase_4 = (phase in ["all", "eval", "4"])

    if run_phase_4:
        log.info("\n" + "█" * 60)
        log.info("PHASE 4: EVALUATION")
        log.info("  Metrics · Comparison plots · Predictions CSV")
        log.info("█" * 60)

        # Load from bundle if running Phase 4 standalone, else use in-memory values
        if not results:
            bundle_path = config.PROCESSED_DIR / "training_bundle.pkl"
            if not bundle_path.exists():
                log.error(f"Required Phase 3 output not found at {bundle_path}. Run Phase 3 first.")
                sys.exit(1)
            log.info(f"Loading Phase 3 training results from {bundle_path}...")
            with open(bundle_path, "rb") as f:
                bundle = pickle.load(f)
            results = bundle["results"]
            all_metrics = bundle["all_metrics"]
            dates_test = bundle["dates_test"]
            y_test = bundle["y_test"]
        else:
            dates_test = data["dates_test"]
            y_test = data["y_test"]

        # Compare all models
        compare_models(all_metrics)

        # Save metrics JSON
        metrics_path = config.RESULTS_DIR / "metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(all_metrics, f, indent=2)
        log.info(f"Metrics saved → {metrics_path}")

        # Generate plots
        plot_comparison_bar(all_metrics, config.RESULTS_DIR)
        plot_training_history(results, config.RESULTS_DIR)
        plot_predictions(results, dates_test, target_col, config.RESULTS_DIR)

        # Save predictions CSV
        pred_path = config.RESULTS_DIR / "predictions.csv"
        # Extract date values (ensuring it is cast correctly if series indices are different)
        date_vals = dates_test.values if hasattr(dates_test, "values") else dates_test
        pred_df = pd.DataFrame({"date": date_vals})
        for name, result in results.items():
            if result and "y_true" not in result:
                pred_df[name] = result["predictions"][: len(pred_df)]
        
        # Ensure y_test is values array
        actual_vals = y_test.values if hasattr(y_test, "values") else y_test
        pred_df["actual"] = actual_vals
        pred_df.to_csv(pred_path, index=False)
        log.info(f"Predictions saved → {pred_path}")

        log.info("\n✅ All 4 phases complete! Results in: " + str(config.RESULTS_DIR))


if __name__ == "__main__":
    main()
