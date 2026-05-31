"""
Energy Load Forecasting — Visualization
=========================================
All plotting functions for model evaluation and comparison.

Outputs are saved to results/ directory.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Predictions Plot — Actual vs Predicted for Each Model
# ═══════════════════════════════════════════════════════════════════════════════

def plot_predictions(
    results: dict,
    dates_test,
    target_col: str,
    save_dir: Path,
) -> None:
    """
    Plot actual vs predicted for all models.

    Parameters
    ----------
    results : dict — {model_name: {"predictions": array, "metrics": dict, ...}}
    dates_test : pd.Series — test dates
    target_col : str — name of target for axis label
    save_dir : Path — directory to save the plot
    """
    save_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(
        len(results), 1, figsize=(14, 4 * len(results)), sharex=True
    )
    if len(results) == 1:
        axes = [axes]

    colors = {
        "Linear Regression (Ridge)": "#3498db",
        "Holt-Winters (Triple ES)": "#e74c3c",
        "Holt (Double ES)": "#e74c3c",
        "SARIMA": "#2ecc71",
        "LSTM": "#9b59b6",
        "CNN": "#f39c12",
        "GRU": "#1abc9c",
    }

    for ax, (name, result) in zip(axes, results.items()):
        if result is None:
            continue

        y_pred = result["predictions"]
        color = colors.get(name, "#95a5a6")

        # For deep learning models, y_true might be different length
        if "y_true" in result:
            y_actual = result["y_true"]
            x_axis = range(len(y_actual))
            ax.plot(x_axis, y_actual, "k-", label="Actual", linewidth=1.5, alpha=0.8)
            ax.plot(x_axis, y_pred, "-", color=color, label=name, linewidth=1.5)
            ax.set_xlabel("Test Index")
        else:
            x_dates = dates_test[: len(y_pred)]
            ax.plot(x_dates, x_dates.index.map(
                lambda i: result.get("y_test_values", [None])[i] if i < len(result.get("y_test_values", [])) else None
            ), "k-", label="Actual", linewidth=1.5, alpha=0.8) if "y_test_values" in result else None
            ax.plot(x_dates, y_pred, "-", color=color, label=name, linewidth=1.5)

        ax.set_title(
            f"{name}  |  MAE={result['metrics']['MAE']:.2f}  "
            f"RMSE={result['metrics']['RMSE']:.2f}  "
            f"R²={result['metrics']['R2']:.4f}",
            fontsize=11,
        )
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.3)

    plt.suptitle(f"Energy Load Forecast — {target_col}", fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_path = save_dir / "model_predictions.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Predictions plot saved to {save_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Training History — Loss Curves for Deep Learning
# ═══════════════════════════════════════════════════════════════════════════════

def plot_training_history(results: dict, save_dir: Path) -> None:
    """
    Plot training loss curves for deep learning models.

    Only plots models that have a 'history' key in results.
    """
    dl_results = {
        k: v for k, v in results.items()
        if v and "history" in v and v["history"]
    }
    if not dl_results:
        return

    fig, axes = plt.subplots(1, len(dl_results), figsize=(7 * len(dl_results), 4))
    if len(dl_results) == 1:
        axes = [axes]

    for ax, (name, result) in zip(axes, dl_results.items()):
        history = result["history"].history
        ax.plot(history["loss"], label="Train Loss", linewidth=1.5)
        if "val_loss" in history:
            ax.plot(history["val_loss"], label="Val Loss", linewidth=1.5)
        ax.set_title(f"{name} — Training Loss", fontsize=12)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE Loss")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = save_dir / "training_history.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Training history plot saved to {save_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Comparison Bar Chart — All Models Side by Side
# ═══════════════════════════════════════════════════════════════════════════════

def plot_comparison_bar(all_metrics: list, save_dir: Path) -> None:
    """
    Horizontal bar chart comparing all models on MAE, RMSE, R².

    Parameters
    ----------
    all_metrics : list of dicts from evaluate_forecast()
    save_dir : Path — directory to save the plot
    """
    save_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(all_metrics)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for ax, metric in zip(axes, ["MAE", "RMSE", "R2"]):
        colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(df)))
        bars = ax.barh(df["model"], df[metric], color=colors)
        ax.set_title(metric, fontsize=13, fontweight="bold")
        ax.set_xlabel(metric)

        # Add value labels
        for bar, val in zip(bars, df[metric]):
            ax.text(
                bar.get_width() + 0.01 * max(df[metric]),
                bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}",
                va="center",
                fontsize=9,
            )

    plt.suptitle(
        "Model Comparison", fontsize=15, fontweight="bold", y=1.02
    )
    plt.tight_layout()
    save_path = save_dir / "model_comparison.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Comparison plot saved to {save_path}")
