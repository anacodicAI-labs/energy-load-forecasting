"""
Energy Load Forecasting — Evaluation Metrics
==============================================
Computes MAE, RMSE, MAPE, R² for forecast evaluation.
"""

import logging

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def evaluate_forecast(y_true, y_pred, model_name: str = "Model") -> dict:
    """
    Compute standard forecasting metrics.

    Parameters
    ----------
    y_true : array-like — actual values
    y_pred : array-like — predicted values
    model_name : str — name for logging

    Returns
    -------
    dict with keys: model, MAE, RMSE, MAPE, R2
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    # MAPE — guard against zero values
    mask = y_true != 0
    if mask.sum() > 0:
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    else:
        mape = np.nan

    metrics = {
        "model": model_name,
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "MAPE": round(mape, 2),
        "R2": round(r2, 4),
    }

    log.info(
        f"[{model_name}] MAE={mae:.4f} | RMSE={rmse:.4f} | "
        f"MAPE={mape:.2f}% | R²={r2:.4f}"
    )

    return metrics


def compare_models(all_metrics: list) -> pd.DataFrame:
    """
    Create a comparison DataFrame sorted by RMSE (best first).

    Parameters
    ----------
    all_metrics : list of dicts from evaluate_forecast()

    Returns
    -------
    pd.DataFrame sorted by RMSE ascending
    """
    df = pd.DataFrame(all_metrics).sort_values("RMSE")

    print("\n" + "=" * 70)
    print(f"{'MODEL COMPARISON':^70}")
    print("=" * 70)
    print(df.to_string(index=False))
    print("=" * 70)

    best = df.iloc[0]
    print(f"\n🏆 Best Model (lowest RMSE): {best['model']}")
    print(f"   RMSE = {best['RMSE']:.4f}")
    print(f"   R²   = {best['R2']:.4f}")

    return df
