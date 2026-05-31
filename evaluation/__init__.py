"""
evaluation/ package
====================
Metrics computation and visualization for model comparison.
"""

from evaluation.evaluate import evaluate_forecast, compare_models
from evaluation.visualize import (
    plot_predictions,
    plot_training_history,
    plot_comparison_bar,
)
