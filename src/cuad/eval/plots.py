from __future__ import annotations

import os
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

from cuad.eval.metrics import picp, pinaw

try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    HAS_PLOT_LIBS = True
except ImportError:
    HAS_PLOT_LIBS = False


def reliability_diagram(
    y_true: list[float],
    lo_per_alpha: dict[float, list[float]],
    hi_per_alpha: dict[float, list[float]],
    alphas: list[float],
    save_path: str | Path | None = None,
) -> Any:
    """Plots nominal vs empirical coverage and returns the matplotlib Figure."""
    if not HAS_PLOT_LIBS:
        return None
        
    nominal_covs = [1.0 - a for a in alphas]
    empirical_covs = []
    for a in alphas:
        lo = lo_per_alpha[a]
        hi = hi_per_alpha[a]
        empirical_covs.append(picp(y_true, lo, hi))
        
    # Sort by nominal coverage
    sorted_pairs = sorted(zip(nominal_covs, empirical_covs))
    nominal_covs_s, empirical_covs_s = zip(*sorted_pairs)
        
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    ax.plot(nominal_covs_s, empirical_covs_s, "o-", color="#2c7be5", linewidth=2, label="Empirical Coverage")
    ax.set_xlabel("Nominal Coverage ($1 - \\alpha$)")
    ax.set_ylabel("Empirical Coverage")
    ax.set_title("Prediction Interval Reliability Diagram")
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
    return fig


def sharpness_coverage_curve(
    y_true: list[float],
    lo_per_alpha: dict[float, list[float]],
    hi_per_alpha: dict[float, list[float]],
    alphas: list[float],
    save_path: str | Path | None = None,
) -> Any:
    """Plots sharpness (PINAW) vs nominal coverage."""
    if not HAS_PLOT_LIBS:
        return None
        
    nominal_covs = [1.0 - a for a in alphas]
    widths = [pinaw(y_true, lo_per_alpha[a], hi_per_alpha[a]) for a in alphas]
    
    # Sort by nominal coverage
    sorted_pairs = sorted(zip(nominal_covs, widths))
    nominal_covs_s, widths_s = zip(*sorted_pairs)
    
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(nominal_covs_s, widths_s, "s-", color="#d9534f", linewidth=2, label="Sharpness (PINAW)")
    ax.set_xlabel("Nominal Coverage ($1 - \\alpha$)")
    ax.set_ylabel("Normalized Average Width (PINAW)")
    ax.set_title("Sharpness-Coverage Trade-off Curve")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
    return fig


def agent_disagreement_heatmap(
    outputs: list[dict],
    save_path: str | Path | None = None,
) -> Any:
    """Plots a heatmap of agent prediction deviations from the mean prediction."""
    if not HAS_PLOT_LIBS:
        return None
        
    # outputs: list of dicts containing agent and y_hat keys
    df_dict = {}
    for o in outputs:
        df_dict[o["agent"]] = o["y_hat"]
        
    df = pd.DataFrame(df_dict)
    mean_pred = df.mean(axis=1)
    dev_df = df.sub(mean_pred, axis=0)
    
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.heatmap(dev_df.T, cmap="RdYlBu_r", center=0.0, ax=ax, cbar_kws={"label": "Deviation from Mean (MW)"})
    ax.set_xlabel("Forecast Horizon Hour")
    ax.set_ylabel("Agent")
    ax.set_title("Agent Disagreement Deviation Heatmap")
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_conditional_coverage(
    features: pd.DataFrame,
    y_true: list[float],
    lo: list[float],
    hi: list[float],
    save_path: str | Path | None = None,
) -> Any:
    """Calculates conditional coverage by hour and season, and plots a heatmap."""
    if not HAS_PLOT_LIBS:
        return None
        
    df = features.copy()
    df["y_true"] = y_true
    df["lo"] = lo
    df["hi"] = hi
    df["covered"] = (df["y_true"] >= df["lo"]) & (df["y_true"] <= df["hi"])
    
    def get_season(month):
        if month in [12, 1, 2]:
            return "Winter"
        elif month in [3, 4, 5]:
            return "Spring"
        elif month in [6, 7, 8]:
            return "Summer"
        else:
            return "Fall"
            
    df["season"] = df["month"].apply(get_season)
    
    # Construct the pivot table
    pivot_df = df.pivot_table(index="hour", columns="season", values="covered", aggfunc="mean")
    # Ensure correct columns order if present
    seasons_order = [s for s in ["Winter", "Spring", "Summer", "Fall"] if s in pivot_df.columns]
    pivot_df = pivot_df[seasons_order]
    
    fig, ax = plt.subplots(figsize=(8, 8))
    sns.heatmap(pivot_df, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0.7, vmax=1.0, ax=ax,
                cbar_kws={"label": "Empirical Coverage (target=0.90)"})
    ax.set_title("Conditional Coverage Heatmap (Hour of Day vs Season)")
    ax.set_xlabel("Season")
    ax.set_ylabel("Hour of Day")
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
    return fig
