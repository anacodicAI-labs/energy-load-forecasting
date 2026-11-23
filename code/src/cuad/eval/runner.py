from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

from cuad.agents.base import FEATURE_COLS
from cuad.agents.registry import EXOGENOUS_FEATURE_AGENTS
from cuad.config.settings import get_settings
from cuad.eval.forecast_store import generate_forecasts, hardware_summary, load_forecasts
from cuad.eval.metrics import (
    SUMMARY_METRICS,
    block_bootstrap_origins,
    energy_score,
    hourly_scores,
    metric_cis,
    picp,
    pinaw,
    pinball,
    point_metrics,
    sharpness,
    winkler,
)
from cuad.eval.results import write_results
from cuad.eval.store_eval import evaluate_store

__all__ = ["evaluate", "score_row", "run_evaluation", "run_benchmark", "hardware_summary", "forecasts_dir"]

# Which single agent each legacy per-method name runs (adjusted-R^2 predictor count).
_METHOD_AGENT: dict[str, str] = {
    "lightgbm_only": "lightgbm",
    "quantile": "quantile",
    "sarima": "sarima",
    "ets": "ets",
    "prophet": "prophet",
    "nbeats": "nbeats",
}

# Methods that run the whole configured panel rather than one agent.
_ENSEMBLE_METHODS = frozenset({"cuad", "cuad_pooled", "cuad_aci", "constant_width"})


def forecasts_dir(settings=None) -> Path:
    """Where the forecast stores live: results/forecasts/h<H>.parquet (+ .meta.json)."""
    return (settings or get_settings()).results_dir / "forecasts"


def _n_predictors(method: str, features: pd.DataFrame) -> int:
    """Exogenous predictor count (p) for this method's adjusted R^2.

    Counts the FEATURE_COLS actually present in the feature table when the
    method consumes them, and 0 when it is univariate. For the ensemble methods
    this is the UNION over panel members: if any member fits on the exogenous
    columns the ensemble's forecast depends on all of them, so the union is the
    honest count. See eval.metrics.adjusted_r2 for what p does and does not mean.
    """
    present = sum(1 for c in FEATURE_COLS if c in features.columns)
    if present == 0:
        return 0  # nothing exogenous to consume, whatever the method is
    if method in _ENSEMBLE_METHODS:
        panel = get_settings().panel_names()
        return present if any(a in EXOGENOUS_FEATURE_AGENTS for a in panel) else 0
    agent = _METHOD_AGENT.get(method)
    return present if agent in EXOGENOUS_FEATURE_AGENTS else 0


def score_row(
    method: str,
    horizon: int,
    raw: dict,
    *,
    n_predictors: int,
    dataset: str = "iso_ne",
    alpha: float = 0.1,
    seed: int = 42,
    boot_idx=None,
    bootstrap_block: int = 1,
    n_bootstrap: int = 1_000,
) -> dict:
    """One benchmark row from {"y_true", "point"[, "lo", "hi"]}: point and interval metrics.

    Every summary metric gets a 95 % bootstrap CI (``<metric>_CI_lower`` /
    ``_CI_upper``) from resampled forecast origins. Pass the same ``boot_idx``
    (``metrics.block_bootstrap_origins``) to every row of a table so all
    methods are resampled on the same days; otherwise it is drawn from
    ``bootstrap_block`` / ``n_bootstrap`` / ``seed``.
    """
    y_true = raw["y_true"]
    y_hat = raw["point"]
    row: dict = {
        "method": method,
        "horizon": horizon,
        "dataset": dataset,
        **point_metrics(y_true, y_hat, n_features=n_predictors),
        "n_predictors": n_predictors,
    }
    # R2 / Adj_R2 are NaN when undefined (constant truth, or too few samples for
    # the predictor count). Null them so the results JSON stays strict-parseable
    # and the renderers show "-" like every other unavailable metric.
    for key in ("R2", "Adj_R2"):
        value = row.get(key)
        if isinstance(value, float) and not math.isfinite(value):
            row[key] = None
    has_interval = "lo" in raw and "hi" in raw
    if boot_idx is None:
        boot_idx = block_bootstrap_origins(
            len(y_true) // horizon, block=bootstrap_block, n_bootstrap=n_bootstrap, seed=seed
        )
    cis = metric_cis(
        hourly_scores(y_true, y_hat, raw.get("lo"), raw.get("hi"), alpha=alpha), horizon=horizon, idx=boot_idx
    )
    for metric in SUMMARY_METRICS:
        row[f"{metric}_CI_lower"], row[f"{metric}_CI_upper"] = cis.get(metric, (None, None))

    if has_interval:
        lo, hi = raw["lo"], raw["hi"]
        row["PICP"] = picp(y_true, lo, hi)
        row["PINAW"] = pinaw(y_true, lo, hi)
        row["Width_MW"] = sharpness(lo, hi)  # mean hi - lo, in MW
        row["Winkler"] = winkler(y_true, lo, hi, alpha=alpha)
        # Pinball loss of the two endpoints as the alpha/2 and 1 - alpha/2
        # quantiles, averaged (MW); the multi-quantile literature's score.
        row["Pinball"] = (pinball(y_true, lo, tau=alpha / 2) + pinball(y_true, hi, tau=1 - alpha / 2)) / 2
        row["Energy_Score"] = energy_score(y_true, lo, hi)
    else:
        for key in ("PICP", "PINAW", "Width_MW", "Winkler", "Pinball", "Energy_Score"):
            row[key] = None
    return row


def evaluate(
    method: str,
    horizon: int = 24,
    dataset: str = "iso_ne",
    *,
    raw: dict | None = None,
) -> dict:
    """Score one method through the per-method path (``eval.baselines.run_baseline``).

    The benchmark itself goes through the forecast store (``run_evaluation``);
    this stays for notebooks and one-off checks.
    """
    from cuad.eval.baselines import run_baseline

    s = get_settings()
    if not s.features_path.is_file():
        from cuad.data.feature_builder import build_dataset
        build_dataset(s)
    features = pd.read_parquet(s.features_path)
    if raw is None:
        raw = run_baseline(method, features, horizon)
    spacing = 24 if s.origin_hour() is not None else s.eval_roll_step
    return score_row(
        method, horizon, raw,
        n_predictors=_n_predictors(method, features), dataset=dataset, alpha=s.alpha, seed=s.seed,
        bootstrap_block=s.bootstrap_block_origins(spacing), n_bootstrap=s.eval_bootstrap_n,
    )


def run_evaluation(*, write_table: bool = True, from_store: bool = False) -> dict:
    """The benchmark: for each horizon, build (or read) the forecast store, then score it.

    ``from_store=False`` (default) trains the panel once per horizon, writes
    ``results/forecasts/h<H>.parquet`` and its ``.meta.json``, then evaluates.
    ``from_store=True`` only evaluates existing stores: no data, no training,
    so it can re-score SCC output anywhere.
    """
    s = get_settings()
    out_dir = forecasts_dir(s)
    features = None
    if not from_store:
        if not s.features_path.is_file():
            from cuad.data.feature_builder import build_dataset
            build_dataset(s)
        features = pd.read_parquet(s.features_path)

    all_rows: list[dict] = []
    cuad_details: dict[str, dict] = {}
    hardware = None
    for h in s.eval_horizon_list():
        if from_store:
            store, meta = load_forecasts(out_dir, h)
        else:
            store, meta = generate_forecasts(features, h, settings=s, save_dir=out_dir)
        rows, details = evaluate_store(store, meta, s)
        all_rows.extend(rows)
        cuad_details[str(h)] = details
        hardware = meta.get("hardware")
        for name, reason in details["baseline_errors"].items():
            print(f"Error evaluating {name} at horizon {h}: {reason}")

    payload = {
        "dataset": s.data_region,
        "rows": all_rows,
        "cuad_details": cuad_details,
        "hardware": hardware,  # where the forecasts were made
    }
    out = s.results_dir / "cuad_metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if write_table:
        write_results(all_rows)
    return payload


def run_benchmark() -> Path:
    run_evaluation(write_table=True)
    return get_settings().results_dir / "RESULTS.md"
