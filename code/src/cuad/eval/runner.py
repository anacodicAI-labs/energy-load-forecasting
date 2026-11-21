from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

from cuad.agents.base import FEATURE_COLS
from cuad.agents.registry import EXOGENOUS_FEATURE_AGENTS
from cuad.config.settings import get_settings
from cuad.eval.baselines import run_baseline, train_eval_panel
from cuad.eval.metrics import bootstrap_ci, mape
from cuad.eval.metrics import point_metrics, winkler, picp, pinaw, energy_score, dm_test
from cuad.eval.results import write_results

BASELINES = ("seasonal_naive", "sarima", "quantile", "lightgbm_only", "ets", "prophet", "nbeats", "constant_width", "cuad")

# Which single agent each non-ensemble benchmark method runs, so the adjusted-R^2
# predictor count can be looked up in EXOGENOUS_FEATURE_AGENTS. Methods absent
# here are either ensembles (handled in _n_predictors) or univariate.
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

# Rows that share CUAD's point forecast (only the interval differs): no DM test.
_CUAD_VARIANTS = ("cuad", "cuad_pooled", "cuad_aci")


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


def evaluate(
    method: str,
    horizon: int = 24,
    dataset: str = "iso_ne",
    *,
    raw: dict | None = None,
) -> dict:
    s = get_settings()
    if not s.features_path.is_file():
        from cuad.data.feature_builder import build_dataset
        build_dataset(s)
    features = pd.read_parquet(s.features_path)

    if raw is None:
        raw = run_baseline(method, features, horizon)
    y_true = raw["y_true"]
    y_hat = raw["point"]
    n_predictors = _n_predictors(method, features)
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
    mape_lower, mape_upper = bootstrap_ci(
        mape,
        [y_true, y_hat],
        horizon=horizon,
        seed=s.seed,
    )
    row["MAPE_CI_lower"] = mape_lower
    row["MAPE_CI_upper"] = mape_upper

    if "lo" in raw and "hi" in raw:
        lo = raw["lo"]
        hi = raw["hi"]
        row["PICP"] = picp(y_true, lo, hi)
        row["PINAW"] = pinaw(y_true, lo, hi)
        row["Winkler"] = winkler(y_true, lo, hi, alpha=s.alpha)
        row["Energy_Score"] = energy_score(y_true, lo, hi)
        picp_lower, picp_upper = bootstrap_ci(
            picp,
            [y_true, lo, hi],
            horizon=horizon,
            seed=s.seed,
        )
        row["PICP_CI_lower"] = picp_lower
        row["PICP_CI_upper"] = picp_upper
    else:
        row["PICP"] = None
        row["PINAW"] = None
        row["Winkler"] = None
        row["Energy_Score"] = None
        row["PICP_CI_lower"] = None
        row["PICP_CI_upper"] = None
    return row


def hardware_summary() -> dict:
    """Where the benchmark ran (paper Table 5): platform, cores, GPU."""
    import os
    import platform

    info = {
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "nslots": os.environ.get("NSLOTS"),  # cores granted by SGE (-pe omp N)
        "gpu": None,
    }
    try:
        import torch

        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return info


# Per-horizon CUAD facts that are not metrics, saved under "cuad_details".
_CUAD_DETAIL_KEYS = ("agents", "beta", "q_hat_by_lead", "pooled_q_hat", "exclusions", "cost", "origins")


def run_evaluation(*, write_table: bool = True) -> dict:
    s = get_settings()
    horizons = s.eval_horizon_list()
    all_rows = []
    cuad_details: dict[str, dict] = {}
    # Check that feature data exists
    if not s.features_path.is_file():
        from cuad.data.feature_builder import build_dataset
        build_dataset(s)
        
    features = pd.read_parquet(s.features_path)
    
    for h in horizons:
        horizon_rows = []
        raw_by_method = {}
        panel = None  # trained once per horizon, shared by constant_width and cuad
        for name in BASELINES:
            try:
                kwargs = {}
                if name in ("constant_width", "cuad"):
                    if panel is None:
                        panel = train_eval_panel(features, h)
                    kwargs["trained_panel"] = panel
                raw = run_baseline(name, features, h, **kwargs)
                raw_by_method[name] = raw
                row = evaluate(name, horizon=h, raw=raw)
                horizon_rows.append(row)
                if name == "cuad":
                    cuad_details[str(h)] = {k: raw[k] for k in _CUAD_DETAIL_KEYS if k in raw}
                    # Same CUAD forecasts, other intervals: one pooled factor
                    # instead of one per lead (cuad_pooled), and ACI (cuad_aci).
                    for variant, key in (("cuad_pooled", "pooled"), ("cuad_aci", "aci")):
                        if f"{key}_lo" not in raw:
                            continue
                        v_raw = {"y_true": raw["y_true"], "point": raw["point"],
                                 "lo": raw[f"{key}_lo"], "hi": raw[f"{key}_hi"]}
                        raw_by_method[variant] = v_raw
                        horizon_rows.append(evaluate(variant, horizon=h, raw=v_raw))
            except Exception as e:
                print(f"Error evaluating {name} at horizon {h}: {e}")
                
        # Run Diebold-Mariano test comparing CUAD to each baseline
        cuad_row = next((r for r in horizon_rows if r["method"] == "cuad"), None)
        if cuad_row is not None:
            try:
                cuad_raw = raw_by_method["cuad"]
                cuad_point = cuad_raw["point"]
                y_true = cuad_raw["y_true"]
                
                for row in horizon_rows:
                    if row["method"] in _CUAD_VARIANTS:  # same point forecast
                        row["DM_p_value"] = None
                        row["DM_stat"] = None
                        continue
                    
                    try:
                        base_raw = raw_by_method[row["method"]]
                        base_point = base_raw["point"]
                        dm_res = dm_test(y_true, cuad_point, base_point, h=h, crit="MAE")
                        row["DM_p_value"] = dm_res["p_value"]
                        row["DM_stat"] = dm_res["DM_stat"]
                    except Exception as e:
                        row["DM_p_value"] = None
                        row["DM_stat"] = None
            except Exception as e:
                print(f"Error running DM test at horizon {h}: {e}")
                
        all_rows.extend(horizon_rows)
        
    payload = {
        "dataset": s.data_region,
        "rows": all_rows,
        "cuad_details": cuad_details,
        "hardware": hardware_summary(),
    }
    out = s.project_root / "results" / "cuad_metrics.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    
    if write_table:
        write_results(all_rows)
    return payload


def run_benchmark() -> Path:
    payload = run_evaluation(write_table=True)
    md = get_settings().project_root / "results" / "RESULTS.md"
    return md
