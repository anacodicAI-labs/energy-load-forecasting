from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from cuad.config.settings import get_settings
from cuad.eval.baselines import run_baseline
from cuad.eval.metrics import bootstrap_ci, mape
from cuad.eval.metrics import point_metrics, winkler, picp, pinaw, cwc, energy_score, dm_test
from cuad.eval.results import write_results
from cuad.orchestration.pipeline_runner import run_pipeline

BASELINES = ("seasonal_naive", "sarima", "quantile", "lightgbm_only", "ets", "prophet", "nbeats", "constant_width", "cuad")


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

    if method == "cuad_panelcast":
        state = run_pipeline(region=s.data_region, horizon=horizon, ensure_data=False)
        test = features.tail(horizon * 2)
        y_true = test["load_mw"].head(len(state["point"])).tolist()
        lo = state["interval"]["lo"]
        hi = state["interval"]["hi"]
        point = state["point"]
        row = {
            "method": "cuad",
            "horizon": horizon,
            "dataset": dataset,
            **point_metrics(y_true, point),
            "PICP": picp(y_true, lo, hi),
            "PINAW": pinaw(y_true, lo, hi),
            "CWC": cwc(y_true, lo, hi, alpha=s.alpha),
            "Winkler": winkler(y_true, lo, hi, alpha=s.alpha),
            "Energy_Score": energy_score(y_true, lo, hi),
            "run_id": state["run_id"],
        }
        return row

    if raw is None:
        raw = run_baseline(method, features, horizon)
    y_true = raw["y_true"]
    y_hat = raw["point"]
    row: dict = {
        "method": method,
        "horizon": horizon,
        "dataset": dataset,
        **point_metrics(y_true, y_hat)
    }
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
        row["CWC"] = cwc(y_true, lo, hi, alpha=s.alpha)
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
        row["CWC"] = None
        row["Winkler"] = None
        row["Energy_Score"] = None
        row["PICP_CI_lower"] = None
        row["PICP_CI_upper"] = None
    return row


def run_evaluation(*, write_table: bool = True) -> dict:
    s = get_settings()
    horizons = [1, 4, 12, 24, 48]
    all_rows = []
    # Check that feature data exists
    if not s.features_path.is_file():
        from cuad.data.feature_builder import build_dataset
        build_dataset(s)
        
    features = pd.read_parquet(s.features_path)
    
    for h in horizons:
        horizon_rows = []
        raw_by_method = {}
        for name in BASELINES:
            try:
                raw = run_baseline(name, features, h)
                raw_by_method[name] = raw
                row = evaluate(name, horizon=h, raw=raw)
                horizon_rows.append(row)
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
                    if row["method"] == "cuad":
                        row["DM_p_value"] = None
                        row["DM_stat"] = None
                        continue
                    
                    try:
                        base_raw = raw_by_method[row["method"]]
                        base_point = base_raw["point"]
                        dm_res = dm_test(y_true, cuad_point, base_point, h=1, crit="MAE")
                        row["DM_p_value"] = dm_res["p_value"]
                        row["DM_stat"] = dm_res["DM_stat"]
                    except Exception as e:
                        row["DM_p_value"] = None
                        row["DM_stat"] = None
            except Exception as e:
                print(f"Error running DM test at horizon {h}: {e}")
                
        all_rows.extend(horizon_rows)
        
    payload = {"dataset": s.data_region, "rows": all_rows}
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
