from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from cuad.config.settings import get_settings
from cuad.eval.baselines import run_baseline
from cuad.eval.metrics import coverage, mape, point_metrics, rmse, sharpness, winkler
from cuad.eval.results import write_results
from cuad.orchestration.pipeline_runner import run_pipeline

BASELINES = ("seasonal_naive", "lightgbm_only", "constant_width", "cuad")


def evaluate(method: str, dataset: str = "iso_ne", tasks: list[str] | None = None) -> dict:
    tasks = tasks or ["point", "probabilistic"]
    s = get_settings()
    if not s.features_path.is_file():
        from cuad.data.feature_builder import build_dataset

        build_dataset(s)
    features = pd.read_parquet(s.features_path)
    horizon = 24

    if method == "cuad_panelcast":
        state = run_pipeline(region=s.data_region, horizon=horizon, ensure_data=False)
        test = features.tail(48)
        y_true = test["load_mw"].head(len(state["point"])).tolist()
        row = {
            "method": "cuad",
            "dataset": dataset,
            **point_metrics(y_true, state["point"]),
            "coverage_90": coverage(y_true, state["interval"]["lo"], state["interval"]["hi"]),
            "sharpness": sharpness(state["interval"]["lo"], state["interval"]["hi"]),
            "winkler": winkler(y_true, state["interval"]["lo"], state["interval"]["hi"]),
            "run_id": state["run_id"],
        }
        return row

    raw = run_baseline(method, features, horizon)
    y_true = raw["y_true"]
    y_hat = raw["point"]
    row: dict = {"method": method, "dataset": dataset, **point_metrics(y_true, y_hat)}
    if "lo" in raw and "hi" in raw:
        row["coverage_90"] = coverage(y_true, raw["lo"], raw["hi"])
        row["sharpness"] = sharpness(raw["lo"], raw["hi"])
        row["winkler"] = winkler(y_true, raw["lo"], raw["hi"])
    else:
        row["coverage_90"] = None
        row["sharpness"] = None
    return row


def run_evaluation(*, write_table: bool = True) -> dict:
    s = get_settings()
    rows = []
    for name in BASELINES:
        rows.append(evaluate(name))
    payload = {"dataset": "iso_ne", "rows": rows}
    out = s.project_root / "results" / "cuad_metrics.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if write_table:
        write_results(rows)
    return payload


def run_benchmark() -> Path:
    payload = run_evaluation(write_table=True)
    md = get_settings().project_root / "results" / "RESULTS.md"
    return md
