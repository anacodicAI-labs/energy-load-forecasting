from __future__ import annotations

import itertools
import json
from typing import Any

import pandas as pd

from cuad.config.settings import Settings, get_settings
from cuad.data.schemas import SplitSpec, TuningResult
from cuad.data.splits import load_splits
from cuad.eval.time_series_cv import run_cv_evaluation

HYPERPARAM_GRIDS: dict[str, dict[str, list[Any]]] = {
    "ridge": {"alpha": [0.01, 0.1, 1.0, 10.0]},
    "lightgbm": {
        "num_leaves": [15, 31, 63],
        "learning_rate": [0.03, 0.05, 0.1],
    },
    "lstm": {"lookback": [96, 168, 336]},
}

TUNABLE_AGENTS = frozenset(HYPERPARAM_GRIDS.keys())


def iter_grid(agent_name: str) -> list[dict[str, Any]]:
    grid = HYPERPARAM_GRIDS.get(agent_name)
    if not grid:
        return [{}]
    keys = list(grid.keys())
    return [dict(zip(keys, combo)) for combo in itertools.product(*(grid[k] for k in keys))]


def tune_agent(
    agent_name: str,
    features: pd.DataFrame | None = None,
    *,
    spec: SplitSpec | None = None,
    metric: str | None = None,
    n_folds: int | None = None,
    min_train_rows: int | None = None,
    val_rows: int | None = None,
    step: int | None = None,
    settings: Settings | None = None,
) -> TuningResult:
    if agent_name not in TUNABLE_AGENTS:
        raise ValueError(f"Agent {agent_name} is not tunable (supported: {sorted(TUNABLE_AGENTS)})")

    s = settings or get_settings()
    if features is None:
        if not s.features_path.is_file():
            raise FileNotFoundError("features.parquet missing; run build-data first")
        features = pd.read_parquet(s.features_path)
    if spec is None:
        spec = load_splits(s.splits_path)
    metric_name = (metric or s.cv_tune_metric).upper()

    candidates: list[dict[str, Any]] = []
    best_hp: dict[str, Any] = {}
    best_score = float("inf")
    best_rmse = float("inf")

    for hp in iter_grid(agent_name):
        cv = run_cv_evaluation(
            agent_name,
            features,
            spec,
            hyperparams=hp,
            n_folds=n_folds or s.cv_n_folds,
            min_train_rows=min_train_rows or s.cv_min_train_rows,
            val_rows=val_rows or s.cv_val_rows,
            step=step or s.cv_step,
            settings=s,
        )
        score_key = f"{metric_name}_mean"
        score = cv.aggregate.get(score_key, cv.aggregate.get("MAPE_mean", float("inf")))
        rmse = cv.aggregate.get("RMSE_mean", float("inf"))
        candidates.append({"hyperparams": hp, "aggregate": cv.aggregate})
        if score < best_score or (score == best_score and rmse < best_rmse):
            best_score = score
            best_rmse = rmse
            best_hp = hp

    return TuningResult(
        agent=agent_name,
        metric=metric_name,
        best_hyperparams=best_hp,
        best_score=best_score,
        candidates=candidates,
    )


def run_cv_tune(
    agents: list[str] | None = None,
    *,
    metric: str | None = None,
    settings: Settings | None = None,
    fast: bool = False,
) -> dict[str, Any]:
    s = settings or get_settings()
    names = agents or [n for n in s.panel_names() if n in TUNABLE_AGENTS]
    names = [n for n in names if n in TUNABLE_AGENTS]

    n_folds = 3 if fast else s.cv_n_folds
    min_train = 500 if fast else s.cv_min_train_rows
    val_rows = 100 if fast else s.cv_val_rows
    step = 48 if fast else s.cv_step

    if not s.features_path.is_file():
        from cuad.data.feature_builder import build_dataset

        build_dataset(s)

    features = pd.read_parquet(s.features_path)
    tuning_rows: list[dict[str, Any]] = []
    best_all: dict[str, dict[str, Any]] = {}

    for name in names:
        result = tune_agent(
            name,
            features,
            metric=metric,
            n_folds=n_folds,
            min_train_rows=min_train,
            val_rows=val_rows,
            step=step,
            settings=s,
        )
        tuning_rows.append(result.model_dump())
        best_all[name] = result.best_hyperparams

    s.results_dir.mkdir(parents=True, exist_ok=True)
    tune_path = s.results_dir / "cv_tune.json"
    best_path = s.best_params_path
    payload = {
        "dataset": s.data_region,
        "metric": (metric or s.cv_tune_metric).upper(),
        "horizon": int(s.cv_horizon),
        "agents": tuning_rows,
    }
    tune_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    best_path.write_text(json.dumps(best_all, indent=2), encoding="utf-8")
    return {"tune_path": str(tune_path), "best_params_path": str(best_path), **payload}
