from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from cuad.agents.base import FEATURE_COLS, AgentConfig
from cuad.agents.registry import (
    AGENT_CLASSES,
    EXOGENOUS_FEATURE_AGENTS,
    create_agent,
    load_best_params,
)
from cuad.agents.tools import future_context
from cuad.config.settings import Settings, get_settings
from cuad.data.schemas import CVFold, CVFoldMetrics, CVResult, SplitSpec
from cuad.data.splits import load_splits, slice_by_split
from cuad.eval.metrics import point_metrics


def _finite_or_none(value: float) -> float | None:
    """NaN/inf -> None, so an undefined R^2 serialises as null, not `NaN`."""
    return None if not np.isfinite(value) else float(value)


def generate_folds(
    n_rows: int,
    *,
    n_folds: int,
    min_train_rows: int,
    val_rows: int,
) -> list[CVFold]:
    """Expanding-window folds within the train region (chronological)."""
    needed = min_train_rows + n_folds * val_rows
    if n_rows < needed:
        raise ValueError(
            f"Need ≥{needed} train rows for {n_folds} folds "
            f"(min_train={min_train_rows}, val_rows={val_rows}); got {n_rows}"
        )
    folds: list[CVFold] = []
    for k in range(n_folds):
        val_start = min_train_rows + k * val_rows
        val_end = val_start + val_rows
        if val_end > n_rows:
            break
        folds.append(
            CVFold(
                fold_id=k,
                train_start=0,
                train_end=val_start,
                val_start=val_start,
                val_end=val_end,
            )
        )
    if not folds:
        raise ValueError("Could not generate any CV folds with current settings")
    return folds


def _min_history_rows(agent_name: str, hyperparams: dict[str, Any], settings: Settings) -> int:
    if agent_name == "lstm":
        return int(hyperparams.get("lookback", settings.lstm_lookback)) + 1
    return max(settings.lag_hours()) + 1


def evaluate_fold(
    agent_name: str,
    train_df: pd.DataFrame,
    fold: CVFold,
    *,
    horizon: int = 1,
    step: int = 24,
    hyperparams: dict[str, Any] | None = None,
    settings: Settings | None = None,
) -> CVFoldMetrics:
    """Rolling one-step forecasts on the fold validation window."""
    s = settings or get_settings()
    hp = dict(hyperparams or {})
    cols = [c for c in FEATURE_COLS if c in train_df.columns]
    min_rows = _min_history_rows(agent_name, hp, s)
    cfg = AgentConfig(horizon=horizon, hyperparams=hp)

    y_true: list[float] = []
    y_hat: list[float] = []
    last_origin = fold.val_end - horizon
    for origin in range(fold.val_start, last_origin, step):
        if origin + 1 >= len(train_df):
            break
        if origin < min_rows:
            continue
        history = train_df.iloc[: origin + 1]
        fit_df = history[cols + ["load_mw"]].dropna()
        if len(fit_df) < min_rows:
            continue
        agent = create_agent(agent_name, hyperparams=hp, settings=s)
        agent.fit(fit_df, fit_df["load_mw"], cfg)
        ctx = history[cols].dropna()
        if ctx.empty:
            continue
        # The forecast hour's weather and calendar, as in the benchmark.
        future = future_context(train_df.iloc[origin + 1: origin + 1 + horizon])
        pred = agent.predict(ctx, horizon=horizon, future=future)
        y_hat.append(pred.y_hat[0])
        y_true.append(float(train_df.iloc[origin + 1]["load_mw"]))

    if not y_true:
        return CVFoldMetrics(fold_id=fold.fold_id, n_samples=0, MAPE=0.0, RMSE=0.0, MAE=0.0)

    # Univariate agents ignore X entirely, so their exogenous predictor count is
    # 0 regardless of how many FEATURE_COLS the frame carries.
    n_predictors = len(cols) if agent_name in EXOGENOUS_FEATURE_AGENTS else 0
    metrics = point_metrics(y_true, y_hat, n_features=n_predictors)
    return CVFoldMetrics(
        fold_id=fold.fold_id,
        n_samples=len(y_true),
        MAPE=metrics["MAPE"],
        RMSE=metrics["RMSE"],
        MAE=metrics["MAE"],
        R2=_finite_or_none(metrics["R2"]),
        Adj_R2=_finite_or_none(metrics["Adj_R2"]),
    )


def _aggregate_fold_metrics(folds: list[CVFoldMetrics]) -> dict[str, float]:
    scored = [f for f in folds if f.n_samples > 0]
    if not scored:
        return {"MAPE_mean": 0.0, "MAPE_std": 0.0, "RMSE_mean": 0.0, "RMSE_std": 0.0, "MAE_mean": 0.0, "MAE_std": 0.0}
    out: dict[str, float] = {}
    for key in ("MAPE", "RMSE", "MAE"):
        vals = np.array([getattr(f, key) for f in scored], dtype=float)
        out[f"{key}_mean"] = float(vals.mean())
        out[f"{key}_std"] = float(vals.std()) if len(vals) > 1 else 0.0
    # R2/Adj_R2 are optional per fold: average only the folds where they are
    # defined, and omit the key entirely when no fold produced one.
    for key in ("R2", "Adj_R2"):
        defined = [getattr(f, key) for f in scored if getattr(f, key) is not None]
        if not defined:
            continue
        vals = np.array(defined, dtype=float)
        out[f"{key}_mean"] = float(vals.mean())
        out[f"{key}_std"] = float(vals.std()) if len(vals) > 1 else 0.0
        out[f"{key}_n_folds"] = float(len(vals))
    return out


def run_cv_evaluation(
    agent_name: str,
    features: pd.DataFrame | None = None,
    spec: SplitSpec | None = None,
    *,
    hyperparams: dict[str, Any] | None = None,
    n_folds: int | None = None,
    min_train_rows: int | None = None,
    val_rows: int | None = None,
    horizon: int | None = None,
    step: int | None = None,
    settings: Settings | None = None,
) -> CVResult:
    if agent_name not in AGENT_CLASSES:
        raise ValueError(f"Unknown agent: {agent_name}")

    s = settings or get_settings()
    if features is None:
        if not s.features_path.is_file():
            raise FileNotFoundError("features.parquet missing; run build-data first")
        features = pd.read_parquet(s.features_path)
    if spec is None:
        spec = load_splits(s.splits_path)

    train_df = slice_by_split(features, spec, "train").reset_index(drop=True)
    folds = generate_folds(
        len(train_df),
        n_folds=n_folds or s.cv_n_folds,
        min_train_rows=min_train_rows or s.cv_min_train_rows,
        val_rows=val_rows or s.cv_val_rows,
    )
    hp = hyperparams or {}
    h = horizon if horizon is not None else 1
    st = step or s.cv_step

    fold_metrics = [
        evaluate_fold(agent_name, train_df, fold, horizon=h, step=st, hyperparams=hp, settings=s)
        for fold in folds
    ]
    return CVResult(
        agent=agent_name,
        n_folds=len(folds),
        horizon=h,
        step=st,
        hyperparams=hp,
        folds=fold_metrics,
        aggregate=_aggregate_fold_metrics(fold_metrics),
    )


def run_cv_eval_all(
    agents: list[str] | None = None,
    *,
    settings: Settings | None = None,
    fast: bool = False,
) -> dict[str, Any]:
    s = settings or get_settings()
    names = agents or s.panel_names()
    if s.foundation_enabled is False:
        names = [n for n in names if n != "foundation_ts"]
    names = [n for n in names if n in AGENT_CLASSES and n != "foundation_ts"]

    n_folds = 3 if fast else s.cv_n_folds
    min_train = 500 if fast else s.cv_min_train_rows
    val_rows = 100 if fast else s.cv_val_rows
    step = 48 if fast else s.cv_step

    if not s.features_path.is_file():
        from cuad.data.feature_builder import build_dataset

        build_dataset(s)

    features = pd.read_parquet(s.features_path)
    spec = load_splits(s.splits_path)

    results: list[dict[str, Any]] = []
    for name in names:
        hp: dict[str, Any] = {}
        if s.use_tuned_params:
            hp = load_best_params(s.best_params_path).get(name, {})
        cv = run_cv_evaluation(
            name,
            features,
            spec,
            hyperparams=hp,
            n_folds=n_folds,
            min_train_rows=min_train,
            val_rows=val_rows,
            step=step,
            settings=s,
        )
        results.append(cv.model_dump())

    payload = {"dataset": s.data_region, "agents": results}
    out = s.results_dir / "cv_eval.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def assert_folds_within_train(folds: list[CVFold], n_train: int, n_total: int) -> None:
    """Guardrail: folds must not index outside train or into cal/test."""
    train_end_max = max(f.train_end for f in folds)
    val_end_max = max(f.val_end for f in folds)
    if val_end_max > n_train:
        raise ValueError(f"CV validation extends past train split ({val_end_max} > {n_train})")
    if train_end_max > n_train:
        raise ValueError(f"CV train extends past train split ({train_end_max} > {n_train})")
    _ = n_total
