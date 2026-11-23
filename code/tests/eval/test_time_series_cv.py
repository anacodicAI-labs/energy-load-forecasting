from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cuad.data.feature_builder import DataConfig, build_features
from cuad.data.splits import make_temporal_splits, slice_by_split
from cuad.eval.time_series_cv import (
    assert_folds_within_train,
    evaluate_fold,
    generate_folds,
    run_cv_evaluation,
)


def _synthetic_load(n: int = 6000) -> pd.DataFrame:
    ts = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    load = 10000 + 500 * np.sin(np.arange(n) / 24)
    return pd.DataFrame({"timestamp": ts, "load_mw": load})


def _synthetic_weather(ts: pd.DatetimeIndex) -> pd.DataFrame:
    n = len(ts)
    return pd.DataFrame(
        {
            "timestamp": ts,
            "temp_c": 10 + np.random.default_rng(0).random(n) * 5,
            "humidity": 50.0,
            "wind_ms": 3.0,
            "precip": 0.0,
        }
    )


@pytest.fixture
def cv_features():
    load = _synthetic_load(6000)
    weather = _synthetic_weather(pd.DatetimeIndex(load["timestamp"]))
    return build_features(load, weather, DataConfig())


@pytest.fixture
def cv_spec(cv_features):
    return make_temporal_splits(cv_features, 0.7, 0.15, "ISO-NE", "sha256:test")


def test_generate_folds_temporal_order():
    folds = generate_folds(6000, n_folds=5, min_train_rows=4032, val_rows=168)
    assert len(folds) == 5
    for f in folds:
        assert f.train_start == 0
        assert f.train_end == f.val_start
        assert f.val_end - f.val_start == 168


def test_folds_stay_in_train(cv_features, cv_spec):
    train_df = slice_by_split(cv_features, cv_spec, "train")
    folds = generate_folds(len(train_df), n_folds=3, min_train_rows=500, val_rows=100)
    assert_folds_within_train(folds, len(train_df), len(cv_features))


def test_cv_never_touches_test_split(cv_features, cv_spec):
    train_df = slice_by_split(cv_features, cv_spec, "train")
    test_df = slice_by_split(cv_features, cv_spec, "test")
    folds = generate_folds(len(train_df), n_folds=3, min_train_rows=500, val_rows=100)
    max_val_end = max(f.val_end for f in folds)
    assert max_val_end <= len(train_df)
    assert len(test_df) > 0


def test_evaluate_fold_ridge(cv_features, cv_spec):
    train_df = slice_by_split(cv_features, cv_spec, "train").reset_index(drop=True)
    fold = generate_folds(len(train_df), n_folds=3, min_train_rows=500, val_rows=100)[0]
    metrics = evaluate_fold("ridge", train_df, fold, horizon=1, step=48)
    assert metrics.n_samples > 0
    assert metrics.MAPE >= 0


def test_run_cv_evaluation_ridge(cv_features, cv_spec):
    result = run_cv_evaluation(
        "ridge",
        cv_features,
        cv_spec,
        n_folds=3,
        min_train_rows=500,
        val_rows=100,
        step=48,
    )
    assert result.agent == "ridge"
    assert result.n_folds == 3
    assert "MAPE_mean" in result.aggregate
    assert result.aggregate["MAPE_mean"] >= 0


def test_evaluate_fold_scores_every_lead_inside_window(cv_features, cv_spec):
    train_df = slice_by_split(cv_features, cv_spec, "train").reset_index(drop=True)
    fold = generate_folds(len(train_df), n_folds=3, min_train_rows=500, val_rows=100)[0]
    # origins val_start-1 and val_start+47 (the next, +95, would run past the window)
    metrics = evaluate_fold("ridge", train_df, fold, horizon=24, step=48)
    assert metrics.n_samples == 2 * 24


def test_evaluate_fold_one_step_covers_whole_window(cv_features, cv_spec):
    train_df = slice_by_split(cv_features, cv_spec, "train").reset_index(drop=True)
    fold = generate_folds(len(train_df), n_folds=1, min_train_rows=500, val_rows=30)[0]
    metrics = evaluate_fold("ridge", train_df, fold, horizon=1, step=1)
    assert metrics.n_samples == 30  # every validation hour, first one included


def test_cv_horizon_setting_is_used(cv_features, cv_spec, monkeypatch):
    from cuad.config.settings import get_settings

    monkeypatch.setenv("PANELCAST_CV_HORIZON", "6")
    get_settings.cache_clear()
    try:
        result = run_cv_evaluation(
            "ridge", cv_features, cv_spec, n_folds=1, min_train_rows=500, val_rows=30, step=12
        )
    finally:
        get_settings.cache_clear()
    assert result.horizon == 6
    # origins val_start-1, +11, +23 (the last forecasts hours +24..+29, the window's end)
    assert result.folds[0].n_samples == 3 * 6


def test_generate_folds_insufficient_rows():
    with pytest.raises(ValueError, match="Need"):
        generate_folds(100, n_folds=5, min_train_rows=4032, val_rows=168)
