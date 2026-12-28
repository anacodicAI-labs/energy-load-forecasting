from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cuad.agents.tuning import TUNABLE_AGENTS, iter_grid, tune_agent
from cuad.data.feature_builder import DataConfig, build_features
from cuad.data.splits import make_temporal_splits


def _features(n: int = 6000) -> pd.DataFrame:
    ts = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    load = pd.DataFrame({"timestamp": ts, "load_mw": 10000 + 500 * np.sin(np.arange(n) / 24)})
    weather = pd.DataFrame(
        {
            "timestamp": ts,
            "temp_c": 12.0,
            "humidity": 50.0,
            "wind_ms": 3.0,
            "precip": 0.0,
        }
    )
    return build_features(load, weather, DataConfig())


def test_iter_grid_ridge():
    grid = iter_grid("ridge")
    assert len(grid) == 4
    assert {"alpha": 0.1} in grid


def test_iter_grid_lightgbm():
    grid = iter_grid("lightgbm")
    assert len(grid) == 9


def test_tune_agent_ridge_fast():
    features = _features()
    spec = make_temporal_splits(features, 0.7, 0.15, "ISO-NE", "sha256:test")
    result = tune_agent(
        "ridge",
        features,
        spec=spec,
        metric="MAPE",
        n_folds=2,
        min_train_rows=500,
        val_rows=100,
        step=48,
    )
    assert result.agent == "ridge"
    assert "alpha" in result.best_hyperparams
    assert result.best_score < float("inf")
    assert len(result.candidates) == 4


def test_foundation_not_tunable():
    assert "foundation_ts" not in TUNABLE_AGENTS
    with pytest.raises(ValueError, match="not tunable"):
        tune_agent("foundation_ts", _features())
