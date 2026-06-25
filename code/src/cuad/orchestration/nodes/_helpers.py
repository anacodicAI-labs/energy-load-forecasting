from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from cuad.config.settings import get_settings
from cuad.data.splits import load_splits, slice_by_split
from cuad.orchestration.state import ForecastState


def ts(stage: str, detail: str = "", *, duration_ms: float | None = None) -> dict:
    ev = {"stage": stage, "ts": datetime.now(timezone.utc).isoformat(), "detail": detail}
    if duration_ms is not None:
        ev["duration_ms"] = duration_ms
    return ev


def load_frames(state: ForecastState) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    s = get_settings()
    features = pd.read_parquet(state.get("features_ref") or s.features_path)
    splits = load_splits(state.get("splits_ref") or s.splits_path)
    train_df = slice_by_split(features, splits, "train")
    cal_df = slice_by_split(features, splits, "calibration")
    test_df = slice_by_split(features, splits, "test")
    return features, train_df, cal_df, test_df
