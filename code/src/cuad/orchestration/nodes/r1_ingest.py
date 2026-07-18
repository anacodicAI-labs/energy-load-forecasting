from __future__ import annotations

import time
from datetime import datetime, timezone

import pandas as pd

from cuad.config.settings import get_settings
from cuad.data.splits import load_splits
from cuad.orchestration.audit import append_telemetry
from cuad.orchestration.nodes._helpers import load_frames, ts
from cuad.orchestration.state import ForecastState


def r1_ingest(state: ForecastState) -> ForecastState:
    t0 = time.perf_counter()
    region = state.get("region", get_settings().data_region)
    s = get_settings().model_copy(update={"data_region": region})
    from cuad.data.feature_builder import build_dataset

    if not s.features_path.is_file():
        build_dataset(s)
    features, train_df, cal_df, test_df = load_frames(
        {**state, "features_ref": str(s.features_path), "splits_ref": str(s.splits_path)}
    )
    splits = load_splits(s.splits_path)
    run_path = s.runs_path / state["run_id"]
    run_path.mkdir(parents=True, exist_ok=True)
    ev = ts("r1_ingest", f"rows={len(features)}", duration_ms=(time.perf_counter() - t0) * 1000)
    telemetry = list(state.get("telemetry") or [])
    telemetry.append(ev)
    append_telemetry(run_path, ev)
    return {
        **state,
        "features_ref": str(s.features_path),
        "splits_ref": str(s.splits_path),
        "config_hash": splits.config_hash,
        "telemetry": telemetry,
    }
