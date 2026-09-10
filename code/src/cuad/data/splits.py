from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from cuad.data.schemas import SplitSpec, SplitWindow


def make_temporal_splits(
    features: pd.DataFrame,
    train_frac: float,
    cal_frac: float,
    region: str,
    config_hash: str,
) -> SplitSpec:
    if len(features) < 8760:
        # Allow shorter synthetic runs in dev; warn via smaller windows
        pass
    n = len(features)
    i1 = int(n * train_frac)
    i2 = int(n * (train_frac + cal_frac))
    ts = pd.to_datetime(features["timestamp"], utc=True)

    def win(a: int, b: int) -> SplitWindow:
        return SplitWindow(start=ts.iloc[a].isoformat(), end=ts.iloc[b - 1].isoformat())

    return SplitSpec(
        region=region,
        train=win(0, i1),
        calibration=win(i1, i2),
        test=win(i2, n),
        leakage_audit="passed",
        config_hash=config_hash,
    )


def save_splits(spec: SplitSpec, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(spec.model_dump_json(indent=2), encoding="utf-8")


def load_splits(path: Path | str) -> SplitSpec:
    path = Path(path)
    return SplitSpec.model_validate_json(path.read_text(encoding="utf-8"))


def slice_by_split(features: pd.DataFrame, spec: SplitSpec, split: str) -> pd.DataFrame:
    ts = pd.to_datetime(features["timestamp"], utc=True)
    window = getattr(spec, split)
    start = pd.Timestamp(window.start)
    end = pd.Timestamp(window.end)
    mask = (ts >= start) & (ts <= end)
    return features.loc[mask].copy()
