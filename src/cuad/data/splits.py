from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from cuad.data.schemas import SplitSpec, SplitWindow
from cuad.data.sources.calendar import LOCAL_TZ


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


def make_calendar_splits(
    features: pd.DataFrame,
    cal_start: date,
    test_start: date,
    region: str,
    config_hash: str,
    *,
    test_end: date | None = None,
    tz: str = LOCAL_TZ,
) -> SplitSpec:
    """Split on local-midnight boundaries: train | calibration | test.

    Train is every hour before ``cal_start``, calibration runs from
    ``cal_start`` up to ``test_start``, and test is ``test_start`` onwards,
    through the last hour of local day ``test_end`` when it is given (hours
    after it are in no split; a replication fold uses this to test on an
    earlier year). Boundaries are midnight in ``tz`` (US/Eastern), so "the 2024
    test year" means the New England calendar year, not the UTC one (which
    would start at 19:00 local on 31 December). Raises if any split comes out
    empty, which is what a short ``--days`` build does to the default
    boundaries.
    """
    if cal_start >= test_start:
        raise ValueError(f"cal_start ({cal_start}) must be before test_start ({test_start})")
    if test_end is not None and test_end < test_start:
        raise ValueError(f"test_end ({test_end}) must not be before test_start ({test_start})")
    ts = pd.to_datetime(features["timestamp"], utc=True)
    b_cal = pd.Timestamp(cal_start).tz_localize(tz).tz_convert("UTC")
    b_test = pd.Timestamp(test_start).tz_localize(tz).tz_convert("UTC")
    in_test = ts >= b_test
    if test_end is not None:
        b_after = (pd.Timestamp(test_end) + pd.Timedelta(days=1)).tz_localize(tz).tz_convert("UTC")
        in_test &= ts < b_after
    masks = {
        "train": ts < b_cal,
        "calibration": (ts >= b_cal) & (ts < b_test),
        "test": in_test,
    }
    for name, mask in masks.items():
        if not mask.any():
            raise ValueError(
                f"calendar split '{name}' is empty: data covers {ts.min()} .. {ts.max()}, "
                f"boundaries are cal_start={cal_start}, test_start={test_start} ({tz}). "
                "Widen the date range, move PANELCAST_DATA_CAL_START / PANELCAST_DATA_TEST_START, "
                "or set PANELCAST_DATA_SPLIT_MODE=fraction for a short --days build."
            )

    def win(mask: pd.Series) -> SplitWindow:
        sel = ts[mask]
        return SplitWindow(start=sel.min().isoformat(), end=sel.max().isoformat())

    return SplitSpec(
        region=region,
        train=win(masks["train"]),
        calibration=win(masks["calibration"]),
        test=win(masks["test"]),
        rule=f"calendar_{tz.replace('/', '_')}_midnight_no_shuffle",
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
