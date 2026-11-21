"""Operating-regime labels (``event_flag``) for coverage reporting.

These labels are for REPORTING only: no model reads ``event_flag``. Thresholds
are fitted on a reference set of rows (the train split, in ``build_dataset``),
so the test year cannot move them.

Days are local US/Eastern calendar days; temperature is ``temp_c``.

* ``heatwave``  : the day's maximum temperature is at or above the 95th
  percentile of the reference days' maxima, in a run of at least 2 such
  consecutive days.
* ``cold_snap`` : the mirror image. The day's minimum is at or below the 5th
  percentile of the reference days' minima, for at least 2 consecutive days.
* ``holiday``   : a US federal holiday (``is_holiday``), or the day before or
  after one.

Every hour of a qualifying day carries the label. An hour gets one label, by
priority holiday > heatwave > cold_snap. Unlabelled hours are None, which
``stratified_coverage`` reports as "Normal". A calendar day missing from the
data breaks a run.
"""

from __future__ import annotations

import math
from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd

from cuad.data.sources.calendar import LOCAL_TZ

REGIMES = ("holiday", "heatwave", "cold_snap")

# Recorded in the dataset config hash, so a change of definition changes the hash.
REGIME_RULE = "holiday+-1d > heatwave(daily max >= ref p95, >=2d) > cold_snap(daily min <= ref p5, >=2d)"


def _local_dates(timestamps: pd.Series) -> pd.Series:
    return pd.to_datetime(timestamps, utc=True).dt.tz_convert(LOCAL_TZ).dt.date


def _daily_extremes(df: pd.DataFrame) -> pd.DataFrame:
    """Max and min of temp_c per local calendar day."""
    days = _local_dates(df["timestamp"]).to_numpy()
    return df["temp_c"].groupby(days).agg(["max", "min"])


def _finite_or_none(value: float) -> float | None:
    return None if value is None or math.isnan(value) else float(value)


def regime_thresholds(
    features: pd.DataFrame,
    reference: Any,
    *,
    hot_quantile: float = 0.95,
    cold_quantile: float = 0.05,
) -> dict[str, float | None]:
    """Heatwave / cold-snap temperature thresholds from the reference rows only."""
    ref = features.loc[np.asarray(reference, dtype=bool)]
    if "temp_c" not in ref.columns or ref["temp_c"].notna().sum() == 0:
        return {"heatwave_daily_max_c": None, "cold_snap_daily_min_c": None}
    daily = _daily_extremes(ref)
    return {
        "heatwave_daily_max_c": _finite_or_none(daily["max"].quantile(hot_quantile)),
        "cold_snap_daily_min_c": _finite_or_none(daily["min"].quantile(cold_quantile)),
    }


def _in_runs(flags: pd.Series, min_days: int) -> pd.Series:
    """True where a flag is part of a run of at least min_days consecutive Trues."""
    run_id = (flags != flags.shift()).cumsum()
    run_len = flags.groupby(run_id).transform("size")
    return flags & (run_len >= min_days)


def tag_regimes(
    features: pd.DataFrame,
    reference: Any,
    *,
    hot_quantile: float = 0.95,
    cold_quantile: float = 0.05,
    min_days: int = 2,
    holiday_pad_days: int = 1,
) -> tuple[pd.DataFrame, dict[str, float | None]]:
    """Return a copy of ``features`` with ``event_flag`` set, and the thresholds used.

    ``reference`` is a boolean mask over ``features`` (normally the train split)
    that the temperature thresholds are fitted on.
    """
    thresholds = regime_thresholds(
        features, reference, hot_quantile=hot_quantile, cold_quantile=cold_quantile
    )
    out = features.copy()
    days = _local_dates(out["timestamp"])
    label = pd.Series([None] * len(out), index=out.index, dtype=object)

    hot_thr = thresholds["heatwave_daily_max_c"]
    cold_thr = thresholds["cold_snap_daily_min_c"]
    if hot_thr is not None and cold_thr is not None:
        daily = _daily_extremes(out)
        # Every calendar day in range, so a day missing from the data breaks a run.
        all_days = pd.date_range(min(daily.index), max(daily.index), freq="D").date
        daily = daily.reindex(all_days)
        hot = _in_runs(daily["max"] >= hot_thr, min_days)
        cold = _in_runs(daily["min"] <= cold_thr, min_days)
        # Lowest priority first, so higher-priority labels overwrite.
        label.loc[days.isin(set(cold.index[cold.to_numpy()]))] = "cold_snap"
        label.loc[days.isin(set(hot.index[hot.to_numpy()]))] = "heatwave"

    if "is_holiday" in out.columns:
        holiday_days = set(days[out["is_holiday"].astype(bool)])
        padded = {
            d + timedelta(days=k)
            for d in holiday_days
            for k in range(-holiday_pad_days, holiday_pad_days + 1)
        }
        label.loc[days.isin(padded)] = "holiday"

    out["event_flag"] = label
    return out, thresholds
