from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from cuad.data.regimes import regime_thresholds, tag_regimes
from cuad.data.sources.calendar import LOCAL_TZ
from cuad.data.splits import make_calendar_splits, slice_by_split


def _hourly(first_day: str, n_days: int) -> pd.DataFrame:
    """Hourly rows covering n_days LOCAL days, timestamps in UTC."""
    local = pd.date_range(first_day, periods=24 * n_days, freq="h", tz=LOCAL_TZ)
    return pd.DataFrame({"timestamp": local.tz_convert("UTC"), "load_mw": 1.0})


# --- calendar split -------------------------------------------------------


def test_calendar_split_cuts_at_local_midnight():
    f = _hourly("2022-01-01", 10)
    spec = make_calendar_splits(f, date(2022, 1, 5), date(2022, 1, 8), "ISO-NE", "sha256:test")

    # EST is UTC-5 in January, so local midnight is 05:00 UTC.
    assert spec.calibration.start == "2022-01-05T05:00:00+00:00"
    assert spec.test.start == "2022-01-08T05:00:00+00:00"
    assert pd.Timestamp(spec.train.end) < pd.Timestamp(spec.calibration.start)
    assert pd.Timestamp(spec.calibration.end) < pd.Timestamp(spec.test.start)
    sizes = [len(slice_by_split(f, spec, n)) for n in ("train", "calibration", "test")]
    assert sizes == [4 * 24, 3 * 24, 3 * 24]
    assert sum(sizes) == len(f)


def test_calendar_split_test_end_closes_the_test_split_at_local_midnight():
    f = _hourly("2022-01-01", 12)
    spec = make_calendar_splits(
        f, date(2022, 1, 5), date(2022, 1, 8), "ISO-NE", "sha256:test", test_end=date(2022, 1, 10)
    )
    assert spec.test.end == "2022-01-11T04:00:00+00:00"  # 23:00 EST on 10 January
    sizes = [len(slice_by_split(f, spec, n)) for n in ("train", "calibration", "test")]
    assert sizes == [4 * 24, 3 * 24, 3 * 24]  # the last two days are in no split


def test_calendar_split_rejects_test_end_before_test_start():
    f = _hourly("2022-01-01", 10)
    with pytest.raises(ValueError, match="test_end"):
        make_calendar_splits(
            f, date(2022, 1, 5), date(2022, 1, 8), "ISO-NE", "sha256:test", test_end=date(2022, 1, 7)
        )


def test_calendar_split_boundary_follows_daylight_saving():
    f = _hourly("2022-06-25", 10)
    spec = make_calendar_splits(f, date(2022, 6, 28), date(2022, 7, 1), "ISO-NE", "sha256:test")
    assert spec.test.start == "2022-07-01T04:00:00+00:00"  # EDT, UTC-4


def test_calendar_split_empty_split_raises_with_hint():
    f = _hourly("2022-01-01", 10)
    with pytest.raises(ValueError, match="fraction"):
        make_calendar_splits(f, date(2023, 1, 1), date(2024, 1, 1), "ISO-NE", "sha256:test")


def test_calendar_split_rejects_reversed_boundaries():
    f = _hourly("2022-01-01", 10)
    with pytest.raises(ValueError, match="before"):
        make_calendar_splits(f, date(2022, 1, 8), date(2022, 1, 5), "ISO-NE", "sha256:test")


# --- regimes --------------------------------------------------------------


def _daily_temps(first_day: str, temps: list[float], holidays: tuple[str, ...] = ()) -> pd.DataFrame:
    """One constant temperature per local day; is_holiday on the listed days."""
    f = _hourly(first_day, len(temps))
    f["temp_c"] = np.repeat(temps, 24).astype(float)
    local_day = f["timestamp"].dt.tz_convert(LOCAL_TZ).dt.date
    f["is_holiday"] = local_day.isin({date.fromisoformat(d) for d in holidays})
    return f


# 20 reference days: no two hot (20) or cold (0) days in a row, so the
# reference itself has no runs. p95 of daily max = 20, p5 of daily min = 0.
REFERENCE = [0, 20, 5, 15, 10] * 4


def _labels_by_day(out: pd.DataFrame) -> list[str | None]:
    day = out["timestamp"].dt.tz_convert(LOCAL_TZ).dt.date
    return [g.iloc[0] for _, g in out.groupby(day.to_numpy())["event_flag"]]


def test_heatwave_and_cold_snap_need_two_consecutive_days():
    test = [10, 25, 10, 25, 25, 10, -5, -5, 10, -5, 10]
    f = _daily_temps("2022-07-01", REFERENCE + test)
    ref = np.arange(len(f)) < 24 * len(REFERENCE)

    out, thr = tag_regimes(f, ref)

    assert thr == {"heatwave_daily_max_c": 20.0, "cold_snap_daily_min_c": 0.0}
    assert all(lab is None for lab in _labels_by_day(out)[: len(REFERENCE)])
    assert _labels_by_day(out)[len(REFERENCE):] == [
        None, None, None, "heatwave", "heatwave", None, "cold_snap", "cold_snap", None, None, None,
    ]


def test_thresholds_ignore_rows_outside_the_reference():
    f = _daily_temps("2022-07-01", REFERENCE + [10] * 10)
    ref = np.arange(len(f)) < 24 * len(REFERENCE)
    before = regime_thresholds(f, ref)
    f.loc[~ref, "temp_c"] = 100.0  # a scorching test period must not move them
    assert regime_thresholds(f, ref) == before


def test_holiday_is_padded_by_a_day_and_wins_over_heatwave():
    # 2022-07-04 is a holiday inside a 4-day heat run.
    test = [10, 25, 25, 25, 25, 10, 10]  # 2022-07-21 .. 2022-07-27 after 20 ref days
    f = _daily_temps("2022-07-01", REFERENCE + test, holidays=("2022-07-23",))
    ref = np.arange(len(f)) < 24 * len(REFERENCE)
    out, _ = tag_regimes(f, ref)
    # 07-22 .. 07-24 are holiday (07-23 +- 1), 07-25 stays heatwave.
    assert _labels_by_day(out)[len(REFERENCE):] == [None, "holiday", "holiday", "holiday", "heatwave", None, None]


def test_missing_day_breaks_a_run():
    # Hot days on either side of a day that is absent from the data: once the
    # gap is dropped the two hot days sit next to each other in the frame, but
    # they are not consecutive calendar days, so they are not a heatwave.
    f = _daily_temps("2022-07-01", REFERENCE + [10, 25, 10, 25, 10])
    local_day = f["timestamp"].dt.tz_convert(LOCAL_TZ).dt.date
    missing = date(2022, 7, 1) + timedelta(days=len(REFERENCE) + 2)
    f = f.loc[local_day != missing].reset_index(drop=True)
    ref = np.arange(len(f)) < 24 * len(REFERENCE)

    out, _ = tag_regimes(f, ref)
    assert "heatwave" not in set(out["event_flag"].dropna())


def test_no_temperature_only_holidays_are_labelled():
    f = _hourly("2022-07-01", 5)
    local_day = f["timestamp"].dt.tz_convert(LOCAL_TZ).dt.date
    f["is_holiday"] = local_day == date(2022, 7, 4)
    out, thr = tag_regimes(f, np.ones(len(f), dtype=bool))
    assert thr == {"heatwave_daily_max_c": None, "cold_snap_daily_min_c": None}
    assert set(out["event_flag"].dropna()) == {"holiday"}
