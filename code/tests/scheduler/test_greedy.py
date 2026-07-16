from __future__ import annotations

import pandas as pd
import pytest

from cuad.scheduler.greedy import fifo_baseline, schedule
from cuad.scheduler.jobs import Job


def _carbon(values: list[float], start: str = "2024-01-01T00") -> pd.Series:
    idx = pd.date_range(start=start, periods=len(values), freq="h", tz="UTC")
    return pd.Series(values, index=idx, name="carbon")


def _job(job_id: str, energy: float, power: float, e_start: str, deadline: str) -> Job:
    return Job(job_id, energy, pd.Timestamp(e_start, tz="UTC"), pd.Timestamp(deadline, tz="UTC"), power)


def test_schedule_finds_cheap_valley_and_beats_fifo():
    # 24h series: cheap valley at hours 2-5 (100 gCO2/kWh), expensive elsewhere (500)
    vals = [500.0] * 24
    for h in range(2, 6):
        vals[h] = 100.0
    carbon = _carbon(vals)
    # 4h job at 1 kW; window 00:00-12:00 spans both the peak and the valley
    job = _job("ev", 4.0, 1.0, "2024-01-01T00", "2024-01-01T12")

    out = schedule([job], carbon)
    assert out["infeasible"] == []
    assert out["assignments"]["ev"] == pd.Timestamp("2024-01-01T02", tz="UTC")  # start of valley
    assert out["total_gco2"] == 400.0  # 4h * 1kW * 100

    fifo = fifo_baseline([job], carbon)
    # fifo runs 00:00-04:00 -> 500 + 500 + 100 + 100 = 1200
    assert fifo["total_gco2"] == 1200.0
    assert out["total_gco2"] < fifo["total_gco2"]  # greedy minimises carbon


def test_infeasible_deadline_before_duration():
    carbon = _carbon([100.0] * 24)
    # needs 3h but window is only 1h
    job = _job("tight", 3.0, 1.0, "2024-01-01T00", "2024-01-01T01")
    out = schedule([job], carbon)
    assert out["assignments"] == {}
    assert out["infeasible"] == ["tight"]
    assert out["total_gco2"] == 0.0


def test_infeasible_window_outside_carbon_series():
    carbon = _carbon([100.0] * 6)  # covers 00:00-05:00 only
    # job window 10:00-20:00 lies entirely outside the carbon series
    job = _job("late", 2.0, 1.0, "2024-01-01T10", "2024-01-01T20")
    out = schedule([job], carbon)  # must not crash
    assert out["infeasible"] == ["late"]
    assert "late" not in out["assignments"]


def test_misaligned_start_raises_not_silently_infeasible():
    carbon = _carbon([100.0] * 24)  # on-the-hour grid
    # :30 earliest_start can never match an on-the-hour index -> must fail loud
    job = _job("halfhour", 2.0, 1.0, "2024-01-01T00:30", "2024-01-01T12")
    with pytest.raises(ValueError, match="aligned"):
        schedule([job], carbon)


def test_duplicate_carbon_index_raises():
    idx = pd.to_datetime(["2024-01-01T00", "2024-01-01T00", "2024-01-01T01"], utc=True)
    carbon = pd.Series([100.0, 100.0, 100.0], index=idx, name="carbon")
    job = _job("j", 1.0, 1.0, "2024-01-01T00", "2024-01-01T03")
    with pytest.raises(ValueError, match="duplicate"):
        schedule([job], carbon)


def test_multi_job_known_placements():
    # cheap valley at hours 6-9 (50), rest 400
    vals = [400.0] * 24
    for h in range(6, 10):
        vals[h] = 50.0
    carbon = _carbon(vals)
    job_a = _job("a", 2.0, 1.0, "2024-01-01T00", "2024-01-01T02")   # slack 0 -> forced to 00:00
    job_b = _job("b", 2.0, 1.0, "2024-01-01T00", "2024-01-01T12")   # loose -> reaches the valley

    out = schedule([job_a, job_b], carbon)
    assert out["infeasible"] == []
    assert out["assignments"]["a"] == pd.Timestamp("2024-01-01T00", tz="UTC")
    assert out["assignments"]["b"] == pd.Timestamp("2024-01-01T06", tz="UTC")
    assert out["total_gco2"] == 900.0  # a: 2*400=800, b: 2*50=100
