from __future__ import annotations

import pandas as pd
import pytest

from cuad.scheduler.greedy import (
    fifo_baseline,
    schedule,
    schedule_optimal,
    schedule_preemptible,
)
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


def test_nan_carbon_hour_is_not_a_valid_placement():
    # carbon_intensity() returns NaN for a zero-generation hour. A NaN in the
    # job's first feasible hour must not pin it there; the job should move to the
    # first priceable hour instead.
    vals = [float("nan")] + [100.0] * 5  # 00:00 is NaN, 01:00-05:00 = 100
    carbon = _carbon(vals)
    job = _job("j", 1.0, 1.0, "2024-01-01T00", "2024-01-01T06")  # dur 1h, wide window
    out = schedule([job], carbon)
    assert out["assignments"]["j"] != pd.Timestamp("2024-01-01T00", tz="UTC")
    assert out["assignments"]["j"] == pd.Timestamp("2024-01-01T01", tz="UTC")
    assert out["infeasible"] == []


def test_capacity_cap_prevents_pileup_in_cheap_hour():
    # one cheap hour at 03:00 (10), everything else expensive (100)
    vals = [100.0] * 6
    vals[3] = 10.0
    carbon = _carbon(vals)
    cheap = pd.Timestamp("2024-01-01T03", tz="UTC")
    # three identical 1h jobs, each 4 kW, all able to reach the cheap hour
    jobs = [_job(j, 4.0, 4.0, "2024-01-01T00", "2024-01-01T06") for j in ("a", "b", "c")]

    # without a cap the current behavior piles all three into the cheap hour
    uncapped = schedule(jobs, carbon)
    assert all(s == cheap for s in uncapped["assignments"].values())

    # with a 10 kW cap only two 4 kW jobs fit there (8 <= 10 < 12); the third must move
    out = schedule(jobs, carbon, capacity_kw=10.0)
    at_cheap = [jid for jid, s in out["assignments"].items() if s == cheap]
    assert len(at_cheap) == 2
    assert len(out["assignments"]) == 3      # third still placed, just in a costlier hour
    assert out["infeasible"] == []


def test_capacity_infeasible_job_falls_back_to_baseline_hour():
    # two 4 kW jobs both pinned (slack 0) to the SAME single hour; a 4 kW cap fits one.
    # The loser has no other feasible hour, so it must fall back to its baseline hour
    # and be charged full carbon there (it runs, it just gets no benefit).
    carbon = _carbon([10.0, 10.0, 10.0])
    pinned = pd.Timestamp("2024-01-01T00", tz="UTC")
    a = _job("a", 4.0, 4.0, "2024-01-01T00", "2024-01-01T01")
    b = _job("b", 4.0, 4.0, "2024-01-01T00", "2024-01-01T01")
    baseline = {"a": pinned, "b": pinned}

    out = schedule([a, b], carbon, capacity_kw=4.0, baseline_hours=baseline)
    assert out["assignments"]["a"] == pinned
    assert out["assignments"]["b"] == pinned          # ran anyway, at its baseline hour
    assert out["fallback"] == {"b": "capacity"}       # distinct cause preserved
    assert out["capacity_infeasible"] == ["b"]
    assert out["unaccountable"] == []
    assert out["total_gco2"] == 4.0 * 10.0 + 4.0 * 10.0  # both billed full carbon


def test_baseline_floor_keeps_job_home_when_shift_would_be_dirtier():
    # cheap hour 0; an earlier pinned job consumes it, so the only feasible slot
    # left for the second job is a DIRTIER hour. The floor must keep it at its
    # baseline hour (zero benefit) rather than move it somewhere worse than doing
    # nothing.
    carbon = _carbon([10.0, 100.0, 100.0])
    h0 = pd.Timestamp("2024-01-01T00", tz="UTC")
    a = _job("a", 4.0, 4.0, "2024-01-01T00", "2024-01-01T01")  # slack 0 -> pins hour 0
    b = _job("b", 4.0, 4.0, "2024-01-01T00", "2024-01-01T02")  # baseline hour 0, could reach hour 1
    baseline = {"a": h0, "b": h0}

    out = schedule([a, b], carbon, capacity_kw=4.0, baseline_hours=baseline)
    assert out["assignments"]["a"] == h0
    assert out["assignments"]["b"] == h0              # stayed home, not pushed to the dirty hour
    assert out["fallback"]["b"] == "no_improvement"
    assert "b" not in out["shifted"]
    assert "b" not in out["infeasible"]               # it had a feasible slot; it just wasn't worth it
    assert out["total_gco2"] == 4.0 * 10.0 + 4.0 * 10.0  # b billed at baseline (10), not the dirty hour (100)


def test_unpriceable_baseline_is_unaccountable_and_loud():
    # a job whose window (and baseline hour) lie entirely outside the carbon series
    # cannot be priced even at baseline: it is genuinely unaccountable, reported apart.
    carbon = _carbon([100.0] * 6)  # covers 00:00-05:00 only
    late = _job("late", 2.0, 1.0, "2024-01-01T10", "2024-01-01T20")
    baseline = {"late": pd.Timestamp("2024-01-01T10", tz="UTC")}

    out = schedule([late], carbon, baseline_hours=baseline)
    assert out["assignments"] == {}
    assert out["unaccountable"] == ["late"]
    assert "late" in out["infeasible"]
    assert out["fallback"] == {}


def test_optimal_matches_greedy_uncapped():
    # MANDATORY: with no cap, jobs never interact, so greedy is provably optimal.
    # schedule_optimal() must return an IDENTICAL total to schedule().
    vals = [400.0] * 24
    for hh in range(6, 10):
        vals[hh] = 50.0
    carbon = _carbon(vals)
    jobs = [
        _job("a", 2.0, 1.0, "2024-01-01T00", "2024-01-01T02"),  # slack 0, pinned
        _job("b", 2.0, 1.0, "2024-01-01T00", "2024-01-01T12"),  # loose
        _job("c", 3.0, 1.0, "2024-01-01T00", "2024-01-01T12"),  # 3h block
    ]
    base = {j.job_id: j.earliest_start for j in jobs}
    g = schedule(jobs, carbon, baseline_hours=base)
    o = schedule_optimal(jobs, carbon, baseline_hours=base)
    assert o["total_gco2"] == g["total_gco2"]


def test_optimal_beats_greedy_when_cap_binds():
    # cap binds: greedy's tightest-first pick sends A into the contested cheap hour,
    # forcing B onto a very dirty hour. The optimal swap (A to its own cheap-ish hour,
    # B into the cheap hour) is strictly better.
    carbon = _carbon([5.0, 1.0, 100.0])          # h0=5, h1=1 (contested), h2=100
    A = _job("A", 1.0, 1.0, "2024-01-01T00", "2024-01-01T02")  # hour 0 or 1
    B = _job("B", 1.0, 1.0, "2024-01-01T01", "2024-01-01T03")  # hour 1 or 2
    base = {"A": pd.Timestamp("2024-01-01T00", tz="UTC"),
            "B": pd.Timestamp("2024-01-01T02", tz="UTC")}
    g = schedule([A, B], carbon, capacity_kw=1.0, baseline_hours=base)
    o = schedule_optimal([A, B], carbon, capacity_kw=1.0, baseline_hours=base)
    assert g["total_gco2"] == 101.0   # greedy: A->h1 (1), B->h2 (100)
    assert o["total_gco2"] == 6.0     # optimal: A->h0 (5), B->h1 (1)
    assert o["total_gco2"] < g["total_gco2"]


def test_preemptible_beats_contiguous_across_split_valley():
    # two cheap hours (0 and 2) straddle a dirty hour (1). A 2h job must take a
    # contiguous block (cheap+dirty) when non-preemptible, but can grab both cheap
    # hours when preemptible.
    carbon = _carbon([1.0, 100.0, 1.0])
    job = _job("j", 2.0, 1.0, "2024-01-01T00", "2024-01-01T03")  # 2h, window hours 0..2
    base = {"j": pd.Timestamp("2024-01-01T00", tz="UTC")}
    contig = schedule_optimal([job], carbon, baseline_hours=base)
    preempt = schedule_preemptible([job], carbon, baseline_hours=base)
    assert contig["total_gco2"] == 101.0   # best contiguous 2h block = 1 + 100
    assert preempt["total_gco2"] == 2.0     # hours 0 and 2, both cheap
    assert preempt["total_gco2"] < contig["total_gco2"]
    assert sorted(preempt["assignments"]["j"]) == [
        pd.Timestamp("2024-01-01T00", tz="UTC"),
        pd.Timestamp("2024-01-01T02", tz="UTC"),
    ]


def test_preemptible_equals_contiguous_for_one_hour_jobs():
    # a 1h job has nothing to split, so preemptible must equal non-preemptible.
    carbon = _carbon([5.0, 1.0, 3.0])
    job = _job("a", 1.0, 1.0, "2024-01-01T00", "2024-01-01T03")
    base = {"a": pd.Timestamp("2024-01-01T00", tz="UTC")}
    c = schedule_optimal([job], carbon, baseline_hours=base)
    p = schedule_preemptible([job], carbon, baseline_hours=base)
    assert p["total_gco2"] == c["total_gco2"] == 1.0  # both pick the cheap hour 1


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
