from __future__ import annotations

import json
import pathlib

import pandas as pd

from cuad.scheduler.adapters import acn_to_jobs, nrel_to_jobs
from cuad.scheduler.jobs import Job, duration_h, slack_h

FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "nrel_hvac_sample.parquet"
ACN_FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "acn_sessions_sample.json"
AL_STD_OFFSET = -6  # US Central Standard Time; ResStock uses standard time year round


def _load() -> pd.DataFrame:
    return pd.read_parquet(FIXTURE)


def _load_acn() -> list[dict]:
    return json.loads(ACN_FIXTURE.read_text())


def test_returns_jobs_from_real_fixture():
    jobs, run_hours = nrel_to_jobs(_load(), utc_offset_hours=AL_STD_OFFSET, building_id="al1")
    assert len(jobs) > 0
    assert all(isinstance(j, Job) for j in jobs)
    assert all(j.job_id.startswith("al1_") for j in jobs)
    assert set(run_hours) == {j.job_id for j in jobs}  # one observed hour per job


def test_all_jobs_feasible_and_one_hour_blocks():
    jobs, _ = nrel_to_jobs(_load(), utc_offset_hours=AL_STD_OFFSET, flex_hours=2)
    for j in jobs:
        assert duration_h(j) == 1               # power = energy/1h -> exactly one hour
        assert slack_h(j) == 2 * 2              # window slack == 2 * flex_hours
        assert slack_h(j) >= 0                  # never infeasible


def test_magnitudes_are_physically_plausible():
    # A residential HVAC hour is well under 50 kW and a fraction of a kWh to a few kWh.
    jobs, _ = nrel_to_jobs(_load(), utc_offset_hours=AL_STD_OFFSET)
    for j in jobs:
        assert 0.0 < j.power_kw < 50.0
        assert 0.0 < j.energy_kwh < 50.0
    assert max(j.energy_kwh for j in jobs) > 1.0  # the hot afternoon hours are real load


def test_timestamps_are_utc_on_the_hourly_grid():
    jobs, _ = nrel_to_jobs(_load(), utc_offset_hours=AL_STD_OFFSET)
    for j in jobs:
        assert str(j.earliest_start.tz) == "UTC"
        assert str(j.deadline.tz) == "UTC"
        assert j.earliest_start.minute == 0 and j.earliest_start.second == 0
        assert j.deadline.minute == 0 and j.deadline.second == 0


def test_run_hour_is_observed_hour_independent_of_flex():
    # The observed run hour is the block's own hour, and does NOT move with flex.
    j0, rh0 = nrel_to_jobs(_load(), utc_offset_hours=AL_STD_OFFSET, flex_hours=0)
    j6, rh6 = nrel_to_jobs(_load(), utc_offset_hours=AL_STD_OFFSET, flex_hours=6)
    assert rh0 == rh6                                   # baseline hour is flex-independent
    for j in j0:
        # at flex 0 the window collapses to the single observed hour
        assert rh0[j.job_id] == j.earliest_start
    by_id = {j.job_id: j for j in j6}
    for jid, hour in rh6.items():
        # earliest_start = hour - flex_hours, so hour = earliest_start + 6h
        assert hour == by_id[jid].earliest_start + pd.Timedelta(hours=6)


def test_flex_hours_widens_the_window():
    tight, _ = nrel_to_jobs(_load(), utc_offset_hours=AL_STD_OFFSET, flex_hours=0)
    loose, _ = nrel_to_jobs(_load(), utc_offset_hours=AL_STD_OFFSET, flex_hours=4)
    assert all(slack_h(j) == 0 for j in tight)
    assert all(slack_h(j) == 8 for j in loose)
    # same hours qualify either way; only the window changes
    assert len(tight) == len(loose)


def test_min_kwh_drops_near_zero_hours():
    low, _ = nrel_to_jobs(_load(), utc_offset_hours=AL_STD_OFFSET, min_kwh=0.05)
    high, _ = nrel_to_jobs(_load(), utc_offset_hours=AL_STD_OFFSET, min_kwh=1.0)
    assert len(high) < len(low)              # a higher floor keeps only the big hours
    assert all(j.energy_kwh > 1.0 for j in high)


def test_deterministic():
    a, _ = nrel_to_jobs(_load(), utc_offset_hours=AL_STD_OFFSET)
    b, _ = nrel_to_jobs(_load(), utc_offset_hours=AL_STD_OFFSET)
    assert [j.job_id for j in a] == [j.job_id for j in b]
    assert [j.energy_kwh for j in a] == [j.energy_kwh for j in b]


# --- ACN-Data EV sessions -------------------------------------------------


def _session(
    *,
    connect: str | None = "Mon, 01 Jan 2024 00:00:00 GMT",
    done: str | None = "Mon, 01 Jan 2024 04:00:00 GMT",
    disconnect: str | None = "Mon, 01 Jan 2024 10:00:00 GMT",
    kwh: float | None = 8.0,
    session_id: str = "s1",
) -> dict:
    return {
        "sessionID": session_id,
        "connectionTime": connect,
        "doneChargingTime": done,
        "disconnectTime": disconnect,
        "kWhDelivered": kwh,
    }


def test_acn_returns_jobs_from_real_fixture():
    jobs = acn_to_jobs(_load_acn())
    assert len(jobs) > 0
    assert all(isinstance(j, Job) for j in jobs)
    # Real data has sub-hour sessions that flooring drops, so not every session
    # becomes a job.
    assert len(jobs) < len(_load_acn())


def test_acn_jobs_feasible_utc_on_grid():
    for j in acn_to_jobs(_load_acn()):
        assert slack_h(j) >= 0                       # never infeasible
        assert str(j.earliest_start.tz) == "UTC"
        assert str(j.deadline.tz) == "UTC"
        assert j.earliest_start.minute == 0 and j.earliest_start.second == 0
        assert j.deadline.minute == 0 and j.deadline.second == 0


def test_acn_magnitudes_plausible():
    # ACN Level-2 EVSEs cap near ~7 kW; energy is a few to tens of kWh.
    for j in acn_to_jobs(_load_acn()):
        assert 0.0 < j.power_kw < 25.0
        assert 0.0 < j.energy_kwh < 200.0


def test_acn_power_from_charge_interval_and_floored_deadline():
    # 8 kWh delivered over a 4h charge -> 2 kW; window floors to [00:00, 10:00].
    (j,) = acn_to_jobs([_session()])
    assert j.power_kw == 2.0
    assert duration_h(j) == 4                         # ceil(8 / 2)
    assert j.earliest_start == pd.Timestamp("2024-01-01T00", tz="UTC")
    assert j.deadline == pd.Timestamp("2024-01-01T10", tz="UTC")


def test_acn_deadline_is_floored_not_ceiled():
    # disconnect at 10:45 must floor DOWN to 10:00, never up to 11:00.
    (j,) = acn_to_jobs([_session(disconnect="Mon, 01 Jan 2024 10:45:00 GMT")])
    assert j.deadline == pd.Timestamp("2024-01-01T10", tz="UTC")


def test_acn_drop_reasons():
    # each bad session must be dropped, not placed
    assert acn_to_jobs([_session(kwh=0.0)]) == []                 # zero energy
    assert acn_to_jobs([_session(kwh=None)]) == []                # missing energy
    assert acn_to_jobs([_session(done=None)]) == []               # no power basis
    assert acn_to_jobs([_session(disconnect=None)]) == []         # no deadline
    # doneChargingTime before connectionTime -> charge interval <= 0
    assert acn_to_jobs([_session(done="Sun, 31 Dec 2023 23:00:00 GMT")]) == []
    # connect 10:50, disconnect 10:55 both floor to 10:00 -> zero-hour window
    subhour = _session(
        connect="Mon, 01 Jan 2024 10:50:00 GMT",
        done="Mon, 01 Jan 2024 10:53:00 GMT",
        disconnect="Mon, 01 Jan 2024 10:55:00 GMT",
        kwh=1.0,
    )
    assert acn_to_jobs([subhour]) == []


def test_acn_deterministic():
    a = acn_to_jobs(_load_acn())
    b = acn_to_jobs(_load_acn())
    assert [j.job_id for j in a] == [j.job_id for j in b]
    assert [j.power_kw for j in a] == [j.power_kw for j in b]
