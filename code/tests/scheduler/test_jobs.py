from __future__ import annotations

import pandas as pd

from cuad.scheduler.jobs import Job, duration_h, generate_synthetic_jobs, slack_h


def _job(energy: float, power: float, e_start: str, deadline: str) -> Job:
    return Job("j", energy, pd.Timestamp(e_start, tz="UTC"), pd.Timestamp(deadline, tz="UTC"), power)


def test_duration_rounds_up():
    # 10 kWh at 3 kW -> 3.33 h -> 4 whole hours
    assert duration_h(_job(10.0, 3.0, "2024-01-01T00", "2024-01-02T00")) == 4
    # exact division -> no rounding
    assert duration_h(_job(6.0, 3.0, "2024-01-01T00", "2024-01-02T00")) == 2


def test_slack_positive_and_negative():
    # window 5h, duration 2h -> slack 3
    loose = _job(4.0, 2.0, "2024-01-01T00", "2024-01-01T05")
    assert duration_h(loose) == 2
    assert slack_h(loose) == 3
    # window 1h, duration 2h -> slack -1 (infeasible)
    tight = _job(4.0, 2.0, "2024-01-01T00", "2024-01-01T01")
    assert slack_h(tight) == -1


def test_generate_synthetic_jobs_are_feasible_and_deterministic():
    jobs = generate_synthetic_jobs(6)
    assert len(jobs) == 6
    assert all(isinstance(j, Job) for j in jobs)
    assert all(slack_h(j) >= 0 for j in jobs)  # synthetic jobs always fit their window
    again = generate_synthetic_jobs(6)
    assert [j.job_id for j in jobs] == [j.job_id for j in again]
    assert [j.energy_kwh for j in jobs] == [j.energy_kwh for j in again]
