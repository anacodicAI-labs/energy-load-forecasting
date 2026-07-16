"""Greedy carbon-aware scheduler.

Assumptions (v1):
- Resolution: carbon intensity is hourly, so jobs schedule on whole-hour slots.
- Non-preemptible: each job runs as one contiguous block, never split.
- No shared-capacity constraint: jobs may overlap in the same hour. This is a
  known simplification; a per-hour capacity limit is left for a later version.
- Placement cost for a start hour is the sum over the job's duration hours of
  power_kw * carbon[hour], i.e. kWh-weighted gCO2.

Notes on what v1 is:
- Exhaustive per-job optimal, not a heuristic. With no shared-capacity
  constraint the jobs never interact, so placing each at its own cheapest
  feasible slot is the global optimum. The ascending-slack sort therefore has
  no effect on the v1 result; it is scaffolding for a future capacity-aware
  version where it becomes the actual greedy heuristic.
- The cost model bills ceil(energy_kwh / power_kw) whole hours at full power_kw,
  so a job whose energy is not a whole multiple of power_kw slightly overcounts
  its final partial hour. schedule() and fifo_baseline() use the same
  convention, so the greedy-vs-fifo comparison stays fair; only the absolute
  total_gco2 is a small overestimate.

schedule() sorts jobs by ascending slack (tightest window first) and gives each
the lowest-cost feasible start. fifo_baseline() ignores carbon and places each
job at its earliest start; it is the naive control for the Task 7 comparison.
"""
from __future__ import annotations

import pandas as pd

from cuad.scheduler.jobs import Job, duration_h, slack_h


def _assert_on_grid(ts: pd.Timestamp, origin: pd.Timestamp, job_id: str, field: str) -> None:
    """Raise if ts is not on the carbon series' hourly grid (fail loud, not silent)."""
    try:
        offset = ts - origin
    except TypeError as exc:  # tz-naive vs tz-aware, or otherwise incomparable
        raise ValueError(
            f"job {job_id} {field} {ts} is not comparable to the carbon index (check timezone)"
        ) from exc
    if offset % pd.Timedelta(hours=1) != pd.Timedelta(0):
        raise ValueError(
            f"job {job_id} {field} {ts} is not aligned to the carbon series hourly grid"
        )


def _check_inputs(jobs: list[Job], carbon: pd.Series) -> None:
    """Reject inputs that would otherwise fail silently or with a cryptic error."""
    if not carbon.index.is_unique:
        raise ValueError("carbon index has duplicate timestamps; expected a unique hourly grid")
    origin = carbon.index[0]
    for job in jobs:
        _assert_on_grid(job.earliest_start, origin, job.job_id, "earliest_start")
        _assert_on_grid(job.deadline, origin, job.job_id, "deadline")


def _window_cost(job: Job, carbon: pd.Series, start: pd.Timestamp, dur: int) -> float | None:
    """kWh-weighted gCO2 of running the job for dur hours from start.

    Returns None when the carbon series does not cover the whole window.
    """
    cost = 0.0
    for h in range(dur):
        hour = start + pd.Timedelta(hours=h)
        if hour not in carbon.index:
            return None
        cost += job.power_kw * float(carbon.loc[hour])
    return cost


def _best_placement(job: Job, carbon: pd.Series) -> tuple[pd.Timestamp, float] | None:
    """Lowest-cost feasible start for the job, or None if none exists."""
    if slack_h(job) < 0:
        return None
    dur = duration_h(job)
    last_start = job.deadline - pd.Timedelta(hours=dur)
    best_start: pd.Timestamp | None = None
    best_cost: float | None = None
    start = job.earliest_start
    while start <= last_start:
        cost = _window_cost(job, carbon, start, dur)
        if cost is not None and (best_cost is None or cost < best_cost):
            best_cost = cost
            best_start = start
        start += pd.Timedelta(hours=1)
    if best_start is None or best_cost is None:
        return None
    return best_start, best_cost


def schedule(jobs: list[Job], carbon: pd.Series) -> dict:
    """Greedy carbon-minimising placement.

    Returns a dict with keys:
        assignments: job_id -> chosen start Timestamp
        total_gco2:  summed kWh-weighted gCO2 of the placed jobs
        infeasible:  job_ids with no feasible slot (skipped, never fatal)
    """
    _check_inputs(jobs, carbon)
    assignments: dict[str, pd.Timestamp] = {}
    infeasible: list[str] = []
    total = 0.0
    for job in sorted(jobs, key=slack_h):  # tightest window first
        best = _best_placement(job, carbon)
        if best is None:
            infeasible.append(job.job_id)
            continue
        start, cost = best
        assignments[job.job_id] = start
        total += cost
    return {"assignments": assignments, "total_gco2": float(total), "infeasible": infeasible}


# TODO(Task 7): greedy and fifo may mark different jobs infeasible; compare over the shared placed set in the simulation.
def fifo_baseline(jobs: list[Job], carbon: pd.Series) -> dict:
    """Naive control: place every feasible job at its earliest_start, ignoring carbon.

    Same return shape as schedule(); the comparison baseline for Task 7.
    """
    _check_inputs(jobs, carbon)
    assignments: dict[str, pd.Timestamp] = {}
    infeasible: list[str] = []
    total = 0.0
    for job in jobs:
        if slack_h(job) < 0:
            infeasible.append(job.job_id)
            continue
        cost = _window_cost(job, carbon, job.earliest_start, duration_h(job))
        if cost is None:
            infeasible.append(job.job_id)
            continue
        assignments[job.job_id] = job.earliest_start
        total += cost
    return {"assignments": assignments, "total_gco2": float(total), "infeasible": infeasible}
