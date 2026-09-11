"""Phase B: optimal (carbon-minimising) vs do-nothing scheduling over real EIA carbon.

Framing: the carbon-aware arm is OPTIMAL, not "greedy". greedy.py's own docstring
notes that with no shared-capacity constraint the jobs never interact, so placing
each at its own cheapest feasible slot is the per-job global optimum and the slack
sort has no effect. So this measures optimal vs a do-nothing baseline.

The do-nothing baseline differs by workload, on purpose:
- EV : earliest_start is a real plug-in time, so "run at earliest_start" is the
       honest do-nothing (FIFO) placement.
- HVAC: the honest do-nothing is the hour the load ACTUALLY ran in the NREL data
       (nrel_to_jobs returns that as run_hours). It must NOT be priced at
       earliest_start, because earliest_start = hour - flex_hours drifts earlier
       as flex_hours grows, which would move the control arm.

Workloads:
- EV  : real ACN-Data caltech sessions, connect Jul 14-20 2019.
- HVAC: NREL ResStock Alabama building, native Jul 2018, shifted +364 days to
        Jul 2019 (keeps season AND weekday: Sun 2018-07-15 -> Sun 2019-07-14).
- Carbon: real EIA ISO-NE fuel mix -> carbon_intensity(), with buffer so no job
        edge falls off the series at any flex level.

LIMITATION (stated, not worked around): HVAC load is driven by 2018 weather but
priced against 2019 grid carbon (EIA's ISO-NE hourly fuel-type series does not
reach back to Jul 2018). EV (California), HVAC (Alabama) and carbon (New England)
are geographically mismatched; this is a methods demonstration, not a deployment.
"""
from __future__ import annotations

import json
from collections import Counter
from datetime import date
from pathlib import Path

import pandas as pd

from cuad.carbon.intensity import carbon_intensity
from cuad.config.settings import get_settings
from cuad.data.sources.eia import _respondent
from cuad.data.sources.eia_fuel_mix import _read_provenance, fetch_eia_fuel_mix
from cuad.scheduler.adapters import acn_to_jobs, nrel_to_jobs
from cuad.scheduler.greedy import _window_cost, schedule
from cuad.scheduler.jobs import Job, duration_h, slack_h

NREL_WEEK = Path("data/raw/nrel/bldg1_AL_week.parquet")
EV_WEEK = Path("data/raw/acn/caltech_2019-07-14_2019-07-20.json")
FLEX_SWEEP = (0, 1, 2, 4, 6)
REDATE = pd.Timedelta(days=364)  # 52 weeks: preserves season and weekday


def load_carbon(start: date, end: date, region: str = "ISO-NE") -> pd.Series:
    """Real EIA carbon intensity for a region. Raise and stop if it fell back to synthetic."""
    s = get_settings()
    raw = Path("data/raw")
    mix = fetch_eia_fuel_mix(start, end, region=region, raw_dir=raw, api_key=s.eia_api_key)
    cache = raw / "eia" / f"fuelmix_{_respondent(region)}_{start}_{end}.csv"
    prov = _read_provenance(cache)
    if prov != "eia":
        raise SystemExit(
            f"REFUSING to report CO2: carbon cache {cache} provenance is {prov!r}, not real "
            "EIA. It fell back to synthetic; fix the fetch before quoting a number."
        )
    return carbon_intensity(mix)


def build_ev(path: Path) -> tuple[list[Job], dict[str, pd.Timestamp]]:
    """EV jobs; do-nothing baseline = each job's earliest_start (real plug-in time)."""
    jobs = acn_to_jobs(json.loads(path.read_text()))
    baseline = {j.job_id: j.earliest_start for j in jobs}
    return jobs, baseline


def build_hvac(nrel_path: Path, flex_hours: int) -> tuple[list[Job], dict[str, pd.Timestamp]]:
    """HVAC jobs re-dated +364d; do-nothing baseline = the observed run hour."""
    df = pd.read_parquet(nrel_path).copy()
    df["timestamp"] = df["timestamp"] + REDATE
    return nrel_to_jobs(df, utc_offset_hours=-6, flex_hours=flex_hours)  # (jobs, run_hours)


def _classify_unplaced(job: Job, carbon: pd.Series) -> str:
    """Why a job could not be placed: 'infeasible_window' or 'nan_carbon'."""
    if slack_h(job) < 0:
        return "infeasible_window"
    dur = duration_h(job)
    last = job.deadline - pd.Timedelta(hours=dur)
    start = job.earliest_start
    any_covered = False
    while start <= last:
        hrs = [start + pd.Timedelta(hours=h) for h in range(dur)]
        if all(h in carbon.index for h in hrs):
            any_covered = True
            if not any(pd.isna(carbon.loc[h]) for h in hrs):
                return "placeable"
        start += pd.Timedelta(hours=1)
    return "nan_carbon" if any_covered else "infeasible_window"


def evaluate(jobs: list[Job], carbon: pd.Series, baseline_hours: dict[str, pd.Timestamp]) -> dict:
    """Optimal vs do-nothing baseline, compared over the shared placed set."""
    opt = schedule(jobs, carbon)
    opt_a = opt["assignments"]
    by_id = {j.job_id: j for j in jobs}

    base_a: dict[str, pd.Timestamp] = {}
    for j in jobs:
        if slack_h(j) < 0:
            continue
        bh = baseline_hours[j.job_id]
        if _window_cost(j, carbon, bh, duration_h(j)) is not None:
            base_a[j.job_id] = bh

    shared = set(opt_a) & set(base_a)

    def cost(job: Job, start: pd.Timestamp) -> float:
        c = _window_cost(job, carbon, start, duration_h(job))
        return float(c) if c is not None else float("nan")

    rows = [
        (cost(by_id[jid], opt_a[jid]), cost(by_id[jid], base_a[jid]), slack_h(by_id[jid]))
        for jid in shared
    ]

    def agg(sub: list) -> tuple[float, float, float]:
        b = sum(r[1] for r in sub)
        o = sum(r[0] for r in sub)
        return b, o, b - o

    causes = Counter(_classify_unplaced(by_id[jid], carbon) for jid in opt["infeasible"])
    return {
        "n_jobs": len(jobs),
        "placed_opt": len(opt_a),
        "placed_base": len(base_a),
        "shared": len(shared),
        "unplaced_infeasible": causes.get("infeasible_window", 0),
        "unplaced_nan": causes.get("nan_carbon", 0),
        "all": agg(rows),
        "movable": agg([r for r in rows if r[2] >= 1]),
        "n_movable": sum(1 for r in rows if r[2] >= 1),
        "n_pinned": sum(1 for r in rows if r[2] == 0),
        "pinned_delta": agg([r for r in rows if r[2] == 0])[2],
    }


def _pct(delta: float, base: float) -> str:
    return f"{(delta / base * 100.0):5.2f}%" if base else " 0.00%"


def sweep_header() -> None:
    print(f"{'flex':>4} {'placed':>6} {'base_gCO2':>11} {'opt_gCO2':>11} {'saved':>9} "
          f"{'%all':>7} {'%movable':>9}")


def sweep_row(flex: int, e: dict) -> None:
    b, o, d = e["all"]
    bm, _, dm = e["movable"]
    print(f"{flex:>4} {e['shared']:>6} {b:>11.1f} {o:>11.1f} {d:>9.1f} "
          f"{_pct(d, b):>7} {_pct(dm, bm):>9}")


def main() -> None:
    # --- verification on the ORIGINAL 3-day window (check b: EV must be unchanged) ---
    print("=== VERIFICATION (3-day window, checks the fix did not move EV) ===")
    carbon3 = load_carbon(date(2019, 7, 13), date(2019, 7, 19))
    ev3, ev3_base = build_ev(Path("data/raw/acn/caltech_2019-07-14_2019-07-16.json"))
    v = evaluate(ev3, carbon3, ev3_base)
    b, o, d = v["all"]
    print(f"EV 3-day: shared={v['shared']}  base={b:.1f}  opt={o:.1f}  saved={d:.1f}  "
          f"(expected 79 / 283840.1 / 278588.8 / 5251.3)")

    # --- WEEK headline ---
    carbon = load_carbon(date(2019, 7, 12), date(2019, 7, 23))
    print(f"\ncarbon (week): provenance=eia  hours={len(carbon)}  gCO2/kWh "
          f"min={carbon.min():.1f} median={carbon.median():.1f} max={carbon.max():.1f}  "
          f"NaN_hours={int(carbon.isna().sum())}  spread={carbon.max() - carbon.min():.1f}")

    # EV-only, same jobs, two carbon signals side by side. CAISO is the grid the
    # Caltech cars actually sit on; ISO-NE is kept for comparison, not replaced.
    ev, ev_base = build_ev(EV_WEEK)
    caiso = load_carbon(date(2019, 7, 12), date(2019, 7, 23), region="CAISO")

    print("\n=== EV-only: ISO-NE vs CAISO (ACN caltech, Jul 14-20 2019) ===")
    print(f"{'region':>7} {'cmin':>6} {'cmed':>6} {'cmax':>6} {'spread':>7} {'jobs':>5} "
          f"{'pinned':>6} {'movable':>7} {'saved':>9} {'%all':>7} {'%movable':>9}")
    for region, c in (("ISO-NE", carbon), ("CAISO", caiso)):
        e = evaluate(ev, c, ev_base)
        b, _, d = e["all"]
        bm, _, dm = e["movable"]
        print(f"{region:>7} {c.min():>6.1f} {c.median():>6.1f} {c.max():>6.1f} "
              f"{c.max() - c.min():>7.1f} {e['n_jobs']:>5} {e['n_pinned']:>6} {e['n_movable']:>7} "
              f"{d:>9.1f} {_pct(d, b):>7} {_pct(dm, bm):>9}")

    print("\n=== HVAC-only flex sweep (NREL re-dated Jul 14-20 2019) ===")
    sweep_header()
    for flex in FLEX_SWEEP:
        hvac, hvac_base = build_hvac(NREL_WEEK, flex)
        sweep_row(flex, evaluate(hvac, carbon, hvac_base))

    print("\n=== Combined (EV + HVAC) flex sweep ===")
    sweep_header()
    for flex in FLEX_SWEEP:
        hvac, hvac_base = build_hvac(NREL_WEEK, flex)
        base = dict(ev_base)
        base.update(hvac_base)
        sweep_row(flex, evaluate(ev + hvac, carbon, base))


if __name__ == "__main__":
    main()
