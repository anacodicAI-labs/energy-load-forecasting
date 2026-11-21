# Notebooks

Interactive walkthroughs of CUAD-STLF. Every cell calls the same functions the
CLI, pipeline, API and benchmark call. Nothing here reimplements forecasting or
calibration logic, so what a notebook shows is what `python main.py ...` does.

## Install

```bash
cd code
pip install -e ".[dev,notebooks]"   # + ".[dl]" for LSTM / N-BEATS, ".[foundation]" for Chronos
jupyter lab notebooks/
```

## The notebooks

| | Notebook | What it covers | Cost |
|---|---|---|---|
| 00 | `00_setup_and_health.ipynb` | Credentials (presence only), resolved settings, optional backends and what each agent silently becomes without one, agent registry, configuration traps, on-disk artifacts. Optional live API pings and unit tests. | seconds (live checks opt-in) |
| 01 | `01_data_and_features.ipynb` | What `build-data` produces: series and splits, the feature catalogue against `FEATURE_COLS`, the leakage audit (and a planted leak it catches), temporal splits, imputation, event flags. | seconds (`RUN_BUILD_DATA` opt-in) |
| 02 | `02_agent_panel.ipynb` | R2: fits every registered agent with `fit_agent`, forecasts from R2's context, checks whether each agent actually reads its context, the `load_mw` trap, the `foundation_ts` stub, `run_panel`, save/load. | ~1 min |
| 03 | `03_disagreement_and_conformal.ipynb` | R3 + R4, the core idea: point, spread, attribution, calibration scores and q̂, whether spread tracks error, every conformal mode on identical forecasts, coverage by lead and across α, leave-one-agent-out. | ~1 min |
| 04 | `04_pipeline_and_audit.ipynb` | `run_pipeline` through LangGraph: dry run, full run, telemetry, the audit bundle, resume from R3, the same nodes without LangGraph, the REST API via `TestClient`, MCP tools, the cost table. | ~2 min |
| 05 | `05_evaluation.ipynb` | A: reads saved benchmark output (`results/first_run` or an SCC copy). B: runs `run_baseline` → `evaluate` → `dm_test` at one horizon, stratified coverage, grid-ops metrics, walk-forward CV. | ~1 min (full `run_evaluation` opt-in) |
| 06 | `06_carbon_scheduler.ipynb` | Phase 2: emission factors, fuel mix → carbon intensity, EV/HVAC jobs from the tracked fixtures, optimal vs do-nothing, greedy vs MILP vs preemptible under a capacity cap, HVAC flex sweep. | seconds (`carbon_sim.main()` opt-in) |

Run `00` first. `01 → 02 → 03 → 04` follow the request path in order. `05` and
`06` stand alone.

Times are for 180 synthetic days and the three-agent panel on a laptop CPU.

## Data: real if you have it, synthetic otherwise

`load_frames("auto")` reads `data/processed/<region>/features.parquet` when
`python main.py build-data` has produced it. Otherwise it runs the project's own
synthetic load and weather (`data/sources/synthetic.py`) through the same
`build_features` → `assert_no_leakage` → split → `tag_regimes` steps that
`build_dataset` uses, in memory. The synthetic split is 70/15/15 by rows, since
180 days can't hold the real build's calendar-year split (train 2019–22,
calibrate 2023, test 2024). The first line of output always says which one
you got:

```
data source: synthetic (180 days, seed=42) | 4152 rows | region=ISO-NE
```

Synthetic load is a sine wave plus noise, with weather drawn independently of
it. Treat those numbers as a wiring check, not as accuracy. On a real 4-year
table, `TAIL_DAYS = 180` keeps cells fast by re-splitting the last 180 days.
Set it to `None` for the benchmark's own split.

## Three things that will bite you

**1. `get_settings()` is cached, and almost everything calls it.** `fit_agent`,
`build_panel`, `spread`, every R1-R5 node and the eval runner read settings
themselves, so assigning to a `Settings` object you hold changes nothing for them.
Use `nb_setup`:

```python
use_settings(panel="ridge,lightgbm,sarima", eval_roll_step=23)  # sets PANELCAST_* env vars + clears the cache
use_settings(panel=None)                                         # back to code/.env / the default
```

Overrides live in the kernel's `os.environ` until you restart it.

**2. Anything that reads from disk reads `Settings.features_path`.** The
pipeline, API, MCP tools and `run_baseline` / `evaluate` load
`features.parquet` / `splits.json` and write `runs/` and `results/`. Notebooks 04
and 05 stage their dataset into a sandbox first:

```python
frames = load_frames("auto")             # read BEFORE switching root
s = nb_setup.use_sandbox("pipeline")     # project_root -> notebooks/_sandbox/pipeline
nb_setup.stage_dataset(frames)           # refuses to write anywhere but _sandbox/
...
nb_setup.leave_sandbox()
```

Synthetic data never lands in `code/data/`, and notebook runs never mix with
real ones in `code/runs/`. `_sandbox/` is gitignored, so delete it whenever you
like.

**3. Some panel configurations run cleanly and give wrong numbers.**
`nb_setup.panel_warnings()` (notebook 00) checks for each of these:

* `foundation_ts` without `chronos` is a hard-coded decaying line
  (`meta.stub=True`). Stub, error and fallback outputs are excluded from the
  panel mean and spread, and the benchmark stops if a member is never usable,
  so a panel that lists it without Chronos installed fails rather than
  scoring three models as seven. The code default panel includes it, so the
  notebooks override the panel.
* `ets` / `prophet` agents ignore the context they are given and always forecast
  the hours after training. The benchmark's `ets` / `prophet` rows refit per
  origin and are unaffected. Keep them out of `PANELCAST_AGENTS_PANEL`.
  Notebook 02 measures this.
* Forecast origins are one per day at local midnight by default
  (`PANELCAST_EVAL_ORIGIN_HOUR=0`), so lead h is always the same clock hour and
  the benchmark scores horizon 24 (`PANELCAST_EVAL_HORIZONS`). Shorter horizons
  with daily origins would only score the hours after midnight; for those set
  `eval_origin_hour=none` and an `eval_roll_step` that is not a multiple of 24.

## Switches

Expensive or network-touching cells sit behind a flag that defaults to `False`:

| Flag | Notebook | Effect when `True` |
|---|---|---|
| `RUN_LIVE` | 00 | One-day pulls from Open-Meteo, ISO-NE (if credentials), EIA (if key), into a temp dir |
| `RUN_TESTS` | 00 | Runs the offline pytest subset the notebooks rely on |
| `RUN_BUILD_DATA` | 01 | `build_dataset()`: real pulls, writes `code/data/processed/` |
| `INCLUDE_LSTM`, `INCLUDE_NBEATS` | 02 | Adds the neural agents (CPU-slow / needs `neuralforecast`) |
| `RUN_API_FORECAST` | 04 | `POST /forecast`: a second full pipeline run |
| `INCLUDE_PROPHET`, `INCLUDE_NBEATS` | 05 | Adds the slow baselines to the one-horizon benchmark |
| `RUN_TUNING` | 05 | `tune_agent("ridge")` grid search |
| `RUN_FULL_EVAL` | 05 | `run_evaluation()`: every horizon, every baseline (sandboxed) |
| `USE_REAL_EIA` | 06 | Real ISO-NE fuel mix instead of synthetic (needs `EIA_API_KEY`) |
| `RUN_CARBON_SIM` | 06 | `carbon_sim.main()` on the real EV/HVAC/EIA inputs |

## Committing

Clear outputs before committing, so diffs stay readable and no credential-adjacent
output lands in git history:

```bash
jupyter nbconvert --clear-output --inplace notebooks/*.ipynb
```
