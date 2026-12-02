# CUAD-STLF

**Calibrated Uncertainty from Agent Disagreement for Short-Term Load Forecasting**

CUAD-STLF is a research system that runs a panel of heterogeneous forecast models, uses their **inter-agent disagreement as a spread signal**, and calibrates it with **conformal prediction** to produce honest, coverage-guaranteed prediction intervals for hourly electricity grid load.

Supported grids: **ISO-NE** (ISO-NE Web Services), and **PJM**, **MISO**, **CAISO**, **NYISO**, **ERCOT**, **SPP** (via EIA Open Data). Real data needs credentials; synthetic demo data is opt-in (`PANELCAST_DATA_USE_SYNTHETIC_IF_MISSING=true`, EIA regions and weather only).

---

## Table of Contents

- [How It Works](#how-it-works)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Model Panel (Agents)](#model-panel-agents)
- [Feature Engineering](#feature-engineering)
- [Uncertainty & Conformal Calibration](#uncertainty--conformal-calibration)
- [Evaluation Metrics](#evaluation-metrics)
- [CLI Reference](#cli-reference)
- [Configuration](#configuration)
- [REST API](#rest-api)
- [Development & Testing](#development--testing)
- [Citation](#citation)
- [License](#license)

---

## How It Works

The pipeline runs in **5 sequential stages** (R1 → R5), orchestrated via [LangGraph](https://github.com/langchain-ai/langgraph):

```
R1 Ingest      →   R2 Panel      →   R3 Aggregate   →   R4 Calibrate   →   R5 Output
─────────────      ──────────────     ─────────────────  ───────────────    ──────────
Load & split       Run all model      Point forecast +   Conformal          Write audit
features.parquet   agents in          inter-agent        calibration of     bundle →
+ splits.json      parallel           disagreement       spread → PI        runs/<id>/
```

Each run writes a fully auditable bundle to `runs/<run_id>/` containing `r1_features.json` through `r5_output.json` and a `meta/index.json` manifest. Any stage can be resumed from a prior run with `--from-run`.

---

## Requirements

- **Python 3.10+**
- Credentials:
  - `ISO_NE_USERNAME` / `ISO_NE_PASSWORD` — ISO-NE Web Services API. **Required** for ISO-NE; there is no synthetic fallback for ISO-NE load.
  - `EIA_API_KEY` — EIA Open Data (for PJM, MISO, CAISO, NYISO, ERCOT, SPP). Without it, `build-data` stops unless `PANELCAST_DATA_USE_SYNTHETIC_IF_MISSING=true`.
  - `NOAA_TOKEN` — NOAA CDO weather (future use)
- Optional extras:
  - `torch>=2.0` for the LSTM agent (`pip install -e ".[dl]"`)
  - `chronos-forecasting>=1.4.0` for the Foundation TS agent (`pip install -e ".[foundation]"`)

---

## Installation

```bash
git clone https://github.com/anacodicAI-labs/cuad-stlf.git
cd cuad-stlf

# Navigate to the code directory
cd code

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -e ".[dev,dl,foundation]"   # the paper's seven-model panel (LSTM, N-BEATS, Chronos)
# pip install -e ".[dev]"              # core only: then remove lstm / foundation_ts from the panel

cp ../.env.example .env          # add API credentials if available
```

---

## Quick Start

```bash
# 1. Build the hourly feature table and temporal train/cal/test splits
python main.py build-data

# 2. Run the full R1→R5 pipeline (24-hour horizon)
python main.py run --region ISO-NE --horizon 24

# 3. Evaluate on the held-out test split
python main.py eval

# 4. (Optional) start the REST API
python main.py serve
#   GET  http://localhost:8000/health
#   POST http://localhost:8000/forecast  {"region":"ISO-NE","horizon":24}
```

> **No credentials?** For an EIA region, set `PANELCAST_DATA_USE_SYNTHETIC_IF_MISSING=true` (default `false`) and the pipeline uses synthetic load and weather. ISO-NE always needs real credentials. The notebooks in `notebooks/` run offline on synthetic data without either.

---

## Project Structure

```
cuad-stlf/
├── README.md                      Project-level documentation
├── .env.example                   environment variable reference
│
├── code/
│   ├── main.py                    CLI entry point
│   ├── pyproject.toml             package metadata & dependencies
│   ├── README.md                  Detailed code documentation (this file)
│   │
│   ├── src/cuad/
│   ├── cli.py                     argparse CLI dispatcher
│   ├── config/
│   │   └── settings.py            pydantic-settings config (env → typed)
│   │
│   ├── data/
│   │   ├── feature_builder.py     hourly feature table construction
│   │   ├── splits.py              temporal train / cal / test splits
│   │   ├── leakage_audit.py       future-leakage guard
│   │   ├── schemas.py             Pydantic data models
│   │   ├── cache.py               config-hash caching
│   │   └── sources/
│   │       ├── iso_ne.py          ISO-NE Web Services ingestion
│   │       ├── eia.py             EIA Open Data ingestion
│   │       ├── weather.py         Open-Meteo / NOAA weather
│   │       └── calendar.py        holidays, weekends, Fourier time features
│   │
│   ├── agents/
│   │   ├── base.py                BaseAgent ABC (fit / predict interface)
│   │   ├── registry.py            agent factory / discovery
│   │   ├── ridge.py               Ridge regression
│   │   ├── lightgbm_agent.py      LightGBM gradient boosting
│   │   ├── xgboost_agent.py       XGBoost gradient boosting
│   │   ├── lstm_agent.py          LSTM (requires torch)
│   │   ├── sarima_agent.py        SARIMA (statsmodels)
│   │   ├── quantile_agent.py      Quantile regression
│   │   ├── foundation_ts.py       Amazon Chronos foundation model
│   │   ├── tuning.py              time-series CV hyperparameter search
│   │   └── tools.py               shared agent utilities
│   │
│   ├── uncertainty/
│   │   ├── conformal.py           split / two-sided / ACI conformal calibration
│   │   ├── disagreement.py        inter-agent spread computation
│   │   ├── aggregate.py           panel → point forecast + spread
│   │   ├── attribution.py         agent contribution attribution
│   │   └── schemas.py             Interval schema
│   │
│   ├── orchestration/
│   │   ├── pipeline_runner.py     top-level run_pipeline() entrypoint
│   │   ├── graph.py               LangGraph DAG definition
│   │   ├── nodes/                 R1–R5 LangGraph node implementations
│   │   ├── audit.py               run-bundle read / write helpers
│   │   ├── artifact_layout.py     run directory schema
│   │   ├── gate.py                optional human-in-the-loop gate
│   │   └── state.py               ForecastState TypedDict
│   │
│   ├── eval/
│   │   ├── metrics.py             MAPE, RMSE, MAE, PICP, PINAW, CWC, Winkler, DM-test, Energy Score
│   │   ├── runner.py              run_evaluation() / run_benchmark()
│   │   ├── ablation.py            agent & conformal mode ablation studies
│   │   ├── time_series_cv.py      walk-forward CV evaluation & tuning
│   │   ├── baselines.py           naive / persistence baselines
│   │   ├── grid_ops.py            grid-operator risk metrics
│   │   ├── plots.py               matplotlib visualization helpers
│   │   └── results.py             results serialisation
│   │
│   ├── api/
│   │   └── app.py                 FastAPI service (/health, /forecast)
│   └── mcp/
│       └── server.py              MCP stdio server stubs
│
├── scripts/
│   ├── build_features.py          offline feature build script
│   ├── pull_iso_ne.py             standalone ISO-NE data pull
│   ├── pull_weather.py            standalone weather pull
│   └── run_multiregion.py         multi-region evaluation sweep
│
├── data/
│   ├── raw/                       cached API responses (gitignored)
│   └── processed/                 features.parquet + splits.json
│
├── notebooks/                     interactive walkthroughs (see notebooks/README.md)
├── runs/                          per-run audit bundles (gitignored)
├── results/                       evaluation outputs (gitignored)
├── saved_models/                  persisted agent checkpoints (gitignored)
└── tests/                         pytest test suite
```

---

## Model Panel (Agents)

All agents implement a common [`BaseAgent`](src/cuad/agents/base.py) interface with `fit(X, y, cfg)` and `predict(X, horizon, future=None)` methods and can be serialised / resumed with `save()` / `load()`. `future` holds the forecast hours' weather and calendar rows (see [Forecast protocol](#forecast-protocol)).

| Agent | Key | Notes |
|-------|-----|-------|
| Ridge Regression | `ridge` | L2-regularised linear baseline; always available |
| LightGBM | `lightgbm` | Gradient-boosted trees; fast, strong default |
| XGBoost | `xgboost` | Alternative GBDT; requires the `xgboost` package |
| LSTM | `lstm` | Univariate sequence model with 168 h lookback; requires `torch` |
| SARIMA | `sarima` | Univariate seasonal ARIMA via statsmodels |
| Quantile | `quantile` | LightGBM with a quantile loss (median + 5 % / 95 %) |
| Foundation TS | `foundation_ts` | [Amazon Chronos](https://github.com/amazon-science/chronos-forecasting) zero-shot foundation model (`chronos-bolt-base`), univariate |

An agent whose backend is missing does not silently become something else in the panel. Its output is flagged `meta.stub` (Chronos placeholder), `meta.fallback` (SARIMA/LSTM seasonal naive, XGBoost→LightGBM) or `meta.error`, and every flagged output is **excluded** from the point forecast and the disagreement for that origin (`uncertainty.aggregate.degraded_reason`). At least two usable forecasts are required. The benchmark records how often each member was excluded (`exclusions` in the CUAD result), and it stops if a member is unusable at every calibration origin.

Default panel (the paper's seven): `ridge, lightgbm, xgboost, lstm, sarima, quantile, foundation_ts`. Configure via `PANELCAST_AGENTS_PANEL=ridge,lightgbm,xgboost` or similar.

Chronos is `amazon/chronos-bolt-base` by default (the paper's checkpoint) (`PANELCAST_AGENTS_FOUNDATION_MODEL`; any T5 or Bolt checkpoint `BaseChronosPipeline` loads), run on the GPU when there is one (`PANELCAST_AGENTS_FOUNDATION_DEVICE=auto`), with 512 h of load history. The weights download from Hugging Face on first use; on a cluster whose compute nodes are offline, load the model once on a login node with `HF_HOME` pointing at project storage, then set `HF_HUB_OFFLINE=1` in jobs. If Chronos cannot load, the stub records why in `meta.reason`.

---

## Feature Engineering

Features are built in [`feature_builder.py`](src/cuad/data/feature_builder.py) from hourly load + weather + calendar data. All lag and rolling features are shifted by ≥1 hour to **prevent target leakage** (verified by an automated leakage audit before saving).

| Category | Features |
|----------|----------|
| **Load lags** | `load_lag_1`, `load_lag_2`, `load_lag_6`, `load_lag_12`, `load_lag_24`, `load_lag_48`, `load_lag_168` |
| **Rolling stats** | `load_roll_mean_24`, `load_roll_std_24`, `load_roll_mean_168`, `load_roll_max_24`, `load_roll_min_24` |
| **Load gradients** | `load_diff_1` (1 h Δ), `load_diff_24` (24 h Δ) |
| **Weather** | `temp_c`, `wind_ms`, `humidity`, `precip`, `solar_wm2` |
| **Degree days** | `hdd` (heating), `cdd` (cooling) |
| **Calendar** | `hour`, `dow`, `month`, `is_holiday`, `is_weekend` |
| **Fourier time** | `sin_hour`, `cos_hour`, `sin_dow`, `cos_dow`, `sin_month`, `cos_month` |
| **Interaction** | `temp_x_hour` |
| **Regime label** (`event_flag`, reporting only) | `holiday` (federal holiday ± 1 day), `heatwave` (daily max ≥ train-split 95th pct, 2+ days), `cold_snap` (daily min ≤ train-split 5th pct, 2+ days), otherwise normal |

Study period: **2019-01-01 → 2024-12-31** (`PANELCAST_DATA_START` / `_END`). Data splits are strictly temporal (no shuffling). The default `PANELCAST_DATA_SPLIT_MODE=calendar` cuts at US/Eastern midnight: **train 2019–2022, calibrate 2023, test 2024** (`PANELCAST_DATA_CAL_START` / `_TEST_START`). `split_mode=fraction` restores the 70 / 15 / 15 row split (`PANELCAST_DATA_TRAIN_FRAC` / `_CAL_FRAC`), which a short `--days` build needs. The regime thresholds are fitted on the train split only and saved in `splits.json` as `regime_thresholds`.

ISO-NE's web service returns no hourly load before 2019-06-01 (an empty response, not an error; `build-data` prints it as a `GAP` line), so in practice the train split starts on 2019-06-08, once the 168 h lag is available.

**Replication fold.** `PANELCAST_FOLD=<name>` runs the same method on other years without touching the main run: the fold gets its own `data/processed/<region>/folds/<name>/` (features, splits, and regime thresholds refitted on its own train years) and its own `results/folds/<name>/`, while the raw downloads are shared. `PANELCAST_DATA_TEST_END` ends the test split on a given local day. The paper's second fold calibrates on 2022 and tests on 2023, with nothing about the method changed:

```bash
export PANELCAST_FOLD=test2023 PANELCAST_DATA_CAL_START=2022-01-01 \
       PANELCAST_DATA_TEST_START=2023-01-01 PANELCAST_DATA_TEST_END=2023-12-31
python main.py build-data && python main.py eval && python main.py report
```

2023 was the calibration year of the main run, so this fold's test year is not untouched in the way 2024 is; it checks that the results replicate, it is not a second held-out test.

ISO-NE load is downloaded one calendar year at a time and each year is cached (`data/raw/iso_ne/load_<first>_<last>.csv`), so an interrupted pull resumes and an older cache file that covers a year is reused. A year with any failed day is not cached, so the next run retries it.

### Weather provenance

All weather comes from the **Open-Meteo historical archive** (`archive-api.open-meteo.com/v1/archive`) — free, no API key — cached to `data/raw/weather/`:

| Column | Open-Meteo variable | Unit |
|---|---|---|
| `temp_c` | `temperature_2m` | °C |
| `humidity` | `relative_humidity_2m` | % |
| `wind_ms` | `wind_speed_10m` | m/s (`wind_speed_unit=ms`) |
| `precip` | `precipitation` | mm |
| `solar_wm2` | `shortwave_radiation` | W/m² (GHI, preceding-hour mean; 0 overnight) |

### Cache schema versions

Cached CSVs carry a `.meta.json` sidecar recording `WEATHER_SCHEMA_VERSION`. A cache stamped older than the current version is refetched rather than served, because a **unit** change is invisible to a column check — the CSV header is identical either way.

| Version | Contents |
|---|---|
| v1 | `temp_c`, `humidity`, `wind_ms`, `precip` — **`wind_ms` was km/h despite the name** (Open-Meteo's default), i.e. 3.6× its labelled value |
| v2 | adds `solar_wm2`; `wind_ms` is genuinely m/s |

A v1 cache (no sidecar) is detected automatically and refetched on the next `python main.py build-data`. If that refetch fails — no network — the v1 data is returned as-is rather than being overwritten with synthetic data; it is real but outdated.

> **If you have results generated before v2**, their wind feature was km/h. This does not change point accuracy (Ridge standardises, trees are scale-invariant), but any stated wind unit or interpretation of a wind coefficient in those results is wrong by 3.6× and should be regenerated.

Two caveats that remain open:

- **Coordinates are hardcoded to Boston** (42.3601, -71.0589). `fetch_weather` does not forward lat/lon, so `PANELCAST_DATA_WEATHER_STATION` has no effect on the Open-Meteo path — non-ISO-NE regions are trained against Boston weather.
- **The `noaa_isd` provider is degraded**: it has no `solar_wm2` (ISD does not report irradiance) and synthesises `humidity=50.0` / `wind_ms=3.0` as constants. Use `open_meteo` unless you have a reason not to.

A feature table built before `solar_wm2` existed stays usable — every consumer selects `[c for c in FEATURE_COLS if c in X.columns]`, so the column is skipped rather than fatal. Re-run `python main.py build-data` to pick it up.

### Forecast protocol

A forecast issued at origin *t* for the next *H* hours gets:

- **context**: the 168 hours before *t*, features plus observed load
- **future rows**: the *H* forecast hours' weather, calendar and Fourier features (`EXOGENOUS_COLS`). The weather is the **observed** weather, i.e. a perfect weather forecast. That's the usual benchmark protocol, and it keeps weather-forecast error out of the uncertainty being measured. Operational use would put numerical weather predictions here, and the intervals would widen.

Exogenous agents forecast recursively. Each hour's load lags, rolling statistics and differences come from past load plus the agent's own earlier predictions, **never** from the future rows: `future_context()` drops every load-derived column, and the recursion only reads `EXOGENOUS_COLS`. Univariate agents (LSTM, SARIMA, Chronos) ignore the future rows. A call without future rows (e.g. `agents.tools.forecast`) holds weather at the last observed hour and advances only the hour.

**Forecast origins.** Calibration and test forecasts are issued once per day at local (US/Eastern) midnight (`PANELCAST_EVAL_ORIGIN_HOUR=0`), located by timestamp so daylight saving does not move them, for the next 24 hours (`PANELCAST_EVAL_HORIZONS=24`). Lead h is therefore always the same clock hour, so the per-lead factor is also a per-hour-of-day factor. `PANELCAST_EVAL_ORIGIN_HOUR=none` switches to one origin every `PANELCAST_EVAL_ROLL_STEP` rows, which shorter horizons need (with a step that is not a multiple of 24, e.g. 23).

---

## Uncertainty & Conformal Calibration

Inter-agent disagreement (standard deviation of panel predictions) is used as the spread signal `s`. A floor `β` is added to it, so hours on which the models happen to agree cannot produce a near-zero scale. `β` is the median calibration spread by default (`PANELCAST_UNCERTAINTY_BETA`), fixed from calibration data only.

On the calibration split, every (origin, lead time `h`) gets the score `r = |y − ŷ| / (s + β)`. The default mode fits one factor per lead time: `q̂_h` is the `⌈(n_h+1)(1−α)⌉`-th smallest of lead `h`'s scores. At test time the interval is

`[ŷ − q̂_h·(s + β),  ŷ + q̂_h·(s + β)]`

so coverage holds at each lead time, not only on average over the horizon.

Modes via `PANELCAST_UNCERTAINTY_MODE`:

| Mode | Description |
|------|-------------|
| `per_lead` | **Default.** Split conformal, one factor per lead time |
| `split` | Split conformal, one factor pooled over all lead times |
| `constant` | Constant-width interval — absolute residual quantile, no spread |
| `two_sided` | Separate lower/upper factors (pooled) |
| `aci` | Adaptive Conformal Inference — online α adaptation via step size `gamma` |

All spread-scaled modes use the same `β`. Default: `alpha=0.1` (90% prediction interval).

The mode applies to the live pipeline (`main.py run`, the API and MCP). The benchmark (`main.py eval`) reports three intervals on the same panel forecasts: `cuad` (per lead time), `cuad_pooled` (one factor for all leads) and `cuad_aci` (ACI warmed up on the calibration split, one stream per lead time, each hour used only once it has been observed).

---

## Evaluation Metrics

### Point Forecast

| Metric | Description |
|--------|-------------|
| **MAPE** | Mean Absolute Percentage Error |
| **RMSE** | Root Mean Squared Error |
| **MAE** | Mean Absolute Error |

### Probabilistic / Interval

| Metric | Description |
|--------|-------------|
| **PICP** | Prediction Interval Coverage Probability |
| **PINAW** | Prediction Interval Normalised Average Width |
| **Winkler** | Winkler interval score |
| **Energy Score** | CRPS of a uniform distribution over the interval (exact closed form) |

### Statistical Tests

- **Diebold-Mariano (HLN)** — CUAD vs each baseline, MAE loss, at the row's horizon. `DM stat` > 0 means CUAD's errors are larger; < 0 means CUAD is more accurate
- **95 % confidence intervals on every metric** (`<metric>_CI_lower` / `_CI_upper`) — a moving-block bootstrap over forecast origins: runs of 7 consecutive daily origins (`PANELCAST_EVAL_BOOTSTRAP_BLOCK_DAYS`), 1000 draws, percentile intervals. Every origin keeps its 24 hours together, a block keeps a week (and a multi-day heatwave) together, and every method of a table is resampled on the same days, so a difference between two methods has a paired interval
- **Stratified coverage** — PICP broken down by hour, day-of-week, season, and event flag

### Forecast store

The benchmark is two steps. `python main.py forecast` trains the panel **once** per horizon. It then forecasts every calibration and test origin and runs the external baselines (seasonal naive, ETS, Prophet, N-BEATS). Everything is written to `results/forecasts/h<H>.parquet`, one row per (split, origin, lead) (schema in `cuad/eval/forecast_store.py`):

- `y_true`, `vol24` (24 h load volatility known at issue time)
- each member's forecast `pred__<m>`, status `status__<m>`, predict time `ms__<m>` and own quantiles `q<level>__<m>`
- the baselines `base__<b>`

`h<H>.meta.json` records the panel, fit times, origins, splits, settings, hardware and git commit.

Everything after that reads only the store (`cuad/eval/store_eval.py`):
- the benchmark rows (`<model>_alone` for each panel member, the baselines, and the interval methods in the table below) and their DM tests
- CUAD's β and per-lead factors
- exclusions and cost
- both ablations

So re-scoring needs no data and no training. `tests/store/test_store_equivalence.py` checks that the store path reproduces the per-method path (`eval.baselines.run_baseline`) to 1e-9.

Interval methods in the benchmark (paper Table 3). Every row except `cqr` is built around CUAD's own point forecast, so those rows carry no DM test:

| Row | Interval | What it isolates |
|---|---|---|
| `cuad` | point ± q̂_h·(spread + β), one factor per lead | the method |
| `cuad_pooled` | one factor for all leads | the value of per-lead calibration |
| `cuad_aci` | adaptive conformal per lead | drift |
| `raw_spread` | point ± z₁₋α/₂·spread, uncalibrated | whether raw disagreement is calibrated on its own |
| `constant_width_lead` | point ± q̂_h, from \|y − point\| per lead | the value of disagreement, with per-lead calibration held fixed |
| `volatility_scaled` | CUAD with the spread replaced by the 24 h load volatility at issue time | whether disagreement adds anything beyond recent volatility (RQ1) |
| `constant_width` | point ± q̂, pooled | the simplest conformal interval |
| `cqr` | conformalized quantile regression on the `quantile` member's 5 % / 95 % LightGBM bands, per lead | an external conformal method (Romano et al. 2019) |
| `quantile_alone` | that member's own bands, uncalibrated | — |

Interval rows also report `Width_MW` (mean hi − lo) and `Pinball` (the endpoints' α/2 and 1 − α/2 pinball losses, averaged). `eval --ablation` adds `ablation_design.json` (paper Table 4), changing one choice from the default at a time: spread = IQR or range, β = 0 or the 10th percentile, and pooled factor.

A baseline that fails (missing package, or every forecast a fallback) is left out, and its reason is kept in `baseline_errors`. A panel member unusable at every calibration origin stops `forecast` before the test split.

### Paper outputs

`python main.py report` reads the 24 h store (no data, no training) and writes every table and figure source of the paper into `results/` (`cuad/eval/report.py`). All are on the test year:

| File | Paper | Contents |
|---|---|---|
| `benchmark_main.csv` | Tables 2–3 | every method: point and interval metrics with 95 % CIs, DM test; `calibration_MAPE` on member rows |
| `coverage_by_horizon.csv` | Fig 6 | coverage, width, Winkler and fitted factor at each lead, per interval method |
| `spread_vs_error.csv` | Fig 7 | MAE of the panel mean per decile of panel spread (CIs), and coverage per decile |
| `spread_error_correlation.csv` | RQ1 | Spearman ρ(spread, \|error\|): all hours, within lead, and partial given 24 h volatility; ρ(volatility, \|error\|) for reference |
| `coverage_by_regime.csv` | Fig 8 | coverage, width, Winkler per regime (normal, holiday, heatwave, cold snap, all stress hours) |
| `coverage_rolling.csv` | Fig 9 | trailing 30-day coverage on each test day, with the day's regime |
| `coverage_by_difficulty.csv` | Fig 11 | coverage per decile of three difficulty measures (disagreement within lead, 24 h volatility, \|temperature − 18 °C\|) and on the hardest / easiest 20 % of hours, with CUAD's paired lead over each method. Added after the first full evaluation; the measures and groups were fixed before it was first computed, and all three are always reported |
| `panel_test_week.csv` | Fig 1 | the 7 test days with the most heatwave hours: actual load, every member, both bands |
| `ablation_design.csv` | Table 4 | spread measure, floor β, pooled factor (with CIs) |
| `ablation_agents.csv` | Fig 10 | leave one member out: change in Winkler, coverage, width, MAPE (paired CIs), with its latency |
| `ablation_conformal.csv` | — | calibration modes on the same forecasts |
| `cost_latency.csv` | Table 5 | per member: training seconds, ms per forecast origin, device and hardware |
| `headline.json` | abstract | the quoted numbers, including CUAD's Winkler and width reduction against each baseline (paired CIs) and stress-regime coverage |
| `report_meta.json` | — | store provenance (commit, whether the code had uncommitted changes, fold, hardware, date), bootstrap scheme, how the test week was chosen |

Two choices are fixed in code before any result is seen: Table 2's "best single member" is the one with the lowest **calibration-year** MAPE, and the headline compares CUAD with the **per-lead** constant-width interval (`constant_width_lead`), so the comparison isolates scaling by disagreement from per-lead calibration.

The figures (`cuad/eval/figures.py`, PDF + PNG in `results/figures/`) are drawn from those CSVs only, so they can be redrawn from the released files. `report` then runs `scripts/check_numbers.py`, which needs nothing but pandas: it recomputes each headline number from the CSVs, cross-checks the files (coverage by lead and by regime must average back to the overall coverage), exits 1 on any mismatch, and writes `results/paper/`: `numbers.tex` (`\newcommand` macros for every number in the text), `table2.tex`–`table5.tex` (table body rows, cells `value [lower, upper]`) and `provenance.csv` (each macro's file and row, for the paper's Table A1).

---

## CLI Reference

| Command | Description |
|---------|-------------|
| `python main.py build-data` | Fetch/load raw data, build `features.parquet` + `splits.json` |
| `python main.py build-data --start 2019-01-01 --end 2024-12-31` | Explicit date range (default: the study period from settings) |
| `PANELCAST_DATA_SPLIT_MODE=fraction python main.py build-data --days 365` | Last N days, split 70 / 15 / 15 |
| `python main.py run` | Full R1→R5 pipeline (default: ISO-NE, 24 h horizon) |
| `python main.py run --region PJM --horizon 48` | Custom region & horizon |
| `python main.py run --dry-run` | Validate wiring without forecasting |
| `python main.py run --from-run <id> --stage r3` | Resume from a prior run at stage R3 (`r3`, `3`, `aggregate` or `r3_aggregate`) |
| `python main.py forecast` | Train the panel once per horizon and write the forecast store `results/forecasts/h<H>.parquet` + `.meta.json` |
| `python main.py eval` | `forecast`, then score the store → `results/cuad_metrics.json` (`rows`; `cuad_details` per horizon: β, per-lead q̂, exclusions, cost per member, origins; `hardware`) + `RESULTS.md` / `.tex` |
| `python main.py eval --from-store` | Score existing stores only: no data, no training (e.g. on a laptop, from SCC output) |
| `python main.py eval --ablation [--from-store]` | Agent (leave-one-out) & conformal-mode ablations, re-scored from the 24 h store |
| `python main.py report` | Paper tables (CSV), figures and LaTeX numbers from the 24 h store; runs `scripts/check_numbers.py` |
| `python main.py report --no-figures` | CSVs and numbers only (no matplotlib needed) |
| `python scripts/check_numbers.py --results results` | Re-check the numbers and rewrite `results/paper/` from the CSVs alone |
| `python main.py eval --multiregion` | Sweep across ISO-NE, PJM, MISO |
| `python main.py cv-eval` | Walk-forward CV on train split (all agents), scoring every lead up to `PANELCAST_CV_HORIZON` |
| `python main.py cv-eval --agent ridge --fast` | Single agent, fast mode |
| `python main.py cv-tune` | Hyperparameter search via time-series CV |
| `python main.py cv-tune --agent lightgbm --metric RMSE` | Target agent & metric |
| `python main.py serve` | FastAPI on port 8000 |
| `python main.py mcp` | MCP stdio server |

After `pip install -e .`: replace `python main.py` with `cuad`.

---

## Configuration

Copy `.env.example` to `.env` and fill in credentials. Everything except the credentials for your region has a default. Synthetic data is used only when `PANELCAST_DATA_USE_SYNTHETIC_IF_MISSING=true`, and never for ISO-NE load.

| Variable | Default | Description |
|----------|---------|-------------|
| `ISO_NE_USERNAME` | — | ISO-NE Web Services username |
| `ISO_NE_PASSWORD` | — | ISO-NE Web Services password |
| `EIA_API_KEY` | — | EIA Open Data key (non-ISO-NE regions) |
| `NOAA_TOKEN` | — | NOAA CDO token (future weather pulls) |
| `PANELCAST_DATA_REGION` | `ISO-NE` | Target grid region |
| `PANELCAST_DATA_USE_SYNTHETIC_IF_MISSING` | `false` | Synthetic load/weather when an EIA key or weather fetch is missing (never for ISO-NE load) |
| `PANELCAST_DATA_WEATHER_STATION` | `BOS` | ICAO / station code |
| `PANELCAST_DATA_LAGS` | `24,48,168` | Comma-separated lag hours |
| `PANELCAST_DATA_START` / `PANELCAST_DATA_END` | `2019-01-01` / `2024-12-31` | Study period build-data pulls |
| `PANELCAST_DATA_SPLIT_MODE` | `calendar` | `calendar` (local-midnight boundaries) or `fraction` (row fractions) |
| `PANELCAST_DATA_CAL_START` / `PANELCAST_DATA_TEST_START` | `2023-01-01` / `2024-01-01` | Calendar-split boundaries (US/Eastern midnight) |
| `PANELCAST_DATA_TEST_END` | unset | Last local day of the test split (unset: end of the data) |
| `PANELCAST_FOLD` | unset | Replication-fold name: separate processed data and `results/folds/<name>/` |
| `PANELCAST_DATA_TRAIN_FRAC` | `0.7` | Train fraction (`split_mode=fraction`) |
| `PANELCAST_DATA_CAL_FRAC` | `0.15` | Calibration fraction (`split_mode=fraction`) |
| `PANELCAST_AGENTS_PANEL` | `ridge,lightgbm,xgboost,lstm,sarima,quantile,foundation_ts` | Active agents |
| `PANELCAST_AGENTS_FOUNDATION_MODEL` | `amazon/chronos-bolt-base` | Chronos checkpoint (T5 or Bolt) |
| `PANELCAST_AGENTS_FOUNDATION_DEVICE` | `auto` | `auto` (cuda if available) / `cpu` / `cuda` |
| `PANELCAST_AGENTS_USE_TUNED_PARAMS` | `false` | Load params from `results/best_params.json` |
| `PANELCAST_AGENTS_LSTM_LOOKBACK` | `168` | LSTM history window (hours) |
| `PANELCAST_UNCERTAINTY_ALPHA` | `0.1` | Miscoverage rate (0.1 → 90% PI) |
| `PANELCAST_UNCERTAINTY_MODE` | `per_lead` | `per_lead` / `split` / `constant` / `two_sided` / `aci` |
| `PANELCAST_UNCERTAINTY_BETA` | `median` | Spread floor β: `median` / `p<percentile>` of calibration spreads, or MW |
| `PANELCAST_UNCERTAINTY_ACI_GAMMA` | `0.005` | ACI step size |
| `PANELCAST_EVAL_HORIZONS` | `24` | Horizons `eval` benchmarks, comma-separated |
| `PANELCAST_EVAL_ORIGIN_HOUR` | `0` | Local hour of the daily forecast origin, or `none` for fixed-stride origins |
| `PANELCAST_EVAL_ROLL_STEP` | `24` | Stride between origins when `PANELCAST_EVAL_ORIGIN_HOUR=none` |
| `PANELCAST_EVAL_BOOTSTRAP_BLOCK_DAYS` | `7` | Bootstrap block length in days of forecast origins (1 = origins drawn independently) |
| `PANELCAST_EVAL_BOOTSTRAP_N` | `1000` | Bootstrap draws for every confidence interval |
| `PANELCAST_CV_N_FOLDS` | `5` | Walk-forward CV folds |
| `PANELCAST_CV_HORIZON` | `24` | Hours ahead each CV origin forecasts; every lead is scored (`cv-eval --horizon`) |
| `PANELCAST_CV_STEP` | `24` | Hours between CV forecast origins |
| `PANELCAST_CV_TUNE_METRIC` | `MAPE` | Tuning objective: `MAPE` / `RMSE` / `MAE` |
| `PANELCAST_ORCH_RUNS_DIR` | `runs` | Audit bundle directory |
| `PANELCAST_IF_API_PORT` | `8000` | FastAPI port |

---

## REST API

Start with `python main.py serve` (port 8000).

```
GET /health
→ {"status": "ok"}

POST /forecast
Content-Type: application/json
{"region": "ISO-NE", "horizon": 24}

→ {
    "run_id": "...",
    "point": [...],                   # 24 hourly MW forecasts
    "interval": {"lo": [...], "hi": [...], "alpha": 0.1,
                 "q_hat": ...,              # mean of q_hat_by_lead under per-lead calibration
                 "q_hat_by_lead": [...], "beta": ...},
    "attribution": {"per_agent_deviation": {"ridge": [...], ...},
                    "dominant_agent_per_hour": [...]}
  }

The full audit bundle (panel outputs, spread, telemetry) is at GET /runs/{run_id}.
```

---

## Development & Testing

```bash
# Install dev extras (includes pytest + httpx + torch)
pip install -e ".[dev]"

# Run tests
pytest tests/ -q

# Fast CV check (fewer folds, coarser step)
python main.py cv-eval --fast

# Agent ablation
python main.py eval --ablation
```

Run bundle artifacts are written to `runs/` (gitignored). Evaluation outputs go to `results/` (gitignored). Trained model checkpoints go to `saved_models/` (gitignored).

---

## Citation

If you use this code, please cite (paper in preparation):

```
CUAD: Calibrated Uncertainty from Agent Disagreement for Short-Term Load Forecasting.
Code: https://github.com/anacodicAI-labs/cuad-stlf
```

---

## License

TBD — check the repository default license before redistribution.
