# CUAD: Calibrated Uncertainty from Agent Disagreement

Code, data and results for *Can Model Disagreement Tell Grid Operators When to Trust a Load Forecast? CUAD: Calibrated Uncertainty for Short-Term Load Forecasting in Smart Grids*.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)

Seven different models forecast the next 24 hours of electricity load. Their mean is the point forecast, and their disagreement sets how wide each hour's prediction interval is. Split conformal calibration, fitted separately for each lead time, sets the coverage.

<p align="center"><img src="figures/graphical_abstract.png" width="760" alt="Seven models forecast demand, their spread sets the interval width, and coverage on the hours where they disagree most rises from 81.7% to 92.6%"></p>

## Main results

ISO New England hourly load, 90% intervals, one 24-hour forecast issued every day at local midnight. The main run tests on 2024; the replication repeats the whole design on 2023.

| Interval method | Coverage 2024 | Winkler 2024 | Coverage 2023 | Winkler 2023 |
|---|---:|---:|---:|---:|
| Raw panel spread, uncalibrated | 70.7% | 4287 | 69.5% | 4012 |
| Conformalized quantile regression (CQR) | 90.4% | 4548 | 87.8% | 4996 |
| Constant width, one factor | 86.7% | 4093 | 88.8% | 3547 |
| Constant width, per lead time | 87.4% | 3259 | 89.3% | 3036 |
| Volatility-scaled, per lead time | 87.4% | **3179** | 89.4% | **3020** |
| CUAD, one factor | 88.5% | 3665 | 89.1% | 3304 |
| **CUAD, per lead time** | 89.2% | 3269 | 88.7% | 3070 |
| CUAD, adaptive (ACI) | 90.2% | 3280 | 88.9% | 3083 |

The Winkler score is in MW; lower is better. The point forecast (panel mean) has a MAPE of 5.05% in 2024 and 4.49% in 2023.

On average, CUAD scores about the same as a constant width calibrated per lead time. The difference is in where the width goes:

| Coverage on the 20% of hours where the models disagree most | 2024 | 2023 |
|---|---:|---:|
| Constant width, per lead time | 81.7% | 85.3% |
| Volatility-scaled, per lead time | 85.4% | 86.4% |
| **CUAD, per lead time** | **92.6%** | **93.3%** |

The extra coverage on these hours comes from wider intervals. On the 20% of hours where the models agree most, CUAD is narrower and covers less (82.3% and 81.1%).

<p align="center"><img src="figures/fig11_coverage_by_difficulty.png" width="820" alt="Coverage from the easiest to the hardest hours under three definitions of difficulty"></p>

All values with 95% block-bootstrap intervals are in [`results/`](results), and [`notebooks/results.ipynb`](notebooks/results.ipynb) shows every table and figure.

## How it works

<p align="center"><img src="figures/fig3_system.png" width="820" alt="The five stages of the CUAD pipeline"></p>

1. **Data.** Hourly load, weather and calendar are joined into one table with 33 features.
2. **Panel.** Ridge, LightGBM, XGBoost, LSTM, SARIMA, LightGBM quantile regression and Chronos-Bolt forecast independently.
3. **Combine.** The panel mean is the point forecast `ŷ`; the standard deviation is the spread `s`.
4. **Calibrate.** On the calibration year, each lead time `h` gets the conformal quantile `q̂_h` of the scores `|y − ŷ| / (s + β)`. The floor `β` is the median calibration spread.
5. **Forecast.** The interval is `ŷ ± q̂_h · (s + β)`.

## Repository layout

```
├── main.py               command line entry point
├── src/cuad/
│   ├── agents/           the seven panel members, plus ETS, Prophet and N-BEATS
│   ├── uncertainty/      spread, conformal calibration, attribution
│   ├── data/             data sources, features, splits, leakage audit
│   ├── eval/             forecast store, metrics, baselines, tables, figures
│   ├── orchestration/    the five-stage pipeline with a saved record per stage
│   └── api/, mcp/        REST and MCP interfaces
├── scripts/              number checks, data pulls, EnbPI comparison, figure code
├── data/                 load, weather, feature table and split dates
├── results/              tables and saved forecasts: 2024 at the top level, 2023 in folds/test2023/
├── figures/              all paper figures (PDF and PNG)
├── notebooks/            executed walk-through of the results
└── tests/
```

## Installation

```bash
git clone https://github.com/anacodicAI-labs/energy-load-forecasting.git
cd energy-load-forecasting
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"                   # enough to check and redraw all results
pip install -e ".[dev,dl,foundation]"     # also needed to retrain the panel
```

## Reproducing the results

**From the saved forecasts (minutes, CPU, no credentials).** Every forecast of every model is stored in `results/forecasts/h24.parquet`, so all tables can be recomputed without training.

```bash
python main.py report                           # 2024: tables, figures, 360 consistency checks
PANELCAST_FOLD=test2023 python main.py report   # 2023 replication
python scripts/check_numbers.py                 # checks only
python scripts/levels_eval.py results           # nominal levels, quantile score, coverage tests
for f in scripts/figures/make_*.py; do python "$f"; done   # diagrams, coverage figures, overview
```

**From the data (retrains all models).** The feature table is included. The released run used a GPU for Chronos-Bolt.

```bash
python main.py eval      # trains the panel, writes the forecast store and the benchmark
python main.py report
```

Retraining overwrites the released files in `results/`. For the 2023 replication, build its split first:

```bash
export PANELCAST_FOLD=test2023 PANELCAST_DATA_CAL_START=2022-01-01 \
       PANELCAST_DATA_TEST_START=2023-01-01 PANELCAST_DATA_TEST_END=2023-12-31
python main.py build-data && python main.py eval && python main.py report
```

In a refit on sample days with newer library versions, Ridge, LightGBM, LightGBM quantile and SARIMA matched the stored forecasts exactly and Chronos-Bolt to 0.04%. XGBoost differed by 0.9% and the LSTM by 4% on average. The saved forecasts are the reference for the reported numbers.

| Paper item | File in `results/` |
|---|---|
| Tables 2 and 3 | `benchmark_main.csv` |
| Table 4 | `levels_tests.csv`, `levels_quantile_score.csv` |
| Table 5 | `ablation_design.csv` |
| Table 6 | `cost_latency.csv` |
| Figure 1 (`fig1_test_week`) | `panel_test_week.csv` |
| Figure 6 (`fig12_calibration_levels`) | `levels_reliability.csv` |
| Figure 7 (`fig6_coverage_by_lead`) | `coverage_by_horizon.csv` |
| Figure 8 (`fig7_spread_vs_error`) | `spread_vs_error.csv`, `spread_error_correlation.csv` |
| Figure 9 (`fig11_coverage_by_difficulty`) | `coverage_by_difficulty.csv` |
| Figure 10 (`fig8_coverage_by_regime`) | `coverage_by_regime.csv` |
| Figure 11 (`fig9_rolling_coverage`) | `coverage_rolling.csv` |
| Figure 12 (`fig10_leave_one_out`) | `ablation_agents.csv` |

Figures 2 to 5 are diagrams drawn by `scripts/figures/`.

## Forecasting

```bash
python main.py run --region ISO-NE --horizon 24   # one calibrated 24 h forecast, saved under runs/
python main.py serve                              # REST API on port 8000
```

All settings and their defaults are in [`.env.example`](.env.example); copy it to `.env` to change them. Credentials are needed only to download new data: ISO-NE Web Services for ISO-NE, an EIA key for PJM, MISO, CAISO, NYISO, ERCOT and SPP. The paper reports ISO-NE only.

## Data

| File | Source |
|---|---|
| `data/raw/iso_ne/` | Hourly system load, June 2019 to December 2024, [ISO New England](https://www.iso-ne.com/) Web Services |
| `data/raw/weather/` | Hourly weather for Boston, [Open-Meteo](https://open-meteo.com/) archive (CC BY 4.0) |
| `data/processed/ISO-NE/` | Feature table and split dates built from the two sources |

The load series equals the hourly ISO-NE demand published in [EIA Form 930](https://www.eia.gov/electricity/gridmonitor/) at all 48,821 hours. The data stay under their providers' terms; the MIT license covers the code.

## Limitations

- One grid and two test years.
- Observed weather stands in for the weather forecast, so errors in operation would be larger.
- CUAD is not the sharpest method available. A day-ahead adaptation of EnbPI (Xu and Xie, 2021) had a lower Winkler score in both years, while covering fewer of the hours on which the panel disagreed most. See `scripts/enbpi_baseline.py` and `enbpi/summary.json` in each results folder.

## Tests

```bash
pytest -q
```

## Citation

```bibtex
@misc{shah2026cuad,
  title  = {Can Model Disagreement Tell Grid Operators When to Trust a Load Forecast?
            CUAD: Calibrated Uncertainty for Short-Term Load Forecasting in Smart Grids},
  author = {Shah, Kavach and Saha, Rajan and Yu, Allan and Kaur, Rashanjot and
            Velichety, Jayant and Pinsky, Eugene},
  year   = {2026},
  url    = {https://github.com/anacodicAI-labs/energy-load-forecasting}
}
```

## License

[MIT](LICENSE)
