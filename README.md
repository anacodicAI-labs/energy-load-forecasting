# Energy Load Forecasting (CUAD-STLF)

Welcome to the **Energy Load Forecasting** repository. 

This project implements **CUAD-STLF** (Calibrated Uncertainty from Agent Disagreement for Short-Term Load Forecasting), a research system that runs a panel of heterogeneous forecast models, uses their inter-agent disagreement as a spread signal, and calibrates it with conformal prediction to produce honest, coverage-guaranteed prediction intervals for hourly electricity grid load.

## Project Structure

- **`code/`**: Contains the main codebase, including data ingestion, the model panel (Ridge, LightGBM, LSTM, Foundation TS, etc.), conformal calibration, evaluation scripts, and a FastAPI application.
- **`.env.example`**: Example environment variables for APIs like ISO-NE, EIA, and NOAA.

## Documentation

For full instructions on how to install, run, and develop the project, please refer to the detailed README in the codebase:

👉 **[Read the Full Documentation in `code/README.md`](./code/README.md)**

## Quick Start

Navigate to the `code/` directory to run the application:

```bash
cd code
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Copy credentials and run
cp ../.env.example .env
python main.py build-data
python main.py run --region ISO-NE --horizon 24
```

## Reproducing the paper's results

```bash
cd code
pip install -e ".[dev,dl,foundation]"
python main.py build-data   # ISO-NE 2019-2024; train 2019-22, calibrate 2023, test 2024
python main.py eval         # trains the 7-model panel once, writes results/forecasts/h24.parquet and the benchmark
python main.py report       # paper CSVs incl. ablations, figures 1 and 6-10, results/paper/numbers.tex, tables 2-5
```

`report` re-checks every number with `scripts/check_numbers.py` and exits non-zero on a mismatch. See "Paper outputs" in [`code/README.md`](./code/README.md#paper-outputs).

## Status

Done (2026-11):
- Independent baselines (seasonal naive, ETS, Prophet, N-BEATS) alongside the panel's own members
- Leakage audit that recomputes every lag, rolling and difference feature from the target
- Failed, stub and fallback members are flagged and excluded from the point and the spread
- Per-region data directories (`data/processed/{region}/`)
- Calendar splits, daily forecast origins, observed forecast-hour weather, per-lead conformal calibration with a spread floor
- Forecast store: the panel is trained once and every table is computed from one file
- 95% block-bootstrap confidence intervals on every metric, paired across methods
- Training and forecast cost per member (Table 5)

Open:
- Sensitivity to the miscoverage level `alpha` and to calibration-set size
- Hyperparameter tuning vs. defaults for the paper (`cv-tune` now scores the full 24 h horizon)
- Repeated seeds for the stochastic members (LSTM, Chronos)
