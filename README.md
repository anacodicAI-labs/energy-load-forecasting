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

## Roadmap / Planned Codebase Improvements

- **Independent Baselines:** Add Prophet, ETS, and neural baselines (e.g., N-BEATS) for genuine external comparisons instead of panel subsets.

- **Leakage Audit:** Strengthen the leakage audit to verify lack of correlation (`corr(load_lag_1, load_mw.shift(1)) ≈ 1.0`), row match checks, and cross-check rolling computations.

- **Foundation TS Stub Guard:** Ensure the `foundation_ts` agent raises an error or is marked with a `stub=True` flag when Chronos isn't installed during benchmarks, rather than contributing a silently hardcoded curve.

- **Multi-Region Output Isolation:** Use per-region subdirectories (`data/processed/{region}/`) to prevent overwriting `features.parquet` across runs.

- **`runner.py` Pipeline Mode:** Remove or update the `cuad_panelcast` branch that still uses `head()` for single-window evaluation.

- **Test Suite:** Expand unit and integration tests (rolling eval, conformal calibration, recursive prediction).

- **Evaluation Metrics:** Bootstrap Confidence Intervals (CIs) on metrics like MAPE and PICP.

- **Performance Profiling:** Add a computation time table comparing wall-clock execution across agents and horizons.

- **Sensitivity Analysis:** Analyze the effects of `alpha`, panel size, calibration set size, and evaluation roll step.
