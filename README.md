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
