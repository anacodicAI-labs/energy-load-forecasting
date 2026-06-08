# CUAD-STLF

**Calibrated Uncertainty from Agent Disagreement for Short-Term Load Forecasting**

Research codebase for [CUAD](https://github.com/anacodicAI-labs/cuad-stlf): a panel of heterogeneous forecast models whose **disagreement** is conformally calibrated into **honest prediction intervals** for hourly grid load (ISO-NE and public benchmarks).

---

## Requirements

- Python 3.10+
- Optional: `ISO_NE_USERNAME` / `ISO_NE_PASSWORD` in `.env` for live ISO-NE pulls (otherwise synthetic demo load is used)

---

## Installation

```bash
git clone https://github.com/anacodicAI-labs/cuad-stlf.git
cd cuad-stlf
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env        # add credentials if available
```

---

## Quick start

```bash
# 1. Build hourly feature table + temporal splits (PRD-1)
python main.py build-data

# 2. Run full forecast pipeline → auditable run bundle (PRD-4)
python main.py run --region ISO-NE --horizon 24

# 3. Evaluation metrics (PRD-5)
python main.py eval

# 4. HTTP API
python main.py serve
# GET  http://localhost:8000/health
# POST http://localhost:8000/forecast  {"region":"ISO-NE","horizon":24}
```

Each pipeline run writes artifacts under `runs/<run_id>/` (`r1_features.json` … `r5_output.json`, `meta/index.json`).

---

## Project structure

```
cuad-stlf/
├── main.py                 CLI entry point
├── pyproject.toml          dependencies & package metadata
├── data/
│   ├── raw/                cached ISO-NE + weather pulls (gitignored)
│   └── processed/          features.parquet, splits.json
├── runs/                   per-run audit bundles (gitignored)
├── results/                evaluation outputs (gitignored)
├── scripts/                offline data utilities
├── src/cuad/
│   ├── data/               ingestion, features, splits, leakage audit
│   ├── agents/             model panel (Ridge, LightGBM, LSTM, foundation TS)
│   ├── uncertainty/        disagreement + conformal calibration
│   ├── orchestration/      staged pipeline + audit I/O
│   ├── eval/               metrics & benchmark runner
│   ├── api/                FastAPI service
│   └── mcp/                MCP tool stubs (demo)
└── tests/
```

Design specs: [`../docs/prd/`](../docs/prd/) (parent monorepo).

---

## CLI

| Command | Description |
|---------|-------------|
| `python main.py build-data` | Fetch/load data, build `data/processed/features.parquet` |
| `python main.py run --horizon 24` | Full R1→R5 pipeline; prints point forecast + interval |
| `python main.py run --dry-run` | Validate wiring without forecasting |
| `python main.py eval` | Write `results/cuad_metrics.json` |
| `python main.py serve` | Start FastAPI on port 8000 (override with `PANELCAST_IF_API_PORT`) |

Equivalent after install: `cuad build-data`, `cuad run`, etc.

---

## Configuration

Environment variables (see `.env.example`):

| Variable | Purpose |
|----------|---------|
| `ISO_NE_USERNAME`, `ISO_NE_PASSWORD` | ISO-NE Web Services API |
| `NOAA_TOKEN` | Optional NOAA CDO (future pulls) |
| `PANELCAST_DATA_USE_SYNTHETIC_IF_MISSING` | `true` = demo data when ISO-NE unavailable |
| `PANELCAST_AGENTS_PANEL` | Comma-separated agent list |
| `PANELCAST_UNCERTAINTY_ALPHA` | `0.1` → 90% prediction interval |
| `PANELCAST_ORCH_RUNS_DIR` | Audit bundle directory (default: `runs`) |

---

## Development

```bash
pytest tests/ -q
pip install -e ".[dev,dl,orch]"   # optional PyTorch + LangGraph
```

---

## Citation

If you use this code, cite the CUAD method (paper in preparation):

> CUAD: Calibrated Uncertainty from Agent Disagreement for Short-Term Load Forecasting.

Code: https://github.com/anacodicAI-labs/cuad-stlf

---

## License

TBD — check repository default license before redistribution.
