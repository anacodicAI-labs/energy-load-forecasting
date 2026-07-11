# CUAD-STLF: Local vs. SCC Execution Guide

This document explains the difference between running the forecasting pipeline locally on your MacBook versus running it on the Boston University Shared Computing Cluster (SCC).

## The Calibration Performance Bottleneck

The pipeline's uncertainty calibration stage (`r4_calibrate.py`) historically retrained the entire panel of AI agents 50 times in a row to calculate conformal prediction intervals. 

While fast statistical models (Ridge, LightGBM) complete this in seconds, deep learning models (LSTM) take roughly 5-10 minutes per step on a standard CPU. This meant that a local run could take **up to 8 hours** and appear to hang.

To fix this while maintaining scientific rigor, we introduced the `PANELCAST_UNCERTAINTY_FAST_CALIBRATION` environment variable.

## Execution Modes

### 1. Local Development (Fast Mode)
**Target runtime:** ~2-3 minutes 

When running locally, your `code/.env` file sets:
```ini
PANELCAST_UNCERTAINTY_FAST_CALIBRATION=true
PANELCAST_UNCERTAINTY_CAL_MAX_STEPS=20
```
This forces the calibration loop to only use fast models (Ridge and LightGBM) for 20 steps, skipping the expensive LSTM retraining. The LSTM model is still trained once for the main prediction (`r2_panel`), but it is excluded from the exhaustive calibration loop. This is perfect for local testing and development.

### 2. SCC GPU Benchmarking (Full Mode)
**Target runtime:** ~25 minutes

For the final paper benchmarks, you want the true conformal calibration using the exact full panel. The SCC provides GPUs (V100/A100) which cut the LSTM training time down to seconds. 

The SCC configuration (`scc/.env.scc`) sets:
```ini
PANELCAST_UNCERTAINTY_FAST_CALIBRATION=false
PANELCAST_UNCERTAINTY_CAL_MAX_STEPS=50
```
This forces the pipeline to retrain the **entire panel** (including LSTM and Foundation TS) for all 50 calibration steps, exactly as the original code intended.

## How to Run on SCC

1. **Update Credentials**: Ensure your real API keys are saved in `code/.env` locally.
2. **Transfer Code**: Copy your entire project directory to the SCC:
   ```bash
   scp -r ~/Downloads/degrees/PROJ__NLP/energy-load-forecasting your_bu_id@scc1.bu.edu:~/
   ```
3. **Connect to SCC**:
   ```bash
   ssh your_bu_id@scc1.bu.edu
   ```
4. **Submit the Job**:
   ```bash
   cd ~/energy-load-forecasting
   chmod +x scc/run_cuad.sh
   qsub scc/run_cuad.sh
   ```

The `run_cuad.sh` script automatically copies the `scc/.env.scc` config into the `code/` folder before execution, ensuring the pipeline uses the GPU-optimized full calibration mode.

You can monitor your job status at any time using:
```bash
qstat -u $USER
```
