#!/bin/bash -l
# =============================================================================
# CUAD-STLF — BU SCC GPU Job Script
# Submit with:  qsub scc/run_cuad.sh
# Monitor with: qstat -u $USER
# =============================================================================

# ----- Job identity ----------------------------------------------------------
#$ -N cuad_stlf
#$ -j y
#$ -o scc/logs/cuad_$JOB_ID.log

# ----- Resources -------------------------------------------------------------
#$ -P llm-plastsurg  # <-- CHANGE to your SCC project name
#$ -l gpus=1         # 1 GPU (V100 or A100 depending on availability)
#$ -l gpu_c=7.0      # Minimum compute capability (7.0 = V100, 8.0 = A100)
#$ -pe omp 8         # 8 CPU cores to feed the GPU
#$ -l h_rt=12:00:00  # 12-hour hard wall time (Prophet baseline takes a long time)
#$ -l mem_per_core=8G

# ----- Email notifications (optional) ----------------------------------------
# #$ -m bea
# #$ -M your_bu_email@bu.edu

# =============================================================================
# Environment Setup
# =============================================================================

set -euo pipefail

PROJECT_DIR="/projectnb/llm-plastsurg/kms-energy"  # <-- adjusted for your new SCC directory
CODE_DIR="$PROJECT_DIR/code"
LOG_DIR="$PROJECT_DIR/scc/logs"
mkdir -p "$LOG_DIR"

echo "============================================"
echo "  CUAD-STLF SCC Run"
echo "  Job ID   : $JOB_ID"
echo "  Host     : $(hostname)"
echo "  Date     : $(date)"
echo "  GPU      : $CUDA_VISIBLE_DEVICES"
echo "============================================"

# Load modules
module load python3/3.10
module load cuda/12.2

# Activate virtual environment (create on first run if missing)
VENV="$CODE_DIR/.venv"
if [ ! -d "$VENV" ]; then
    echo "[setup] Creating virtual environment..."
    python3 -m venv "$VENV"
    source "$VENV/bin/activate"
    pip install --upgrade pip -q
    pip install -e "$CODE_DIR/[dev]" -q
    echo "[setup] Dependencies installed."
else
    source "$VENV/bin/activate"
    echo "[setup] Virtual environment activated."
fi

# Confirm GPU is visible to PyTorch
python3 -c "import torch; print(f'[torch] CUDA available: {torch.cuda.is_available()}, device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU\"}')"

# Use the SCC-specific .env (full panel, no synthetic fallback)
cp "$PROJECT_DIR/scc/.env.scc" "$CODE_DIR/.env"
echo "[config] Loaded SCC environment."

# =============================================================================
# Pipeline Execution
# =============================================================================

# Force Python to stream output immediately so tail -f shows live progress
export PYTHONUNBUFFERED=1

cd "$CODE_DIR"

# Step 1: Build data (fetch + feature engineering + splits)
echo ""
echo "--- Step 1: build-data ---"
python main.py build-data
echo "[done] build-data"

# Step 2: Full forecasting pipeline (all agents, full calibration)
echo ""
echo "--- Step 2: run pipeline ---"
python main.py run --region ISO-NE --horizon 24
echo "[done] run"

# Step 3: Full benchmark evaluation + ablation study
echo ""
echo "--- Step 3: evaluation ---"
python main.py eval --benchmark
echo "[done] eval --benchmark"

# Step 4: Cross-validation evaluation (paper table)
echo ""
echo "--- Step 4: cv-eval ---"
python main.py cv-eval
echo "[done] cv-eval"

# Step 5: Ablation study (agent and conformal)
echo ""
echo "--- Step 5: ablation ---"
python main.py eval --ablation
echo "[done] eval --ablation"

# Step 6: Carbon-Aware Scheduler (Phase B)
echo ""
echo "--- Step 6: carbon scheduler ---"
python carbon_sim.py
echo "[done] carbon_sim"

echo ""
echo "============================================"
echo "  All steps completed successfully."
echo "  Results in: $CODE_DIR/results/"
echo "  Run logs  : $CODE_DIR/runs/"
echo "  Job log   : $LOG_DIR/cuad_$JOB_ID.log"
echo "============================================"
