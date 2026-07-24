#!/bin/bash -l

#$ -N cuad_bootstrap
#$ -P rise-grid
#$ -j y
#$ -o scc/logs/bootstrap_$JOB_ID.log
#$ -l gpus=1
#$ -l gpu_c=7.0
#$ -pe omp 4
#$ -l h_rt=12:00:00
#$ -l mem_per_core=8G

set -euo pipefail

PROJECT_DIR="$HOME/energy-load-forecasting"
CODE_DIR="$PROJECT_DIR/code"

module load python3/3.13.8
module load cuda/12.8
source "$CODE_DIR/.venv/bin/activate"

cd "$CODE_DIR"

python -c 'import torch; assert torch.cuda.is_available(); print(f"GPU: {torch.cuda.get_device_name(0)}")'
python main.py eval --benchmark