#!/bin/bash -l

#$ -N cuad_nbeats
#$ -P rise-grid
#$ -j y
#$ -o scc/logs/nbeats_$JOB_ID.log
#$ -l gpus=1
#$ -l gpu_c=7.0
#$ -pe omp 4
#$ -l h_rt=04:00:00
#$ -l mem_per_core=8G

set -euo pipefail

PROJECT_DIR="$HOME/energy-load-forecasting"
CODE_DIR="$PROJECT_DIR/code"

module load python3/3.13.8
module load cuda/12.8
source "$CODE_DIR/.venv/bin/activate"

cd "$CODE_DIR"

python -c 'import torch; assert torch.cuda.is_available(); print(f"GPU: {torch.cuda.get_device_name(0)}")'

python - <<'PY'
import json

from cuad.config.settings import get_settings
from cuad.eval.runner import evaluate

output_path = get_settings().results_dir / "nbeats_gpu_all_horizons.json"
output_path.parent.mkdir(exist_ok=True)

results = []
for horizon in [1, 4, 12, 24, 48]:
    print(f"Evaluating N-BEATS at horizon {horizon}")
    results.append(evaluate("nbeats", horizon=horizon))
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

print(json.dumps(results, indent=2))
print(f"Wrote {output_path}")
PY
