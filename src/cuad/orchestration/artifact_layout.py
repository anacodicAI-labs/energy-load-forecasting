from __future__ import annotations

from pathlib import Path
from typing import Final

CUAD_BUNDLE_LAYOUT: Final[dict[str, str]] = {
    "r1_features": "r1_features.json",
    "r2_panel": "r2_panel.json",
    "r3_aggregate": "r3_aggregate.json",
    "r4_calibrate": "r4_calibrate.json",
    "r5_output": "r5_output.json",
    "telemetry": "telemetry.jsonl",
}


def run_dir(base: Path, run_id: str) -> Path:
    return base / run_id


def artifact_path(base: Path, run_id: str, name: str) -> Path:
    return run_dir(base, run_id) / CUAD_BUNDLE_LAYOUT[name]


def index_path(base: Path, run_id: str) -> Path:
    return run_dir(base, run_id) / "meta" / "index.json"
