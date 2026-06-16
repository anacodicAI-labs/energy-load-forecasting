from __future__ import annotations

import json
import os
import sys
from pathlib import Path
import pandas as pd

# Add src to python path
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root / "src"))

from cuad.config.settings import get_settings
from cuad.data.feature_builder import build_dataset
from cuad.eval.runner import run_evaluation


def run_multiregion():
    regions = ["ISO-NE", "PJM", "MISO"]
    s = get_settings()
    
    # Store all regional results
    all_results = {}
    
    for r in regions:
        print(f"\n==========================================")
        print(f"Running experiments for region: {r}")
        print(f"==========================================\n")
        
        # Override data region
        os.environ["PANELCAST_DATA_REGION"] = r
        
        # Clear cache/settings lru cache to pick up the new region
        from cuad.config.settings import get_settings
        get_settings.cache_clear()
        
        # Re-build settings object
        current_settings = get_settings()
        
        # Remove existing processed parquet files to force rebuild for this region
        if current_settings.features_path.is_file():
            current_settings.features_path.unlink()
        if current_settings.splits_path.is_file():
            current_settings.splits_path.unlink()
            
        try:
            # Build dataset for this region
            print(f"Building dataset for {r}...")
            build_dataset(current_settings)
            
            # Run evaluations
            print(f"Evaluating models for {r}...")
            run_evaluation(write_table=False)
            
            # Read results
            res_path = current_settings.project_root / "results" / "cuad_metrics.json"
            if res_path.is_file():
                with open(res_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    all_results[r] = data["rows"]
        except Exception as e:
            print(f"Failed region {r}: {e}")
            
    # Compile a beautiful multi-region summary table
    if not all_results:
        print("No multi-region results compiled.")
        return
        
    print("\nWriting multi-region summary table...")
    lines = [
        "# CUAD Multi-Region Benchmark Results",
        "",
        "| Region | Method | Horizon | MAPE (%) | RMSE | PICP | PINAW | CWC | Winkler | Energy Score |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    
    # Display results for horizon = 24 (default)
    for r, rows in all_results.items():
        for row in rows:
            if row.get("horizon") != 24:
                continue
                
            vals = [
                r,
                row.get("method", "-"),
                str(row.get("horizon", "-")),
                f"{row.get('MAPE', 0.0):.2f}",
                f"{row.get('RMSE', 0.0):.2f}",
                f"{row.get('PICP', 0.0):.3f}" if row.get("PICP") is not None else "-",
                f"{row.get('PINAW', 0.0):.3f}" if row.get("PINAW") is not None else "-",
                f"{row.get('CWC', 0.0):.3f}" if row.get("CWC") is not None else "-",
                f"{row.get('Winkler', 0.0):.2f}" if row.get("Winkler") is not None else "-",
                f"{row.get('Energy_Score', 0.0):.2f}" if row.get("Energy_Score") is not None else "-",
            ]
            lines.append("| " + " | ".join(vals) + " |")
            
    output_path = s.project_root / "results" / "MULTIREGION_RESULTS.md"
    output_path.parent.mkdir(exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Multi-region summary written to {output_path}")


if __name__ == "__main__":
    run_multiregion()
