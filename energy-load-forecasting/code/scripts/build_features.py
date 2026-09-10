#!/usr/bin/env python3
"""Build features.parquet + splits.json."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cuad.data.feature_builder import build_dataset
from cuad.data.leakage_audit import assert_no_leakage

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=None, help="Build from N days of raw data")
    args = parser.parse_args()
    features, splits = build_dataset(days=args.days)
    report = assert_no_leakage(features)
    if not report.passed:
        raise SystemExit(f"Leakage audit failed: {report.violations}")
    print(f"OK: {len(features)} rows, region={splits.get('region')}, audit={report.passed}")
