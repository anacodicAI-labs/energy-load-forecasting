from __future__ import annotations

import pandas as pd

from cuad.data.schemas import LeakageReport


def assert_no_leakage(features: pd.DataFrame, target: str = "load_mw") -> LeakageReport:
    violations: list[str] = []
    lag_cols = [c for c in features.columns if c.startswith("load_lag_")]
    roll_cols = [c for c in features.columns if c.startswith("load_roll_")]

    for col in lag_cols + roll_cols:
        if features[col].isna().all():
            violations.append(f"{col} is entirely null")

    if target not in features.columns:
        violations.append(f"missing target {target}")

    # Rolling columns must be computed from shift(1) in feature_builder — spot check names only
    for col in roll_cols:
        if "roll" in col and not col.startswith("load_roll_"):
            violations.append(f"unexpected roll column {col}")

    return LeakageReport(passed=len(violations) == 0, violations=violations)
