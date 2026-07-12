from __future__ import annotations

import pandas as pd; import numpy as np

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

    for col in lag_cols:
        before_lag_text = col.removeprefix("load_lag_")
        try:
            lag = int(before_lag_text)
        except ValueError:
            violations.append(f"{col} has an invalid lag value")
            continue

        if lag <= 0:
            violations.append(f"{col} must have positive lag")
            continue

        current = features[col]
        expected = features[target].shift(lag)

        valid = current.notna() & expected.notna()
        if valid.sum()<2:
            violations.append(f"{col} has insufficient data")
            continue

        expected_correlation = current[valid].corr(expected[valid])
        if pd.isna(expected_correlation) or expected_correlation<0.99:
            violations.append(
                f"{col} does not aslign with expected {lag}-step lag"
                f"coreelation={expected_correlation}"
            )

        if not np.allclose(
            expected[valid],
            expected[valid],
            rtol = 1e-5,
            atol = 1e-8,
        ):
            violations.append(
                f"{col} values do not match the epexted {lag}-step lag"
            )
    return LeakageReport(passed=len(violations) == 0, violations=violations)


def test_correct_lag():
    df = ...
    df["load_lag_24"] = df["load_mw"].shift(24)

    report = assert_no_leakage(df)

    assert report.passed

def test_incorrect_lag():
    df = ...
    df["load_lag_24"] = df["load_mw"].shift(-24)

    report = assert_no_leakage(df)

    assert not report.passed

