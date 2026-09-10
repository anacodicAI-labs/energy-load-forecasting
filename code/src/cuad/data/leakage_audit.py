from __future__ import annotations

import numpy as np
import pandas as pd

from cuad.data.schemas import LeakageReport


def _check_matches(
    col: str,
    current: pd.Series,
    expected: pd.Series,
    violations: list[str],
    *,
    skip_first: int = 0,
) -> None:
    if skip_first:
        current = current.iloc[skip_first:]
        expected = expected.iloc[skip_first:]

    expected_available = expected.notna()
    missing = expected_available & current.isna()
    if missing.any():
        violations.append(f"{col} has missing values where expected values exist")

    valid = current.notna() & expected_available
    if valid.sum() == 0:
        violations.append(f"{col} has insufficient data")
        return

    if not np.allclose(
        current[valid],
        expected[valid],
        rtol=1e-5,
        atol=1e-8,
    ):
        violations.append(f"{col} values do not match expected historical values")


def assert_no_leakage(features: pd.DataFrame, target: str = "load_mw") -> LeakageReport:
    violations: list[str] = []
    lag_cols = [c for c in features.columns if c.startswith("load_lag_")]
    roll_cols = [c for c in features.columns if c.startswith("load_roll_")]
    diff_cols = [c for c in features.columns if c.startswith("load_diff_")]

    if target not in features.columns:
        return LeakageReport(
            passed=False,
            violations=[f"Missing target column: {target}"],
        )

    for col in lag_cols + roll_cols + diff_cols:
        if features[col].isna().all():
            violations.append(f"{col} is entirely null")

    for col in roll_cols:
        spec = col.removeprefix("load_roll_")
        try:
            op, window_text = spec.rsplit("_", 1)
            window = int(window_text)
        except ValueError:
            violations.append(f"{col} has an invalid rolling window")
            continue

        if window <= 0:
            violations.append(f"{col} must have positive rolling window")
            continue

        rolling = features[target].shift(1).rolling(window, min_periods=1)
        if op == "mean":
            expected = rolling.mean()
        elif op == "std":
            expected = rolling.std()
        elif op == "max":
            expected = rolling.max()
        elif op == "min":
            expected = rolling.min()
        else:
            violations.append(f"{col} has an unsupported rolling operation")
            continue

        _check_matches(col, features[col], expected, violations, skip_first=window)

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

        _check_matches(col, current, expected, violations)

    for col in diff_cols:
        before_lag_text = col.removeprefix("load_diff_")
        try:
            lag = int(before_lag_text)
        except ValueError:
            violations.append(f"{col} has an invalid diff lag value")
            continue

        if lag <= 0:
            violations.append(f"{col} must have positive diff lag")
            continue

        expected = features[target].shift(lag) - features[target].shift(lag * 2)
        _check_matches(col, features[col], expected, violations, skip_first=lag * 2)

    return LeakageReport(passed=len(violations) == 0, violations=violations)
