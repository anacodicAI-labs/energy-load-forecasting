from __future__ import annotations

import numpy as np
import pandas as pd

from cuad.data.leakage_audit import assert_no_leakage


def make_features(n_rows: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(42)

    return pd.DataFrame({
        "load_mw": rng.normal(
            loc=10_000,
            scale=1_000,
            size=n_rows,
        )
    })


def test_correct_lag_passes():
    features = make_features()
    features["load_lag_24"] = features["load_mw"].shift(24)

    report = assert_no_leakage(features)

    assert report.passed
    assert report.violations == []


def test_future_lag_fails():
    features = make_features()
    features["load_lag_24"] = features["load_mw"].shift(-24)

    report = assert_no_leakage(features)

    assert not report.passed
    assert any(
        "load_lag_24" in violation
        for violation in report.violations
    )


def test_off_by_one_lag_fails():
    features = make_features()
    features["load_lag_24"] = features["load_mw"].shift(23)

    report = assert_no_leakage(features)

    assert not report.passed
    assert any(
        "load_lag_24" in violation
        for violation in report.violations
    )


def test_target_copy_fails():
    features = make_features()
    features["load_lag_24"] = features["load_mw"]

    report = assert_no_leakage(features)

    assert not report.passed
    assert any(
        "load_lag_24" in violation
        for violation in report.violations
    )


def test_correct_168_hour_lag_passes():
    features = make_features(n_rows=400)
    features["load_lag_168"] = features["load_mw"].shift(168)

    report = assert_no_leakage(features)

    assert report.passed
    assert report.violations == []


def test_missing_target_fails_without_feature_columns():
    features = pd.DataFrame({"temp_c": [1.0, 2.0, 3.0]})

    report = assert_no_leakage(features)

    assert not report.passed
    assert any("Missing target column" in violation for violation in report.violations)


def test_current_row_rolling_mean_fails():
    features = make_features()
    features["load_roll_mean_24"] = features["load_mw"].rolling(24, min_periods=1).mean()

    report = assert_no_leakage(features)

    assert not report.passed
    assert any(
        "load_roll_mean_24" in violation
        for violation in report.violations
    )


def test_correct_constant_lag_passes():
    features = pd.DataFrame({"load_mw": [100.0] * 50})
    features["load_lag_1"] = features["load_mw"].shift(1)

    report = assert_no_leakage(features)

    assert report.passed
    assert report.violations == []


def test_missing_lag_values_fail_when_expected_exists():
    features = make_features()
    features["load_lag_24"] = features["load_mw"].shift(24)
    features.loc[30, "load_lag_24"] = np.nan

    report = assert_no_leakage(features)

    assert not report.passed
    assert any(
        "load_lag_24" in violation
        for violation in report.violations
    )


def test_future_diff_fails():
    features = make_features()
    features["load_diff_24"] = features["load_mw"].shift(-24) - features["load_mw"].shift(-48)

    report = assert_no_leakage(features)

    assert not report.passed
    assert any(
        "load_diff_24" in violation
        for violation in report.violations
    )
