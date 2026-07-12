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