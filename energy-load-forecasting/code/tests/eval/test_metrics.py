from __future__ import annotations

import pytest

from cuad.eval.metrics import bootstrap_ci, mape, picp
from cuad.eval.metrics import coverage, pinball, point_metrics, sharpness


def test_point_metrics_hand_check():
    y = [100.0, 200.0]
    yhat = [110.0, 180.0]
    m = point_metrics(y, yhat)
    assert m["MAE"] == 15.0
    assert m["RMSE"] == pytest.approx(15.811388, rel=1e-3)


def test_coverage_hand_check():
    assert coverage([5.0], [0.0], [10.0]) == 1.0
    assert coverage([15.0], [0.0], [10.0]) == 0.0


def test_pinball():
    assert pinball([100.0], [90.0], tau=0.5) == 5.0


def test_sharpness():
    assert sharpness([0.0], [10.0]) == 10.0


def test_bootstrap_mape_ci_for_perfect_predictions():
    y_true = [100.0, 110.0, 120.0, 130.0]
    lower, upper = bootstrap_ci(
        mape,
        [y_true, y_true],
        horizon=2,
        n_bootstrap=100,
        seed=42,
    )

    assert lower == 0.0
    assert upper == 0.0


def test_bootstrap_picp_ci_for_complete_coverage():
    y_true = [100.0, 110.0, 120.0, 130.0]
    lo = [90.0, 100.0, 110.0, 120.0]
    hi = [110.0, 120.0, 130.0, 140.0]

    lower, upper = bootstrap_ci(
        picp,
        [y_true, lo, hi],
        horizon=2,
        n_bootstrap=100,
        seed=42,
    )

    assert lower == 1.0
    assert upper == 1.0
