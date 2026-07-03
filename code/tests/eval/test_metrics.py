from __future__ import annotations

import pytest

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
