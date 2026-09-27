from __future__ import annotations

import math

import numpy as np
import pytest

from cuad.eval.metrics import adjusted_r2, bootstrap_ci, mape, picp, r2
from cuad.eval.metrics import coverage, pinball, point_metrics, sharpness
from cuad.eval.metrics import dm_test, energy_score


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


# --- R^2 / adjusted R^2 ---------------------------------------------------


def test_r2_perfect_prediction_is_one():
    y = [100.0, 110.0, 120.0, 130.0]
    assert r2(y, y) == pytest.approx(1.0)


def test_r2_mean_predictor_is_zero():
    # Predicting the sample mean everywhere leaves SS_res == SS_tot -> R^2 = 0.
    y = [100.0, 110.0, 120.0, 130.0]
    mean_pred = [115.0] * 4
    assert r2(y, mean_pred) == pytest.approx(0.0)


def test_r2_hand_check():
    # SS_tot = 200, SS_res = 4*25 = 100 -> R^2 = 0.5
    y = [10.0, 20.0, 30.0]          # mean 20, SS_tot = 100 + 0 + 100 = 200
    yhat = [17.0, 20.0, 23.0]       # residuals -7, 0, 7 -> SS_res = 49 + 0 + 49 = 98
    assert r2(y, yhat) == pytest.approx(1.0 - 98.0 / 200.0)


def test_r2_worse_than_mean_is_negative():
    y = [10.0, 20.0, 30.0]
    yhat = [30.0, 20.0, 10.0]
    assert r2(y, yhat) < 0.0


def test_r2_constant_truth_is_nan_not_zero():
    # SS_tot == 0 -> undefined, and must not be silently reported as 0.0 or 1.0.
    assert math.isnan(r2([5.0, 5.0, 5.0], [5.0, 5.1, 4.9]))


def test_adjusted_r2_hand_check():
    y = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0]
    yhat = [12.0, 19.0, 33.0, 38.0, 52.0, 59.0, 73.0, 78.0]
    n, p = len(y), 2
    expected = 1.0 - (1.0 - r2(y, yhat)) * (n - 1) / (n - p - 1)
    assert adjusted_r2(y, yhat, p) == pytest.approx(expected)


def test_adjusted_r2_equals_r2_for_univariate():
    # p = 0 (a univariate baseline) leaves the penalty term at exactly 1.
    y = [10.0, 20.0, 30.0, 40.0]
    yhat = [11.0, 19.0, 32.0, 38.0]
    assert adjusted_r2(y, yhat, 0) == pytest.approx(r2(y, yhat))


def test_adjusted_r2_penalises_more_predictors():
    y = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0]
    yhat = [12.0, 19.0, 33.0, 38.0, 52.0, 59.0, 73.0, 78.0]
    assert adjusted_r2(y, yhat, 4) < adjusted_r2(y, yhat, 1)


def test_adjusted_r2_nan_when_too_few_samples():
    # n - p - 1 <= 0: the adjustment has no meaning, so it must be NaN, not a
    # spuriously large or sign-flipped number.
    y = [10.0, 20.0, 30.0]
    yhat = [11.0, 21.0, 29.0]
    assert math.isnan(adjusted_r2(y, yhat, 2))   # n - p - 1 == 0
    assert math.isnan(adjusted_r2(y, yhat, 5))   # n - p - 1 < 0


def test_adjusted_r2_rejects_negative_predictor_count():
    with pytest.raises(ValueError, match="non-negative"):
        adjusted_r2([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], -1)


def test_point_metrics_includes_r2_and_optional_adj_r2():
    y = [100.0, 110.0, 120.0, 130.0]
    yhat = [101.0, 109.0, 122.0, 128.0]

    without = point_metrics(y, yhat)
    assert "R2" in without
    assert "Adj_R2" not in without   # no predictor count supplied

    with_p = point_metrics(y, yhat, n_features=1)
    assert with_p["R2"] == pytest.approx(without["R2"])
    assert with_p["Adj_R2"] == pytest.approx(adjusted_r2(y, yhat, 1))


def test_energy_score_is_exact_uniform_crps():
    # Uniform(0, 10): E|X - X'| = 10/3. y = 5 inside: E|X - y| = 2.5.
    assert energy_score([5.0], [0.0], [10.0]) == pytest.approx(2.5 - 10 / 6)
    # y = -2 below the interval: E|X - y| is the distance to the midpoint, 7.
    assert energy_score([-2.0], [0.0], [10.0]) == pytest.approx(7.0 - 10 / 6)
    # A zero-width interval is a point forecast: the score is the absolute error.
    assert energy_score([3.0], [1.0], [1.0]) == pytest.approx(2.0)


def test_energy_score_matches_monte_carlo():
    rng = np.random.default_rng(0)
    y, lo, hi = 4.0, 1.0, 9.0
    x = rng.uniform(lo, hi, 200_000)
    x2 = rng.uniform(lo, hi, 200_000)
    mc = np.mean(np.abs(x - y)) - 0.5 * np.mean(np.abs(x - x2))
    assert energy_score([y], [lo], [hi]) == pytest.approx(mc, rel=1e-2)


def test_dm_sign_is_positive_when_first_forecast_is_worse():
    rng = np.random.default_rng(0)
    y = rng.normal(100, 5, 480)
    good = y + rng.normal(0, 1, 480)
    bad = y + rng.normal(0, 5, 480)
    assert dm_test(y, bad, good, h=24)["DM_stat"] > 0
    assert dm_test(y, good, bad, h=24)["DM_stat"] < 0


def test_dm_negative_long_run_variance_falls_back_to_h1():
    # An alternating loss differential (1.5, 0.5, ...) has lag-1 autocovariance
    # -0.25 = -gamma0, so the h=2 long-run variance is negative. It used to be
    # floored at 1e-12, giving a DM statistic around 1e6.
    T = 100
    pred1 = [1.5 if t % 2 == 0 else 0.5 for t in range(T)]
    res = dm_test([0.0] * T, pred1, [0.0] * T, h=2)
    expected = (1.0 / math.sqrt(0.25 / T)) * math.sqrt((T + 1 - 2) / T)
    assert res["DM_stat"] == pytest.approx(expected)
