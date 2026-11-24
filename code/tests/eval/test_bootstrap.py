"""Block bootstrap over forecast origins and the vectorized metric CIs."""

from __future__ import annotations

import numpy as np
import pytest

from cuad.eval.metrics import (
    SUMMARY_METRICS,
    block_bootstrap_origins,
    bootstrap_ci,
    energy_score,
    hourly_scores,
    mae,
    mape,
    metric_cis,
    picp,
    pinball,
    rmse,
    sharpness,
    winkler,
)
from cuad.eval.runner import score_row


def _data(n_origins=40, h=6, seed=0):
    rng = np.random.default_rng(seed)
    y = 1000 + rng.normal(0, 50, n_origins * h)
    p = y + rng.normal(0, 30, y.size)
    half = rng.uniform(20, 80, y.size)
    return y, p, p - half, p + half


def test_hourly_scores_average_to_the_summary_metrics():
    y, p, lo, hi = _data()
    sc = hourly_scores(y, p, lo, hi, alpha=0.1)
    assert sc["ape"].mean() == pytest.approx(mape(y, p))
    assert np.sqrt(sc["se"].mean()) == pytest.approx(rmse(y, p))
    assert sc["ae"].mean() == pytest.approx(mae(y, p))
    assert sc["covered"].mean() == pytest.approx(picp(y, lo, hi))
    assert sc["width"].mean() == pytest.approx(sharpness(lo, hi))
    assert sc["winkler"].mean() == pytest.approx(winkler(y, lo, hi, alpha=0.1))
    assert sc["pinball"].mean() == pytest.approx((pinball(y, lo, 0.05) + pinball(y, hi, 0.95)) / 2)
    assert sc["energy"].mean() == pytest.approx(energy_score(y, lo, hi))


@pytest.mark.parametrize("block", [1, 4])
def test_vectorized_cis_equal_the_generic_bootstrap(block):
    y, p, lo, hi = _data()
    h = 6
    idx = block_bootstrap_origins(len(y) // h, block=block, n_bootstrap=300, seed=7)
    cis = metric_cis(hourly_scores(y, p, lo, hi, alpha=0.1), horizon=h, idx=idx)
    for metric, fn, arrays in (("MAPE", mape, [y, p]), ("RMSE", rmse, [y, p]), ("PICP", picp, [y, lo, hi])):
        generic = bootstrap_ci(fn, arrays, horizon=h, n_bootstrap=300, seed=7, block=block)
        assert cis[metric] == pytest.approx(generic), metric


def test_moving_blocks_are_runs_of_consecutive_origins():
    idx = block_bootstrap_origins(50, block=5, n_bootstrap=20, seed=1)
    assert idx.shape == (20, 50)
    runs = idx.reshape(20, 10, 5)
    assert (np.diff(runs, axis=2) == 1).all()
    assert idx.min() >= 0 and idx.max() < 50


def test_block_falls_back_to_single_origins_when_too_few():
    a = block_bootstrap_origins(7, block=5, n_bootstrap=10, seed=3)
    b = block_bootstrap_origins(7, block=1, n_bootstrap=10, seed=3)
    assert np.array_equal(a, b)


def test_longer_blocks_widen_the_ci_for_dependent_days():
    # errors that persist for ~10 days: independent days understate the uncertainty
    rng = np.random.default_rng(0)
    h, n = 24, 360
    day_level = np.repeat(rng.normal(0, 1, n // 10), 10)
    err = np.repeat(day_level, h) * 40 + rng.normal(0, 5, n * h)
    y = np.full(n * h, 1000.0)
    sc = hourly_scores(y, y + err)
    width = lambda b: np.diff(metric_cis(sc, horizon=h, idx=block_bootstrap_origins(n, block=b, n_bootstrap=500))["MAE"])[0]  # noqa: E731
    assert width(10) > 1.3 * width(1)


def test_score_row_has_a_ci_on_every_metric():
    y, p, lo, hi = _data()
    row = score_row("x", 6, {"y_true": list(y), "point": list(p), "lo": list(lo), "hi": list(hi)},
                    n_predictors=0, bootstrap_block=3)
    for metric in SUMMARY_METRICS:
        assert row[f"{metric}_CI_lower"] <= row[metric] <= row[f"{metric}_CI_upper"], metric
    point_only = score_row("x", 6, {"y_true": list(y), "point": list(p)}, n_predictors=0)
    assert point_only["MAPE_CI_lower"] is not None and point_only["PICP_CI_lower"] is None
