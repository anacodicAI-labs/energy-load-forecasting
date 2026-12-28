from __future__ import annotations

import numpy as np
import pytest

from cuad.uncertainty.conformal import (
    StreamPoint,
    adaptive_conformal,
    apply_interval,
    apply_per_lead,
    conformal_quantile,
    fit_per_lead,
    fit_split_conformal,
    resolve_beta,
)

# --- the exact conformal quantile (Eq. 4) ---------------------------------


def test_conformal_quantile_is_the_exact_order_statistic():
    rng = np.random.default_rng(0)
    scores = rng.permutation(np.arange(1.0, 101.0))  # 1..100
    # ceil(101 * 0.9) = 91 -> the 91st smallest, no interpolation
    assert conformal_quantile(scores, 0.1) == 91.0


def test_conformal_quantile_integer_rank_is_not_bumped_by_float_error():
    # (9 + 1) * (1 - 0.1) is 9 in exact arithmetic; it must not round up to 10.
    assert conformal_quantile(np.arange(1.0, 10.0), 0.1) == 9.0
    assert conformal_quantile(np.arange(1.0, 20.0), 0.1) == 18.0  # ceil(20 * 0.9) = 18


def test_conformal_quantile_too_few_scores_falls_back_to_max():
    assert conformal_quantile([3.0, 1.0, 2.0], 0.1) == 3.0  # rank 4 > n = 3
    assert conformal_quantile([], 0.1) == 1.0


# --- beta -----------------------------------------------------------------


def test_resolve_beta_rules():
    spreads = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert resolve_beta("median", spreads) == 30.0
    assert resolve_beta("p0", spreads) == 10.0
    assert resolve_beta("P100", spreads) == 50.0
    assert resolve_beta("0", spreads) == 0.0
    assert resolve_beta(250.5, spreads) == 250.5
    assert resolve_beta("median", []) == 0.0
    for bad in ("-1", "p150", "mean"):
        with pytest.raises(ValueError):
            resolve_beta(bad, spreads)


def test_beta_keeps_agreeing_hours_from_inflating_q_hat():
    # A tenth of calibration hours have the models in exact agreement (spread 0).
    rng = np.random.default_rng(1)
    n = 1000
    spread = np.where(np.arange(n) % 10 == 0, 0.0, 200.0)
    point = np.full(n, 10_000.0)
    y = point + rng.normal(0, 150, n)

    q_no_floor = fit_split_conformal(point, spread, y, 0.1)
    beta = resolve_beta("median", spread)
    q_floor = fit_split_conformal(point, spread, y, 0.1, beta=beta)

    assert q_no_floor > 1e5          # |err| / 1e-6 dominates the quantile
    assert q_floor < 5.0             # sane once spread + beta >= beta > 0
    iv = apply_interval([10_000.0], [0.0], q_floor, beta=beta)
    assert iv.hi[0] - iv.lo[0] == pytest.approx(2 * q_floor * beta)  # still a real width


# --- per-lead calibration -------------------------------------------------


def test_fit_per_lead_uses_only_each_leads_scores():
    horizon, origins = 3, 50
    rng = np.random.default_rng(2)
    point = np.zeros(origins * horizon)
    spread = np.ones(origins * horizon)
    # lead k errors are scaled by (k + 1): lead 3 is three times lead 1
    y = (rng.normal(0, 1, (origins, horizon)) * np.array([1.0, 2.0, 3.0])).ravel()

    cal = fit_per_lead(point.tolist(), spread.tolist(), y.tolist(), horizon, 0.1, beta=0.5)

    scores = (np.abs(y) / 1.5).reshape(origins, horizon)
    assert cal.q_hat == [conformal_quantile(scores[:, k], 0.1) for k in range(horizon)]
    assert cal.beta == 0.5 and cal.n == [origins] * horizon
    assert cal.q_hat[0] < cal.q_hat[1] < cal.q_hat[2]


def test_per_lead_fixes_coverage_that_pooling_only_gets_on_average():
    """Error grows with lead time but the spread does not.

    One pooled factor then over-covers the first hours and under-covers the
    last; a factor per lead covers every lead. Exchangeable simulated data.
    """
    rng = np.random.default_rng(3)
    horizon, origins = 24, 1500
    sigma = np.linspace(50.0, 500.0, horizon)

    def draw():
        point = np.full((origins, horizon), 10_000.0)
        spread = np.full((origins, horizon), 100.0)
        y = point + rng.normal(0.0, 1.0, (origins, horizon)) * sigma
        return point.ravel(), spread.ravel(), y.ravel()

    cp, cs, cy = draw()
    tp, ts, ty = draw()
    beta = resolve_beta("median", cs)

    def coverage_by_lead(iv):
        hit = (ty >= np.array(iv.lo)) & (ty <= np.array(iv.hi))
        return hit.reshape(origins, horizon).mean(axis=0)

    pooled = coverage_by_lead(apply_interval(tp, ts, fit_split_conformal(cp, cs, cy, 0.1, beta=beta), beta=beta))
    per_lead = coverage_by_lead(apply_per_lead(tp, ts, fit_per_lead(cp, cs, cy, horizon, 0.1, beta=beta)))

    assert pooled[0] > 0.97 and pooled[-1] < 0.85          # right on average, wrong per lead
    assert np.all(np.abs(per_lead - 0.9) < 0.035)          # every lead near target


def test_apply_per_lead_tiles_over_blocks_and_records_factors():
    cal = fit_per_lead([0.0] * 4, [1.0] * 4, [1.0, 2.0, 1.0, 2.0], 2, 0.5, beta=1.0)
    iv = apply_per_lead([10.0, 10.0, 20.0, 20.0], [0.0, 1.0, 0.0, 1.0], cal, alpha=0.5)
    q1, q2 = cal.q_hat
    assert iv.hi == [10.0 + q1 * 1.0, 10.0 + q2 * 2.0, 20.0 + q1 * 1.0, 20.0 + q2 * 2.0]
    assert iv.q_hat_by_lead == [q1, q2] and iv.beta == 1.0
    assert iv.q_hat == pytest.approx((q1 + q2) / 2)


def test_per_lead_shape_errors():
    with pytest.raises(ValueError, match="multiple of horizon"):
        fit_per_lead([0.0] * 5, [1.0] * 5, [0.0] * 5, 2, 0.1)
    cal = fit_per_lead([0.0] * 4, [1.0] * 4, [0.0] * 4, 2, 0.1)
    with pytest.raises(ValueError, match="blocks"):
        apply_per_lead([0.0] * 3, [1.0] * 3, cal)
    empty = fit_per_lead([], [], [], 3, 0.1)
    assert empty.q_hat == [1.0, 1.0, 1.0]


# --- ACI uses beta too ----------------------------------------------------


def test_adaptive_interval_uses_spread_plus_beta():
    iv = next(adaptive_conformal([StreamPoint(100.0, 1.0, 150.0)], alpha=0.1, beta=4.0))
    assert (iv.lo[0], iv.hi[0]) == (95.0, 105.0)  # initial q_hat 1.0 x (1 + 4)
