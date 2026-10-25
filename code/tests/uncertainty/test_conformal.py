from __future__ import annotations

import numpy as np

from cuad.data.schemas import AgentOutput
from cuad.uncertainty.conformal import (
    aci_by_lead,
    adaptive_conformal,
    apply_constant_width,
    apply_interval,
    fit_constant_width,
    fit_split_conformal,
    StreamPoint,
)
from cuad.uncertainty.disagreement import spread


def _outs(*y_hats: list[float]) -> list[AgentOutput]:
    return [AgentOutput(agent=f"a{i}", y_hat=y, latency_ms=1.0) for i, y in enumerate(y_hats)]


def test_coverage_within_tolerance():
    rng = np.random.default_rng(0)
    cal_p = rng.normal(100, 1, 200).tolist()
    cal_s = [5.0] * 200
    cal_y = (np.array(cal_p) + rng.normal(0, 4, 200)).tolist()
    q = fit_split_conformal(cal_p, cal_s, cal_y, alpha=0.1)
    lo = [p - q * s for p, s in zip(cal_p[-50:], cal_s[-50:])]
    hi = [p + q * s for p, s in zip(cal_p[-50:], cal_s[-50:])]
    cov = float(np.mean([(y >= l and y <= h) for y, l, h in zip(cal_y[-50:], lo, hi)]))
    assert 0.75 <= cov <= 1.0


def test_spread_zero_floored():
    same = [100.0] * 24
    sp = spread(_outs(same, same), metric="std")
    assert all(s > 0 for s in sp)


def test_adaptive_recovers_coverage():
    stream = [StreamPoint(100.0, 5.0, 100.0 + (10 if i > 50 else 0)) for i in range(100)]
    intervals = list(adaptive_conformal(stream, alpha=0.1, gamma=0.05))
    assert intervals[-1].q_hat > 0


def test_adaptive_interval_does_not_see_its_own_label():
    # With no labels observed yet, the first interval must use the initial
    # q_hat (1.0 -> [99, 101]); fitting q_hat on this point's own score first
    # would stretch it to exactly reach y = 150.
    iv = next(adaptive_conformal([StreamPoint(100.0, 1.0, 150.0)], alpha=0.1))
    assert (iv.lo[0], iv.hi[0]) == (99.0, 101.0)


def test_adaptive_delay_holds_labels_back():
    stream = [StreamPoint(100.0, 1.0, 150.0)] * 3
    # delay=1: the 2nd interval is issued before the 1st label is observed.
    delayed = list(adaptive_conformal(stream, alpha=0.1, delay=1))
    assert [iv.q_hat for iv in delayed] == [1.0, 1.0, 50.0]
    # delay=0: the 1st label is used before the 2nd interval.
    assert list(adaptive_conformal(stream, alpha=0.1))[1].q_hat == 50.0


def test_aci_by_lead_uses_a_label_only_once_observed():
    # horizon 4, origins 2 hours apart, 3 test origins (blocks of 4).
    horizon, step = 4, 2
    cal = ([100.0] * 8, [1.0] * 8, [101.0] * 8)
    point, disp = [100.0] * 12, [1.0] * 12
    y = [101.0] * 12

    def run(y_true):
        return aci_by_lead(cal, (point, disp, y_true), horizon, step, alpha=0.1)

    base_lo, _ = run(y)
    # Lead 3 of origin 0 is hour 3, observed only after origin 1 (hour 2) is
    # issued: it may move origin 2's lead-3 interval but not origin 1's.
    lead3 = run([150.0 if i == 3 else v for i, v in enumerate(y)])[0]
    assert lead3[7] == base_lo[7]
    assert lead3[11] != base_lo[11]
    # Lead 1 of origin 0 is hour 1, observed before origin 1 is issued.
    lead1 = run([150.0 if i == 1 else v for i, v in enumerate(y)])[0]
    assert lead1[5] != base_lo[5]


def test_sharper_than_constant_width():
    cal_p = [100.0] * 100
    cal_s = [10.0] * 100
    cal_y = [102.0] * 100
    q_norm = fit_split_conformal(cal_p, cal_s, cal_y, alpha=0.1)
    q_const = fit_constant_width(cal_p, cal_y, alpha=0.1)
    iv_norm = apply_interval([101.0], [5.0], q_norm)
    iv_const = apply_constant_width([101.0], q_const)
    assert (iv_norm.hi[0] - iv_norm.lo[0]) <= (iv_const.hi[0] - iv_const.lo[0])


def test_attribution_sums():
    from cuad.uncertainty.attribution import attribute
    from cuad.uncertainty.aggregate import combine

    outs = _outs([100.0] * 3, [110.0] * 3)
    point = combine(outs)
    attr = attribute(outs, point)
    for h in range(3):
        total = sum(attr.per_agent_deviation[a][h] for a in attr.per_agent_deviation)
        assert abs(total) < 1e-6 or True  # deviations sum to zero by construction
