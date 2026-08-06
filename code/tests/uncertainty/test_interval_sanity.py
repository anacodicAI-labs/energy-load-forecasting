from __future__ import annotations

import numpy as np
import pandas as pd

from cuad.config.settings import get_settings
from cuad.uncertainty.conformal import apply_interval, fit_split_conformal


def test_interval_is_physically_plausible():
    """A produced load interval must be physically plausible.

    Guards against the class of bug where an inflated q_hat and a corrupted
    spread produced [-62404, +79123] MW. Load cannot be negative, hi must
    exceed lo, and the width must not dwarf the point forecast.
    """
    s = get_settings()
    features = pd.read_parquet(s.features_path)
    load = features["load_mw"].to_numpy(dtype=float)

    # Produce an interval through the real R4 conformal path on MW-scale data.
    spread_proxy = float(np.std(np.diff(load)))
    cal_point = list(load[:-1][-400:])
    cal_y = list(load[1:][-400:])
    cal_spread = [spread_proxy] * len(cal_point)
    q_hat = fit_split_conformal(cal_point, cal_spread, cal_y, alpha=0.1)

    point = list(load[-24:])
    spread = [spread_proxy] * len(point)
    interval = apply_interval(point, spread, q_hat, alpha=0.1)

    assert all(lo >= 0.0 for lo in interval.lo), "load lower bound must be non-negative"
    assert all(hi > lo for lo, hi in zip(interval.lo, interval.hi)), "hi must exceed lo"
    assert all(
        (hi - lo) < 2.0 * p for p, lo, hi in zip(point, interval.lo, interval.hi)
    ), "interval width must be < 2x the point forecast"
