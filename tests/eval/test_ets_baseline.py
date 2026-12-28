"""The ETS benchmark row: Holt-Winters with a damped additive trend."""

from __future__ import annotations

import numpy as np
import pandas as pd

from cuad.eval.baselines import ets_forecast


def _series(days: int = 28) -> pd.DataFrame:
    t = np.arange(24 * days)
    rng = np.random.default_rng(0)
    y = 14_000 + 2_500 * np.sin(2 * np.pi * (t % 24 - 6) / 24) + rng.normal(0, 150, t.size)
    return pd.DataFrame({"load_mw": y})


def test_ets_uses_a_damped_trend(monkeypatch):
    import statsmodels.tsa.holtwinters as hw

    seen: dict = {}
    real = hw.ExponentialSmoothing

    class Spy(real):
        def __init__(self, *args, **kwargs):
            seen.update(kwargs)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(hw, "ExponentialSmoothing", Spy)
    ets_forecast(_series(), 24)
    assert seen["trend"] == "add" and seen["damped_trend"] is True
    assert seen["seasonal"] == "add" and seen["seasonal_periods"] == 24


def test_ets_from_a_midnight_origin_stays_in_the_daily_range():
    """An undamped trend fitted at midnight runs the overnight fall on all day; damped must not."""
    hist = _series()
    out = np.asarray(ets_forecast(hist, 24))
    lo, hi = hist["load_mw"].min(), hist["load_mw"].max()
    span = hi - lo
    assert out.shape == (24,) and np.isfinite(out).all()
    assert (out > lo - 0.25 * span).all() and (out < hi + 0.25 * span).all()
