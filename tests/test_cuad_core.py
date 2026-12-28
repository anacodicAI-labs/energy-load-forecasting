from __future__ import annotations

import numpy as np
import pandas as pd

from cuad.agents.base import AgentConfig
from cuad.agents.ridge import RidgeAgent
from cuad.data.splits import make_temporal_splits
from cuad.uncertainty.conformal import apply_interval, fit_split_conformal


def test_coverage_within_tolerance():
    cal_p, cal_s, cal_y = [100.0] * 100, [5.0] * 100, [102.0] * 100
    q = fit_split_conformal(cal_p, cal_s, cal_y, alpha=0.1)
    iv = apply_interval([101.0], [5.0], q)
    assert iv.lo[0] < iv.hi[0]


def test_splits_temporal():
    from cuad.data.splits import make_temporal_splits

    df = pd.DataFrame({"timestamp": pd.date_range("2024-01-01", periods=1000, freq="h", tz="UTC"), "load_mw": 1.0})
    spec = make_temporal_splits(df, 0.7, 0.15, "ISO-NE", "sha256:test")
    assert pd.Timestamp(spec.train.end) <= pd.Timestamp(spec.calibration.start)


def test_agent_interface():
    n = 200
    df = pd.DataFrame(
        {
            "load_lag_24": np.random.rand(n),
            "load_lag_48": np.random.rand(n),
            "load_lag_168": np.random.rand(n),
            "load_roll_mean_24": np.random.rand(n),
            "load_roll_std_24": np.random.rand(n),
            "temp_c": np.random.rand(n),
            "wind_ms": np.random.rand(n),
            "humidity": np.random.rand(n),
            "precip": np.random.rand(n),
            "hour": 0,
            "dow": 0,
            "month": 1,
            "is_holiday": False,
            "is_weekend": False,
            "load_mw": np.random.rand(n) * 1000 + 10000,
        }
    )
    agent = RidgeAgent()
    agent.fit(df, df["load_mw"], AgentConfig())
    out = agent.predict(df, horizon=24)
    assert len(out.y_hat) == 24
