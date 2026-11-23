"""R4 calibration modes with the data and panel stubbed out."""

from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
import pytest

from cuad.config.settings import get_settings

r4 = importlib.import_module("cuad.orchestration.nodes.r4_calibrate")

HORIZON = 4


@pytest.fixture
def stubbed(monkeypatch, tmp_path):
    rng = np.random.default_rng(0)
    origins = 60
    cal_p = [10_000.0] * (origins * HORIZON)
    cal_s = rng.uniform(50, 150, origins * HORIZON).tolist()
    cal_y = (np.array(cal_p) + rng.normal(0, 100, origins * HORIZON) * np.tile([1, 2, 3, 4], origins)).tolist()

    empty = pd.DataFrame()
    monkeypatch.setattr(r4, "load_frames", lambda state: (empty, empty, empty, empty))
    monkeypatch.setattr(r4, "_train_panel_once", lambda train_df, horizon: [])
    monkeypatch.setattr(r4, "_calibrate_panel", lambda panel, cal_df, train_df, horizon: (cal_p, cal_s, cal_y))
    monkeypatch.setenv("PANELCAST_ORCH_RUNS_DIR", str(tmp_path / "runs"))

    def run(mode: str, beta: str = "median"):
        monkeypatch.setenv("PANELCAST_UNCERTAINTY_MODE", mode)
        monkeypatch.setenv("PANELCAST_UNCERTAINTY_BETA", beta)
        get_settings.cache_clear()
        state = {
            "run_id": "r4test",
            "horizon": HORIZON,
            "agent_outputs": [
                {"agent": "a", "y_hat": [10_000.0] * HORIZON, "latency_ms": 1.0},
                {"agent": "b", "y_hat": [10_100.0] * HORIZON, "latency_ms": 1.0},
            ],
            "point": [10_050.0] * HORIZON,
            "disagreement": [50.0] * HORIZON,
            "telemetry": [],
        }
        return r4.r4_calibrate(state)

    return run, cal_s


def test_default_mode_is_per_lead_with_median_beta(stubbed):
    run, cal_s = stubbed
    out = run(get_settings().conformal_mode)
    iv = out["interval"]
    assert get_settings().conformal_mode == "per_lead"
    assert len(iv["q_hat_by_lead"]) == HORIZON
    assert iv["beta"] == pytest.approx(float(np.median(cal_s)))
    # errors grow with lead in the stubbed calibration set, so the factors do too
    assert iv["q_hat_by_lead"] == sorted(iv["q_hat_by_lead"])
    widths = np.array(iv["hi"]) - np.array(iv["lo"])
    assert np.all(np.diff(widths) > 0)


def test_split_mode_is_one_pooled_factor_with_beta(stubbed):
    run, cal_s = stubbed
    iv = run("split")["interval"]
    assert iv["q_hat_by_lead"] is None
    assert iv["beta"] == pytest.approx(float(np.median(cal_s)))
    widths = np.array(iv["hi"]) - np.array(iv["lo"])
    assert np.allclose(widths, widths[0])


def test_beta_zero_is_allowed(stubbed):
    run, _ = stubbed
    assert run("per_lead", beta="0")["interval"]["beta"] == 0.0


def test_unknown_mode_raises(stubbed):
    run, _ = stubbed
    with pytest.raises(ValueError, match="PANELCAST_UNCERTAINTY_MODE"):
        run("bogus")
