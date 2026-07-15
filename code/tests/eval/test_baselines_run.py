from __future__ import annotations

import os

import pytest


def _lightgbm_available() -> bool:
    try:
        import lightgbm  # noqa: F401

        return True
    except OSError:
        return False


def _assert_baseline(name: str) -> None:
    from cuad.config.settings import get_settings
    from cuad.eval.baselines import run_baseline
    import pandas as pd

    s = get_settings()
    if not s.features_path.is_file():
        pytest.skip("features not built")
    features = pd.read_parquet(s.features_path)
    row = run_baseline(name, features, horizon=6)
    assert "point" in row
    assert len(row["point"]) == len(row["y_true"]) and len(row["point"]) > 0


def test_baselines_run():
    # Fast, torch-free baselines only: no panel fit, so they cannot hit the
    # libomp/torch segfault at lstm_agent.py fit on Apple Silicon and stay quick.
    for name in ["seasonal_naive"]:
        _assert_baseline(name)


@pytest.mark.skipif(
    not os.environ.get("PANELCAST_RUN_SLOW_BASELINES"),
    reason="fits the full panel (LSTM/torch) or refits per rolling origin; slow and "
    "cuad segfaults on Apple Silicon. Set PANELCAST_RUN_SLOW_BASELINES=1 to run.",
)
def test_baselines_run_slow():
    # cuad and constant_width fit the full panel (includes the torch LSTM);
    # lightgbm_only refits once per rolling origin. All are slow, so opt-in.
    names = ["constant_width", "cuad"]
    if _lightgbm_available():
        names.insert(0, "lightgbm_only")
    for name in names:
        _assert_baseline(name)
