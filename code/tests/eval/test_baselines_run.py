from __future__ import annotations

import pytest


def _lightgbm_available() -> bool:
    try:
        import lightgbm  # noqa: F401

        return True
    except OSError:
        return False


def test_baselines_run():
    from cuad.config.settings import get_settings
    from cuad.eval.baselines import run_baseline
    import pandas as pd

    s = get_settings()
    if not s.features_path.is_file():
        pytest.skip("features not built")
    features = pd.read_parquet(s.features_path)
    names = ["seasonal_naive", "constant_width", "cuad"]
    if _lightgbm_available():
        names.insert(1, "lightgbm_only")
    for name in names:
        row = run_baseline(name, features, horizon=6)
        assert "point" in row
        assert "y_true" in row
        assert len(row["point"]) == len(row["y_true"])
        assert len(row["point"]) > 0
