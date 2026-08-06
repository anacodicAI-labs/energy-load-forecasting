from __future__ import annotations

import pytest


def test_evaluate_cuad_returns_interval_metrics():
    """evaluate('cuad') routes through run_baseline -> cuad_interval, which
    returns aligned y_true/point/lo/hi, so interval metrics must be non-null.
    """
    
    from cuad.config.settings import get_settings
    from cuad.eval.runner import evaluate

    s = get_settings()
    if not s.features_path.is_file():
        pytest.skip("features not built")

    row = evaluate("cuad", horizon=24)

    assert row["method"] == "cuad"
    assert row["horizon"] == 24
    for key in ("PICP", "PINAW", "Winkler"):
        assert key in row, f"missing metric {key}"
        assert row[key] is not None, f"{key} is None, interval bounds were not produced"
