"""One small synthetic dataset + forecast store, shared by the store tests.

Panel ridge + lightgbm + quantile (no torch / chronos needed), horizon 12,
daily local-midnight origins, fraction split (too short for calendar years).
"""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import pytest

H = 12
PANEL = "ridge,lightgbm,quantile"


def _env(mp: pytest.MonkeyPatch, root) -> None:
    mp.setenv("PROJECT_ROOT", str(root))
    mp.setenv("PANELCAST_AGENTS_PANEL", PANEL)
    mp.setenv("PANELCAST_EVAL_HORIZONS", str(H))
    mp.setenv("PANELCAST_EVAL_ORIGIN_HOUR", "0")
    mp.setenv("PANELCAST_AGENTS_USE_TUNED_PARAMS", "false")
    from cuad.config.settings import get_settings

    get_settings.cache_clear()


@pytest.fixture(scope="session")
def store_root(tmp_path_factory):
    """Synthetic features + splits written under a temp project root."""
    from cuad.data.cache import config_hash
    from cuad.data.feature_builder import DataConfig, build_features
    from cuad.data.regimes import tag_regimes
    from cuad.data.sources.synthetic import generate_synthetic_load, generate_synthetic_weather
    from cuad.data.splits import make_temporal_splits, save_splits

    root = tmp_path_factory.mktemp("store_project")
    load = generate_synthetic_load(datetime(2024, 1, 1, tzinfo=timezone.utc), hours=100 * 24)
    weather = generate_synthetic_weather(pd.DatetimeIndex(load["timestamp"]))
    features = build_features(load, weather, DataConfig())
    spec = make_temporal_splits(features, 0.7, 0.15, "ISO-NE", config_hash({"test": "store"}))
    train_mask = pd.to_datetime(features["timestamp"], utc=True) <= pd.Timestamp(spec.train.end)
    features, spec.regime_thresholds = tag_regimes(features, train_mask)
    out = root / "data" / "processed" / "ISO-NE"
    out.mkdir(parents=True)
    features.to_parquet(out / "features.parquet", index=False)
    save_splits(spec, out / "splits.json")
    return root


@pytest.fixture(scope="session")
def built(store_root):
    """(features, fitted panel, store, meta), generated once with the panel kept for comparisons."""
    from cuad.config.settings import get_settings
    from cuad.eval.baselines import train_eval_panel
    from cuad.eval.forecast_store import generate_forecasts

    with pytest.MonkeyPatch.context() as mp:
        _env(mp, store_root)
        s = get_settings()
        features = pd.read_parquet(s.features_path)
        panel = train_eval_panel(features, H)
        store, meta = generate_forecasts(
            features, H, settings=s, fitted_panel=panel,
            baselines=("seasonal_naive", "ets", "nbeats"), save_dir=s.results_dir / "forecasts",
        )
    get_settings.cache_clear()
    return features, panel, store, meta


@pytest.fixture(autouse=True)
def store_env(monkeypatch, store_root):
    """Every test sees the synthetic project's settings."""
    _env(monkeypatch, store_root)
    yield
    from cuad.config.settings import get_settings

    get_settings.cache_clear()
