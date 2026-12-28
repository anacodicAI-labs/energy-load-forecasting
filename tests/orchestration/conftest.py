from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def fast_integration_settings(monkeypatch):
    monkeypatch.setenv("PANELCAST_UNCERTAINTY_CAL_MAX_STEPS", "8")
    monkeypatch.setenv("PANELCAST_AGENTS_PANEL", "ridge,lightgbm")
    monkeypatch.setenv("PANELCAST_ORCH_PARALLEL_AGENTS", "false")
    from cuad.config.settings import get_settings

    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
