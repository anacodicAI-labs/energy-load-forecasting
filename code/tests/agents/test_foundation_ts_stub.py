from __future__ import annotations

import pandas as pd

from cuad.agents.base import AgentConfig
from cuad.agents.foundation_ts import FoundationTSAgent


def _fit_agent() -> FoundationTSAgent:
    n = 200
    X = pd.DataFrame({"hour": [h % 24 for h in range(n)]})
    y = pd.Series([10000.0 + h for h in range(n)])
    agent = FoundationTSAgent()
    agent.fit(X, y, AgentConfig(horizon=24))
    return agent


class _RaisingPipeline:
    """Stand-in for a loaded Chronos pipeline that crashes at predict time."""

    def predict(self, *args, **kwargs):
        raise RuntimeError("boom")


def test_stub_path_flags_stub_when_pipeline_missing():
    """No pipeline: predict emits the fallback curve and must flag meta['stub']."""
    agent = _fit_agent()
    agent._pipeline = None

    X = pd.DataFrame({"hour": [h % 24 for h in range(24)]})
    out = agent.predict(X, horizon=24)

    assert out.meta.get("stub") is True
    assert "error" not in out.meta
    assert len(out.y_hat) == 24


def test_failed_load_keeps_the_reason(monkeypatch):
    """Chronos not importable (or not loadable): the stub says why."""
    import builtins

    real_import = builtins.__import__

    def no_chronos(name, *args, **kwargs):
        if name == "chronos":
            raise ImportError("No module named 'chronos'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_chronos)
    agent = _fit_agent()
    out = agent.predict(pd.DataFrame({"hour": [0] * 24}), horizon=24)
    assert out.meta["stub"] is True
    assert "chronos" in out.meta["reason"].lower() or "torch" in out.meta["reason"].lower()


def test_disabled_foundation_model_is_a_stub_with_reason(monkeypatch):
    from cuad.config.settings import get_settings

    monkeypatch.setenv("PANELCAST_AGENTS_FOUNDATION_ENABLED", "false")
    get_settings.cache_clear()
    try:
        out = _fit_agent().predict(pd.DataFrame({"hour": [0] * 24}), horizon=24)
    finally:
        get_settings.cache_clear()
    assert out.meta == {"provider": "stub_chronos", "stub": True, "reason": "PANELCAST_AGENTS_FOUNDATION_ENABLED=false"}


def test_error_path_flags_both_error_and_stub():
    """Pipeline present but crashes: meta must carry both 'error' and stub=True."""
    agent = _fit_agent()
    agent._pipeline = _RaisingPipeline()

    X = pd.DataFrame({"hour": [h % 24 for h in range(24)]})
    out = agent.predict(X, horizon=24)

    assert "error" in out.meta
    assert out.meta.get("stub") is True
    assert len(out.y_hat) == 24
