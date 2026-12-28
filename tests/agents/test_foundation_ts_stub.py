from __future__ import annotations

import pandas as pd

from cuad.agents.base import AgentConfig
from cuad.agents.foundation_ts import FoundationTSAgent


def _fit_agent(*, load: bool = False) -> FoundationTSAgent:
    """Fitted agent. load=False never calls Hugging Face, even with chronos installed."""
    n = 200
    X = pd.DataFrame({"hour": [h % 24 for h in range(n)]})
    y = pd.Series([10000.0 + h for h in range(n)])
    agent = FoundationTSAgent()
    if not load:
        agent._try_load_chronos = lambda model_id, device: None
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
    agent = _fit_agent(load=True)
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


class _Chronos2StylePipeline:
    """chronos-forecasting 2.x signature: the series argument is named `inputs`."""

    def predict_quantiles(self, inputs, prediction_length, quantile_levels, **kwargs):
        import torch

        q = torch.full((1, prediction_length, len(quantile_levels)), 123.0)
        return q, q[..., 0]


class _Chronos1StylePipeline:
    """chronos-forecasting 1.x signature: the series argument is named `context`."""

    def predict_quantiles(self, context, prediction_length, quantile_levels, **kwargs):
        import torch

        q = torch.full((1, prediction_length, len(quantile_levels)), 456.0)
        return q, q[..., 0]


def test_real_forecast_with_chronos_1_and_2_signatures():
    """A loaded pipeline of either major version gives a real (non-stub) forecast."""
    import pytest

    pytest.importorskip("torch")
    for pipe, value in ((_Chronos2StylePipeline(), 123.0), (_Chronos1StylePipeline(), 456.0)):
        agent = _fit_agent()
        agent._pipeline = pipe
        out = agent.predict(pd.DataFrame({"load_mw": [10000.0 + h for h in range(48)]}), horizon=24)
        assert "stub" not in out.meta and "error" not in out.meta, out.meta
        assert out.y_hat == [value] * 24
