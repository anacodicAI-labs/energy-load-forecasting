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


def test_error_path_flags_both_error_and_stub():
    """Pipeline present but crashes: meta must carry both 'error' and stub=True."""
    agent = _fit_agent()
    agent._pipeline = _RaisingPipeline()

    X = pd.DataFrame({"hour": [h % 24 for h in range(24)]})
    out = agent.predict(X, horizon=24)

    assert "error" in out.meta
    assert out.meta.get("stub") is True
    assert len(out.y_hat) == 24
