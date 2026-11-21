"""Unusable panel forecasts are excluded, counted, and never averaged in."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cuad.data.schemas import AgentOutput
from cuad.eval import baselines
from cuad.uncertainty.aggregate import degraded_reason, usable


class _Agent:
    """Fixed forecast; ``bad`` makes it return a flagged (or raising) output."""

    def __init__(self, name: str, value: float, bad: str = "") -> None:
        self.name, self.value, self.bad = name, value, bad
        self.futures: list[pd.DataFrame | None] = []

    def predict(self, X, horizon, future=None) -> AgentOutput:
        self.futures.append(future)
        if self.bad == "raise":
            raise RuntimeError("boom")
        meta = {self.bad: True} if self.bad else {}
        return AgentOutput(agent=self.name, y_hat=[self.value] * horizon, latency_ms=0.0, meta=meta)


def _out(meta: dict) -> AgentOutput:
    return AgentOutput(agent="a", y_hat=[1.0], latency_ms=0.0, meta=meta)


def test_degraded_reason():
    assert degraded_reason(_out({})) == ""
    assert degraded_reason(_out({"backend": "pytorch"})) == ""
    assert degraded_reason(_out({"error": "x"})) == "error"
    assert degraded_reason(_out({"error": None})) == ""
    assert degraded_reason(_out({"stub": True})) == "stub"
    assert degraded_reason(_out({"fallback": "seasonal_naive"})) == "fallback"
    keep, excluded = usable([_out({}), AgentOutput(agent="b", y_hat=[1.0], latency_ms=0.0, meta={"stub": True})])
    assert [o.agent for o in keep] == ["a"] and excluded == {"b": "stub"}


def test_panel_forecasts_excludes_and_counts():
    panel = [_Agent("a", 100.0), _Agent("stubby", 0.0, "stub"), _Agent("crashy", 0.0, "raise"), _Agent("fb", 0.0, "fallback")]
    excl: dict = {}
    outs = baselines._panel_forecasts(panel, pd.DataFrame({"load_mw": [1.0]}), None, 3, excl)
    assert [o.agent for o in outs] == ["a"]
    assert excl == {"stubby": {"stub": 1}, "crashy": {"error": 1}, "fb": {"fallback": 1}}


@pytest.fixture
def frames(monkeypatch):
    settings = SimpleNamespace(
        splits_path="splits.json", eval_roll_step=2, seed=42, combine_method="mean",
        spread_metric="std", alpha=0.1, aci_gamma=0.005, spread_beta="median",
        origin_hour=lambda: None,
    )
    monkeypatch.setattr(baselines, "get_settings", lambda: settings)
    hours = lambda a, b: pd.DataFrame({"load_mw": np.arange(a, b, dtype=float), "hour": np.arange(a, b) % 24})
    return hours(0, 10), hours(10, 30), hours(30, 50)


class _StubInTest(_Agent):
    """A real forecast through calibration, a stub at every test origin.

    Test origins forecast from context ending at load 29 (the last calibration
    hour) or later; calibration contexts end at 25 at most.
    """

    def predict(self, X, horizon, future=None):
        self.bad = "stub" if float(X["load_mw"].iloc[-1]) >= 29.0 else ""
        return super().predict(X, horizon, future)


def test_cuad_point_is_the_mean_of_usable_members_only(frames):
    train, cal, test = frames
    panel = [_Agent("a", 100.0), _Agent("b", 200.0), _StubInTest("stubby", 9e9)]
    res = baselines.cuad_interval(train, cal, test, 4, fitted_panel=panel)

    assert set(res["point"]) == {150.0}  # the stub's 9e9 never enters
    n_test_origins = len(range(0, len(test) - 4 + 1, 2))
    assert res["exclusions"]["test"] == {"stubby": {"stub": n_test_origins}}
    assert res["exclusions"]["calibration"] == {}


def test_each_origin_receives_its_forecast_hours_rows(frames):
    train, cal, test = frames
    a, b = _Agent("a", 100.0), _Agent("b", 200.0)
    baselines.cuad_interval(train, cal, test, 4, fitted_panel=[a, b])
    # calibration origins come first: origin 0 of cal forecasts cal rows 0..3
    first = a.futures[0]
    assert list(first["hour"]) == list(cal["hour"].iloc[0:4])
    assert "load_mw" not in first.columns


@pytest.mark.parametrize("bad", ["stub", "raise"])
def test_member_never_usable_in_calibration_stops_the_run(frames, bad):
    # e.g. foundation_ts without Chronos: usable at no calibration origin at all
    train, cal, test = frames
    panel = [_Agent("a", 100.0), _Agent("b", 200.0), _Agent("chronos", 0.0, bad)]
    with pytest.raises(RuntimeError, match="no usable forecast"):
        baselines.cuad_interval(train, cal, test, 4, fitted_panel=panel)


def test_fewer_than_two_usable_members_at_a_test_origin_fails_loudly(frames, monkeypatch):
    train, cal, test = frames

    class _DiesInTest(_Agent):
        def predict(self, X, horizon, future=None):
            # usable through calibration (target rows 10..29), broken in test
            if float(X["load_mw"].iloc[-1]) >= 30.0:
                raise RuntimeError("broke")
            return super().predict(X, horizon, future)

    panel = [_Agent("a", 100.0), _DiesInTest("b", 200.0)]
    with pytest.raises(RuntimeError, match="usable panel forecast"):
        baselines.cuad_interval(train, cal, test, 4, fitted_panel=panel)


def test_single_model_row_that_is_all_fallback_is_refused(frames, monkeypatch):
    train, cal, test = frames
    # e.g. the sarima row when SARIMAX never fits: seasonal naive under SARIMA's name
    monkeypatch.setattr(baselines, "fit_agent", lambda name, df, h: _Agent("sarima", 1.0, "fallback"))
    with pytest.raises(RuntimeError, match="every one of"):
        baselines.rolling_origin_eval("sarima", test, 4, train_df=train, cal_df=cal, test_df=test, step=2)


def test_single_model_row_with_some_fallbacks_is_reported_with_count(frames, monkeypatch):
    train, cal, test = frames

    class _Sometimes(_Agent):
        def predict(self, X, horizon, future=None):
            self.bad = "fallback" if float(X["load_mw"].iloc[-1]) >= 40.0 else ""
            return super().predict(X, horizon, future)

    monkeypatch.setattr(baselines, "fit_agent", lambda name, df, h: _Sometimes("sarima", 1.0))
    res = baselines.rolling_origin_eval("sarima", test, 4, train_df=train, cal_df=cal, test_df=test, step=2)
    assert 0 < res["degraded_origins"]["fallback"] < res["n_origins"]


# --- agents flag their own fallbacks --------------------------------------


def test_sarima_flags_its_seasonal_naive_fallback():
    from cuad.agents.sarima_agent import SARIMAAgent

    agent = SARIMAAgent()
    agent.history, agent.model_res = pd.Series(np.arange(48.0)), None
    out = agent.predict(pd.DataFrame({"load_mw": np.arange(48.0)}), 24)
    assert degraded_reason(out) == "fallback"


def test_lstm_without_a_trained_net_flags_fallback():
    from cuad.agents.base import AgentConfig
    from cuad.agents.lstm_agent import LSTMAgent

    y = pd.Series(np.arange(50.0) + 1000)  # shorter than the 168 h lookback: no net
    agent = LSTMAgent(lookback=168, epochs=1).fit(pd.DataFrame({"load_mw": y}), y, AgentConfig())
    assert degraded_reason(agent.predict(pd.DataFrame({"load_mw": y}), 24)) == "fallback"


def test_xgboost_standing_in_for_missing_package_is_flagged(monkeypatch):
    from cuad.agents import xgboost_agent
    from cuad.agents.base import AgentConfig

    monkeypatch.setattr(xgboost_agent, "HAS_XGBOOST", False)
    n = 300
    X = pd.DataFrame({"load_lag_24": np.random.default_rng(0).random(n), "hour": np.arange(n) % 24})
    y = pd.Series(10_000 + np.arange(n, dtype=float))
    agent = xgboost_agent.XGBoostAgent().fit(X, y, AgentConfig())
    out = agent.predict(X.assign(load_mw=y), 6)
    assert out.agent == "xgboost" and degraded_reason(out) == "fallback"
