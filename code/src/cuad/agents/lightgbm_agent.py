from __future__ import annotations

import time

import pandas as pd

from cuad.agents.base import FEATURE_COLS, AgentConfig, BaseAgent
from cuad.data.schemas import AgentOutput


class LightGBMAgent(BaseAgent):
    name = "lightgbm"

    def __init__(self) -> None:
        self.model = None
        self.q_low = None
        self.q_high = None
        self.history: pd.Series | None = None
        self.cols: list[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series, cfg: AgentConfig) -> LightGBMAgent:
        import lightgbm as lgb

        self.cols = [c for c in FEATURE_COLS if c in X.columns]
        hp = cfg.hyperparams
        base = dict(
            n_estimators=int(hp.get("n_estimators", 200)),
            learning_rate=float(hp.get("learning_rate", 0.05)),
            num_leaves=int(hp.get("num_leaves", 31)),
            verbose=-1,
        )
        self.model = lgb.LGBMRegressor(**base)
        self.model.fit(X[self.cols], y)
        self.q_low = lgb.LGBMRegressor(objective="quantile", alpha=0.1, **base)
        self.q_high = lgb.LGBMRegressor(objective="quantile", alpha=0.9, **base)
        self.q_low.fit(X[self.cols], y)
        self.q_high.fit(X[self.cols], y)
        self.history = y.copy()
        return self

    def predict(self, X: pd.DataFrame, horizon: int) -> AgentOutput:
        t0 = time.perf_counter()
        row = X.iloc[[-1]]
        y1 = float(self.model.predict(row[self.cols])[0])
        hist = self.history if self.history is not None else pd.Series([y1])
        y_hat = self._multi_step(y1, hist, horizon)
        q10_base = float(self.q_low.predict(row[self.cols])[0])
        q90_base = float(self.q_high.predict(row[self.cols])[0])
        q10 = self._multi_step(q10_base, hist, horizon)
        q90 = self._multi_step(q90_base, hist, horizon)
        return AgentOutput(
            agent=self.name,
            y_hat=y_hat,
            quantiles={0.1: q10, 0.9: q90},
            latency_ms=self._latency_ms(t0),
            cost_usd=None,
        )
