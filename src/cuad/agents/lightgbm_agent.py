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
            n_jobs=1,
            random_state=int(hp.get("random_state", 42)),
        )
        self.model = lgb.LGBMRegressor(**base)
        self.model.fit(X[self.cols], y)
        self.q_low = lgb.LGBMRegressor(objective="quantile", alpha=0.1, **base)
        self.q_high = lgb.LGBMRegressor(objective="quantile", alpha=0.9, **base)
        self.q_low.fit(X[self.cols], y)
        self.q_high.fit(X[self.cols], y)
        self.history = y.copy()
        return self

    def _predict_row(self, row_df: pd.DataFrame) -> float:
        cols = [c for c in self.cols if c in row_df.columns]
        return float(self.model.predict(row_df[cols])[0])

    def _predict_row_low(self, row_df: pd.DataFrame) -> float:
        cols = [c for c in self.cols if c in row_df.columns]
        return float(self.q_low.predict(row_df[cols])[0])

    def _predict_row_high(self, row_df: pd.DataFrame) -> float:
        cols = [c for c in self.cols if c in row_df.columns]
        return float(self.q_high.predict(row_df[cols])[0])

    def predict(self, X: pd.DataFrame, horizon: int, future: pd.DataFrame | None = None) -> AgentOutput:
        t0 = time.perf_counter()
        hist = X["load_mw"] if "load_mw" in X.columns else self.history
        y_hat = self._recursive_multi_step(
            X, horizon, self._predict_row, history=hist, future=future
        )
        q10 = self._recursive_multi_step(
            X, horizon, self._predict_row_low, history=hist, future=future
        )
        q90 = self._recursive_multi_step(
            X, horizon, self._predict_row_high, history=hist, future=future
        )
        return AgentOutput(
            agent=self.name,
            y_hat=y_hat,
            quantiles={0.1: q10, 0.9: q90},
            latency_ms=self._latency_ms(t0),
            cost_usd=None,
        )
