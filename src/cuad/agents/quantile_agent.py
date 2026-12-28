from __future__ import annotations

import time
import pandas as pd

from cuad.agents.base import FEATURE_COLS, AgentConfig, BaseAgent
from cuad.data.schemas import AgentOutput


class QuantileAgent(BaseAgent):
    name = "quantile"

    def __init__(self) -> None:
        self.model_mid = None
        self.model_low = None
        self.model_high = None
        self.history: pd.Series | None = None
        self.cols: list[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series, cfg: AgentConfig) -> QuantileAgent:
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

        # Fit median (0.5), low quantile (alpha/2), high quantile (1 - alpha/2)
        alpha = float(hp.get("alpha", 0.1))
        q_low_val = alpha / 2.0
        q_high_val = 1.0 - alpha / 2.0

        self.model_mid = lgb.LGBMRegressor(objective="quantile", alpha=0.5, **base)
        self.model_low = lgb.LGBMRegressor(objective="quantile", alpha=q_low_val, **base)
        self.model_high = lgb.LGBMRegressor(objective="quantile", alpha=q_high_val, **base)

        self.model_mid.fit(X[self.cols], y)
        self.model_low.fit(X[self.cols], y)
        self.model_high.fit(X[self.cols], y)

        self.history = y.copy()
        return self

    def _predict_mid(self, row_df: pd.DataFrame) -> float:
        cols = [c for c in self.cols if c in row_df.columns]
        return float(self.model_mid.predict(row_df[cols])[0])

    def _predict_low(self, row_df: pd.DataFrame) -> float:
        cols = [c for c in self.cols if c in row_df.columns]
        return float(self.model_low.predict(row_df[cols])[0])

    def _predict_high(self, row_df: pd.DataFrame) -> float:
        cols = [c for c in self.cols if c in row_df.columns]
        return float(self.model_high.predict(row_df[cols])[0])

    def predict(self, X: pd.DataFrame, horizon: int, future: pd.DataFrame | None = None) -> AgentOutput:
        t0 = time.perf_counter()
        hist = X["load_mw"] if "load_mw" in X.columns else self.history
        y_hat = self._recursive_multi_step(
            X, horizon, self._predict_mid, history=hist, future=future
        )
        q_low_seq = self._recursive_multi_step(
            X, horizon, self._predict_low, history=hist, future=future
        )
        q_high_seq = self._recursive_multi_step(
            X, horizon, self._predict_high, history=hist, future=future
        )

        return AgentOutput(
            agent=self.name,
            y_hat=y_hat,
            quantiles={
                0.05: q_low_seq,
                0.95: q_high_seq,
                0.1: q_low_seq,
                0.9: q_high_seq,
            },
            latency_ms=self._latency_ms(t0),
            cost_usd=None,
        )
