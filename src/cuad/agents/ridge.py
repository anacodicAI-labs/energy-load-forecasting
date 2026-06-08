from __future__ import annotations

import time

import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from cuad.agents.base import FEATURE_COLS, AgentConfig, BaseAgent
from cuad.data.schemas import AgentOutput


class RidgeAgent(BaseAgent):
    name = "ridge"

    def __init__(self) -> None:
        self.scaler = StandardScaler()
        self.model: Ridge | None = None
        self.history: pd.Series | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series, cfg: AgentConfig) -> RidgeAgent:
        cols = [c for c in FEATURE_COLS if c in X.columns]
        self.scaler.fit(X[cols])
        alpha = float(cfg.hyperparams.get("alpha", 1.0))
        self.model = Ridge(alpha=alpha)
        self.model.fit(self.scaler.transform(X[cols]), y)
        self.history = y.copy()
        return self

    def predict(self, X: pd.DataFrame, horizon: int) -> AgentOutput:
        t0 = time.perf_counter()
        cols = [c for c in FEATURE_COLS if c in X.columns]
        row = X.iloc[[-1]]
        y1 = float(self.model.predict(self.scaler.transform(row[cols]))[0])
        hist = self.history if self.history is not None else pd.Series([y1])
        return AgentOutput(
            agent=self.name,
            y_hat=self._multi_step(y1, hist, horizon),
            latency_ms=self._latency_ms(t0),
            cost_usd=None,
        )
