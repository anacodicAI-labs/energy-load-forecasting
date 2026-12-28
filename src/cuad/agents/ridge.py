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
        self.cols: list[str] = []
        self.history: pd.Series | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series, cfg: AgentConfig) -> RidgeAgent:
        self.cols = [c for c in FEATURE_COLS if c in X.columns]
        self.scaler.fit(X[self.cols])
        alpha = float(cfg.hyperparams.get("alpha", 1.0))
        self.model = Ridge(alpha=alpha)
        self.model.fit(self.scaler.transform(X[self.cols]), y)
        self.history = y.copy()
        return self

    def _predict_row(self, row_df: pd.DataFrame) -> float:
        cols = [c for c in self.cols if c in row_df.columns]
        return float(self.model.predict(self.scaler.transform(row_df[cols]))[0])

    def predict(self, X: pd.DataFrame, horizon: int, future: pd.DataFrame | None = None) -> AgentOutput:
        t0 = time.perf_counter()
        hist = X["load_mw"] if "load_mw" in X.columns else self.history
        y_hat = self._recursive_multi_step(
            X, horizon, self._predict_row, history=hist, future=future
        )
        return AgentOutput(
            agent=self.name,
            y_hat=y_hat,
            latency_ms=self._latency_ms(t0),
            cost_usd=None,
        )
