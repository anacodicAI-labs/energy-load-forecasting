from __future__ import annotations

import time
import pandas as pd

from cuad.agents.base import FEATURE_COLS, AgentConfig, BaseAgent
from cuad.data.schemas import AgentOutput
from cuad.agents.lightgbm_agent import LightGBMAgent

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False


class XGBoostAgent(BaseAgent):
    name = "xgboost"

    def __init__(self) -> None:
        self.model = None
        self.history: pd.Series | None = None
        self.cols: list[str] = []
        self.fallback_agent: LightGBMAgent | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series, cfg: AgentConfig) -> XGBoostAgent:
        if not HAS_XGBOOST:
            self.fallback_agent = LightGBMAgent()
            self.fallback_agent.fit(X, y, cfg)
            return self

        self.cols = [c for c in FEATURE_COLS if c in X.columns]
        hp = cfg.hyperparams

        self.model = xgb.XGBRegressor(
            n_estimators=int(hp.get("n_estimators", 200)),
            learning_rate=float(hp.get("learning_rate", 0.05)),
            max_depth=int(hp.get("max_depth", 6)),
            verbosity=0,
            random_state=42,
        )
        self.model.fit(X[self.cols], y)
        self.history = y.copy()
        return self

    def _predict_row(self, row_df: pd.DataFrame) -> float:
        cols = [c for c in self.cols if c in row_df.columns]
        return float(self.model.predict(row_df[cols])[0])

    def predict(self, X: pd.DataFrame, horizon: int, future: pd.DataFrame | None = None) -> AgentOutput:
        t0 = time.perf_counter()
        if self.fallback_agent is not None:
            out = self.fallback_agent.predict(X, horizon, future=future)
            out.agent = self.name
            # A LightGBM forecast under XGBoost's name would duplicate a panel
            # member and shrink the disagreement: flagged so it is excluded.
            out.meta = {**out.meta, "fallback": "lightgbm (xgboost not installed)"}
            return out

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
