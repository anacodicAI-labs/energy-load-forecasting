from __future__ import annotations

import time
import pandas as pd
import numpy as np

from cuad.agents.base import AgentConfig, BaseAgent
from cuad.data.schemas import AgentOutput

try:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False


class ETSAgent(BaseAgent):
    name = "ets"

    def __init__(self) -> None:
        self.history: pd.Series | None = None
        self.model_res = None

    def fit(self, X: pd.DataFrame, y: pd.Series, cfg: AgentConfig) -> ETSAgent:
        self.history = y.dropna().astype(float).copy()

        if not HAS_STATSMODELS or len(self.history) < 48:
            return self

        try:
            # baseline
            # Can change self.history.iloc[] to lower or higher
            y_train = (
                self.history.iloc[-2000:]
                if len(self.history) > 2000
                else self.history
            )

            model = ExponentialSmoothing(
                y_train,
                trend="add",
                seasonal="add",
                seasonal_periods=24,
                initialization_method="estimated",
            )

            self.model_res = model.fit(optimized=True)

        except Exception:
            self.model_res = None

        return self

    def predict(self, X: pd.DataFrame, horizon: int, future: pd.DataFrame | None = None) -> AgentOutput:
        t0 = time.perf_counter()

        if self.model_res is not None:
            try:
                forecast_values = self.model_res.forecast(horizon)

                y_hat = [float(value) for value in forecast_values]

                if len(y_hat) == horizon:
                    return AgentOutput(
                        agent=self.name,
                        y_hat=y_hat,
                        latency_ms=self._latency_ms(t0),
                        cost_usd=None,
                    )

            except Exception:
                pass

        # Fallback: repeat the most recent 24-hour pattern.
        if self.history is not None and len(self.history) >= 24:
            last_24 = self.history.iloc[-24:].astype(float).tolist()

            y_hat = [float(last_24[i % 24]) for i in range(horizon)]
        else:
            fallback = float(
                X.iloc[-1].get("load_lag_24", 0.0)
            )
            y_hat = [fallback] * horizon

        return AgentOutput(
            agent=self.name,
            y_hat=y_hat,
            latency_ms=self._latency_ms(t0),
            cost_usd=None,
            meta={"fallback": "last 24 h repeated (ETS not fitted)"},
        )