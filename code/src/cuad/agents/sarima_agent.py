from __future__ import annotations

import time
import numpy as np
import pandas as pd

from cuad.agents.base import AgentConfig, BaseAgent
from cuad.data.schemas import AgentOutput

try:
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False


class SARIMAAgent(BaseAgent):
    name = "sarima"

    def __init__(self) -> None:
        self.history: pd.Series | None = None
        self.model_res = None

    def fit(self, X: pd.DataFrame, y: pd.Series, cfg: AgentConfig) -> SARIMAAgent:
        self.history = y.copy()
        if HAS_STATSMODELS:
            try:
                # Keep last 500 hours to make estimation extremely fast (seconds instead of hours)
                y_train = y.iloc[-500:] if len(y) > 500 else y
                
                # Order: (1, 0, 1) and seasonal (1, 1, 1, 24)
                model = SARIMAX(
                    y_train.values,
                    order=(1, 0, 1),
                    seasonal_order=(1, 1, 1, 24),
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                )
                self.model_res = model.fit(disp=False)
            except Exception:
                self.model_res = None
        return self

    def predict(self, X: pd.DataFrame, horizon: int, future: pd.DataFrame | None = None) -> AgentOutput:
        t0 = time.perf_counter()
        
        hist = X["load_mw"] if "load_mw" in X.columns else self.history
        reason = "seasonal_naive (SARIMA not fitted)"

        # If we have a fitted SARIMAX model
        if self.model_res is not None:
            try:
                if "load_mw" in X.columns:
                    # Update model state with new observations
                    updated_res = self.model_res.apply(X["load_mw"].values)
                    forecast = updated_res.forecast(steps=horizon)
                else:
                    # Forecast horizon steps ahead
                    forecast = self.model_res.forecast(steps=horizon)
                y_hat = [float(val) for val in forecast]
                # Ensure correct length
                if len(y_hat) == horizon:
                    return AgentOutput(
                        agent=self.name,
                        y_hat=y_hat,
                        latency_ms=self._latency_ms(t0),
                        cost_usd=None,
                    )
            except Exception as exc:
                reason = f"seasonal_naive (SARIMA forecast failed: {exc})"

        # Seasonal Naive fallback: repeat the last 24h. Flagged as a fallback
        # so the panel excludes it rather than counting it as SARIMA.
        if hist is not None and len(hist) >= 24:
            last_24 = list(hist.iloc[-24:])
            y_hat = []
            for i in range(horizon):
                y_hat.append(float(last_24[i % 24]))
        else:
            # Absolute fallback using lag features or current
            y_hat = [float(X.iloc[-1].get("load_lag_24", 0.0))] * horizon
            
        return AgentOutput(
            agent=self.name,
            y_hat=y_hat,
            latency_ms=self._latency_ms(t0),
            cost_usd=None,
            meta={"fallback": reason},
        )
