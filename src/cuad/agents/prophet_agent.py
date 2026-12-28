from __future__ import annotations

import time

import pandas as pd

from cuad.agents.base import AgentConfig, BaseAgent
from cuad.data.schemas import AgentOutput

try:
    from prophet import Prophet

    HAS_PROPHET = True
except ImportError:
    HAS_PROPHET = False


class ProphetAgent(BaseAgent):
    name = "prophet"

    def __init__(self) -> None:
        self.history: pd.Series | None = None
        self.model = None
        self.last_timestamp: pd.Timestamp | None = None

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        cfg: AgentConfig,
    ) -> ProphetAgent:
        self.history = y.dropna().astype(float).copy()

        if not HAS_PROPHET or len(self.history) < 48:
            return self

        try:
            if "timestamp" in X.columns:
                timestamps = pd.to_datetime(X.loc[self.history.index, "timestamp"])
            else:
                timestamps = pd.date_range(
                    start="2024-01-01",
                    periods=len(self.history),
                    freq="h",
                )

            train_df = pd.DataFrame({
                "ds": timestamps.to_numpy(),
                "y": self.history.to_numpy(),
            }).dropna()
            train_df["ds"] = (
            pd.to_datetime(train_df["ds"], utc=True)
            .dt.tz_localize(None) 
            )

            if len(train_df) > 2000:
                train_df = train_df.iloc[-2000:]

            self.last_timestamp = pd.Timestamp(train_df["ds"].iloc[-1])

            self.model = Prophet(
                daily_seasonality=True,
                weekly_seasonality=True,
                yearly_seasonality=False,
            )

            self.model.fit(train_df)

        except Exception:
            self.model = None

        return self

    def predict(
        self,
        X: pd.DataFrame,
        horizon: int,
        future: pd.DataFrame | None = None,
    ) -> AgentOutput:
        t0 = time.perf_counter()

        if self.model is not None and self.last_timestamp is not None:
            try:
                future_ds = pd.DataFrame({
                    "ds": pd.date_range(
                        start=self.last_timestamp + pd.Timedelta(hours=1),
                        periods=horizon,
                        freq="h",
                    )
                })

                forecast_df = self.model.predict(future_ds)

                y_hat = (
                    forecast_df["yhat"]
                    .astype(float)
                    .tolist()
                )

                if len(y_hat) == horizon:
                    return AgentOutput(
                        agent=self.name,
                        y_hat=y_hat,
                        latency_ms=self._latency_ms(t0),
                        cost_usd=None,
                    )

            except Exception:
                pass

        if self.history is not None and len(self.history) >= 24:
            last_24 = self.history.iloc[-24:].astype(float).tolist()

            y_hat = [
                float(last_24[i % 24])
                for i in range(horizon)
            ]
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
            meta={"fallback": "last 24 h repeated (Prophet not fitted)"},
        )