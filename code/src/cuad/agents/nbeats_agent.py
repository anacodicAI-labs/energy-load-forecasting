from __future__ import annotations

import time
import pandas as pd
import numpy as np

from cuad.agents.base import AgentConfig, BaseAgent
from cuad.data.schemas import AgentOutput


class NBEATSAgent(BaseAgent):
    name = "nbeats"
    
    def __init__(self) -> None:
        self.nf = None
        self.history: pd.Series | None = None
        self.horizon: int | None = None
        self.fit_error: str | None = None

    @staticmethod
    def _make_train_df(y: pd.Series) -> pd.DataFrame:
        clean_y = y.dropna().astype(float).reset_index(drop = True)

        return pd.DataFrame(
            {
                "unique_id": "load",
                "ds": np.arange(len(clean_y)),
                "y": clean_y.to_numpy(),
            }
        )

    def fit(self, X: pd.DataFrame, y: pd.Series, cfg: AgentConfig) -> NBEATSAgent:
        self.history = y.dropna().astype(float).copy()
        self.horizon = cfg.horizon
        self.fit_error = None
        train_df = self._make_train_df(self.history)
        input_size = int(cfg.hyperparams.get("input_size", 168))       
        max_steps = int(cfg.hyperparams.get("max_steps", 100))
        try:
            from neuralforecast import NeuralForecast
            from neuralforecast.models import NBEATS

            # The trend and seasonality stacks need h > 1, so a 1-step
            # forecast uses the generic (identity) N-BEATS stacks instead.
            stack_types = ["identity", "trend", "seasonality"] if self.horizon > 1 else ["identity"] * 3

            model = NBEATS(
                h = self.horizon,
                input_size = input_size,
                max_steps=max_steps,
                stack_types=stack_types,
                random_seed=42,
            )

            self.nf  = NeuralForecast(
                models = [model],
                freq=1,
            )
            self.nf.fit(df=train_df)

        except Exception as exc:
            self.nf = None
            self.fit_error = str(exc)
            print(f"[WARN] N-BEATS fit failed (h={self.horizon}): {exc}")

        return self


    def predict(self, X: pd.DataFrame, horizon: int, future: pd.DataFrame | None = None) -> AgentOutput:
        t0 = time.perf_counter()
        y_hat: list[float] = []
        # Per call: a predict failure must not mark later, successful calls.
        error = self.fit_error
        if self.nf is not None:
            try:
                prediction_df = None
                if "load_mw" in X.columns:
                    prediction_df = self._make_train_df(X["load_mw"])

                forecast_df = self.nf.predict(df=prediction_df)

                y_hat = (
                    forecast_df["NBEATS"].astype(float).tolist()
                )

            except Exception as exc:
                error = str(exc)
                y_hat = []

        meta: dict = {"backend": "neuralforecast"}
        if not y_hat:
            hist = self.history if self.history is not None else pd.Series([10000.0])
            y_hat = self._multi_step(float(hist.iloc[-1]), hist, horizon)
            meta = {"backend": "neuralforecast", "error": error or "no forecast", "fallback": "seasonal_naive"}

        return AgentOutput(
            agent=self.name,
            y_hat=y_hat[:horizon],
            latency_ms=self._latency_ms(t0),
            cost_usd=None,
            meta=meta,
        )
        