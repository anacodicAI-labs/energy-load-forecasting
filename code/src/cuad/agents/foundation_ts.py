from __future__ import annotations

import time

import pandas as pd

from cuad.agents.base import AgentConfig, BaseAgent
from cuad.config.settings import get_settings
from cuad.data.schemas import AgentOutput

_CHRONOS_COST_PER_CALL = 0.002


class FoundationTSAgent(BaseAgent):
    name = "foundation_ts"

    def __init__(self) -> None:
        self.history: pd.Series | None = None
        self._pipeline = None
        self._provider = "stub_chronos"

    def fit(self, X: pd.DataFrame, y: pd.Series, cfg: AgentConfig) -> FoundationTSAgent:
        self.history = y.copy()
        s = get_settings()
        if s.foundation_enabled:
            self._try_load_chronos()
        return self

    def _try_load_chronos(self) -> None:
        try:
            from chronos import ChronosPipeline  # type: ignore

            self._pipeline = ChronosPipeline.from_pretrained(
                "amazon/chronos-t5-tiny",
                device_map="cpu",
            )
            self._provider = "chronos"
        except Exception:
            self._pipeline = None
            self._provider = "stub_chronos"

    def predict(self, X: pd.DataFrame, horizon: int, future: pd.DataFrame | None = None) -> AgentOutput:
        t0 = time.perf_counter()
        hist = X["load_mw"] if "load_mw" in X.columns else self.history
        hist = hist if hist is not None else pd.Series([10000.0])
        cost = None
        if self._pipeline is not None:
            try:
                import torch

                context = torch.tensor(hist.astype(float).values[-512:], dtype=torch.float32)
                forecast = self._pipeline.predict(context[None, :], prediction_length=horizon)
                y_hat = forecast[0].median(dim=0).values.tolist()
                cost = _CHRONOS_COST_PER_CALL
                return AgentOutput(
                    agent=self.name,
                    y_hat=[float(v) for v in y_hat],
                    latency_ms=self._latency_ms(t0),
                    cost_usd=cost,
                    meta={"provider": self._provider},
                )
            except Exception as exc:
                meta = {"provider": self._provider, "error": str(exc), "stub": True}
        else:
            meta = {"provider": self._provider, "stub": True}

        y1 = float(hist.iloc[-1])
        hour_factor = 1.0 + 0.01 * (float(X.iloc[-1]["hour"]) if "hour" in X.columns else 0)
        y_hat = [y1 * hour_factor * (1 - 0.01 * h) for h in range(horizon)]
        return AgentOutput(
            agent=self.name,
            y_hat=y_hat,
            latency_ms=self._latency_ms(t0),
            cost_usd=0.001 if self._provider == "stub_chronos" else cost,
            meta=meta,
        )
