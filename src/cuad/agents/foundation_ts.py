from __future__ import annotations

import time

import pandas as pd

from cuad.agents.base import AgentConfig, BaseAgent
from cuad.config.settings import get_settings
from cuad.data.schemas import AgentOutput

_CHRONOS_COST_PER_CALL = 0.002
# Hours of load history handed to Chronos (its T5 models' native context length).
CONTEXT_HOURS = 512


class FoundationTSAgent(BaseAgent):
    """Zero-shot Chronos forecaster (univariate: reads only the load history).

    Loads ``Settings.foundation_model`` through chronos' ``BaseChronosPipeline``
    (T5 or Bolt checkpoints) on ``Settings.foundation_device``. If Chronos is
    missing or fails to load, predict() returns a placeholder curve flagged
    ``meta.stub`` with the reason, which the panel excludes; the benchmark
    stops if that happens at every calibration origin.
    """

    name = "foundation_ts"

    def __init__(self) -> None:
        self.history: pd.Series | None = None
        self._pipeline = None
        self._provider = "stub_chronos"
        self._load_error: str | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series, cfg: AgentConfig) -> FoundationTSAgent:
        self.history = y.copy()
        s = get_settings()
        if s.foundation_enabled:
            self._try_load_chronos(s.foundation_model, s.foundation_device)
        else:
            self._load_error = "PANELCAST_AGENTS_FOUNDATION_ENABLED=false"
        return self

    def _try_load_chronos(self, model_id: str, device: str) -> None:
        try:
            import torch
            from chronos import BaseChronosPipeline  # type: ignore

            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
            self._pipeline = BaseChronosPipeline.from_pretrained(model_id, device_map=device, torch_dtype=dtype)
            self._provider = f"chronos:{model_id}@{device}"
            self.device = device
            self._load_error = None
        except Exception as exc:
            self._pipeline = None
            self._provider = "stub_chronos"
            self._load_error = f"{type(exc).__name__}: {exc}"

    def _median_forecast(self, context, horizon: int) -> list[float]:
        import torch

        try:
            # chronos >= 1.4, T5 and Bolt alike: (quantiles [batch, h, q], mean).
            # The series goes in positionally: 1.x names it `context`, 2.x `inputs`.
            quantiles, _ = self._pipeline.predict_quantiles(
                context, prediction_length=horizon, quantile_levels=[0.5]
            )
            return quantiles[0, :, 0].to(torch.float32).tolist()
        except AttributeError:
            # older pipelines: sample paths [batch, samples, h]
            samples = self._pipeline.predict(context[None, :], prediction_length=horizon)
            return samples[0].median(dim=0).values.to(torch.float32).tolist()

    def predict(self, X: pd.DataFrame, horizon: int, future: pd.DataFrame | None = None) -> AgentOutput:
        t0 = time.perf_counter()
        hist = X["load_mw"] if "load_mw" in X.columns else self.history
        hist = hist if hist is not None else pd.Series([10000.0])
        if self._pipeline is not None:
            try:
                import torch

                context = torch.tensor(hist.astype(float).values[-CONTEXT_HOURS:], dtype=torch.float32)
                y_hat = self._median_forecast(context, horizon)
                return AgentOutput(
                    agent=self.name,
                    y_hat=[float(v) for v in y_hat],
                    latency_ms=self._latency_ms(t0),
                    cost_usd=_CHRONOS_COST_PER_CALL,
                    meta={"provider": self._provider},
                )
            except Exception as exc:
                meta = {"provider": self._provider, "error": str(exc), "stub": True}
        else:
            meta = {"provider": self._provider, "stub": True, "reason": self._load_error or "chronos not loaded"}

        # Placeholder, flagged stub: excluded from the panel, never a forecast.
        y1 = float(hist.iloc[-1])
        hour_factor = 1.0 + 0.01 * (float(X.iloc[-1]["hour"]) if "hour" in X.columns else 0)
        y_hat = [y1 * hour_factor * (1 - 0.01 * h) for h in range(horizon)]
        return AgentOutput(
            agent=self.name,
            y_hat=y_hat,
            latency_ms=self._latency_ms(t0),
            cost_usd=0.001,
            meta=meta,
        )
