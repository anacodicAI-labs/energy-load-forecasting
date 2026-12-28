from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from cuad.agents.base import AgentConfig, BaseAgent
from cuad.data.schemas import AgentOutput


class _TorchLSTM:
    """Minimal LSTM forecaster; uses PyTorch when available."""

    def __init__(self, lookback: int = 168, hidden: int = 64, epochs: int = 30, patience: int = 5) -> None:
        self.lookback = lookback
        self.hidden = hidden
        self.epochs = epochs
        self.patience = patience
        self.model = None
        self.device = "cpu"
        self._torch = None

    def _ensure_torch(self):
        if self._torch is None:
            import torch

            self._torch = torch
        return self._torch

    def fit(self, series: pd.Series) -> None:
        torch = self._ensure_torch()
        import torch.nn as nn

        y = series.astype(float).values
        if len(y) < self.lookback + 2:
            self.model = None
            return

        self.mu = float(y.mean())
        self.sigma = float(y.std()) + 1e-8
        y_scaled = (y - self.mu) / self.sigma

        class Net(nn.Module):
            def __init__(self, hidden: int) -> None:
                super().__init__()
                self.lstm = nn.LSTM(1, hidden, batch_first=True)
                self.head = nn.Linear(hidden, 1)

            def forward(self, x):
                out, _ = self.lstm(x)
                return self.head(out[:, -1, :])

        # Move to GPU if available
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = Net(self.hidden).to(self.device)
        opt = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()
        xs, ys = [], []
        for i in range(self.lookback, len(y_scaled)):
            xs.append(y_scaled[i - self.lookback : i])
            ys.append(y_scaled[i])
        x_t = torch.tensor(np.array(xs)[:, :, None], dtype=torch.float32).to(self.device)
        y_t = torch.tensor(np.array(ys), dtype=torch.float32).to(self.device)

        # tqdm progress bar with live loss + early stopping
        try:
            from tqdm import tqdm
            epoch_iter = tqdm(range(self.epochs), desc="[lstm] training", unit="epoch",
                              file=sys.stdout, dynamic_ncols=True, leave=True)
        except ImportError:
            epoch_iter = range(self.epochs)

        best_loss = float("inf")
        patience_count = 0
        best_state = None
        batch_size = 256  # mini-batches to avoid CUDA OOM on large sequence sets
        self.model.train()
        for epoch in epoch_iter:
            # Shuffle indices each epoch for better generalisation
            perm = torch.randperm(len(x_t), device=self.device)
            epoch_loss = 0.0
            n_batches = 0
            for start in range(0, len(x_t), batch_size):
                idx = perm[start:start + batch_size]
                bx, by = x_t[idx], y_t[idx]
                opt.zero_grad()
                pred = self.model(bx).squeeze(-1)
                loss = loss_fn(pred, by)
                loss.backward()
                opt.step()
                epoch_loss += loss.item()
                n_batches += 1
            loss_val = epoch_loss / max(n_batches, 1)
            # Update tqdm bar with live loss
            if hasattr(epoch_iter, "set_postfix"):
                epoch_iter.set_postfix(loss=f"{loss_val:.5f}")
            # Early stopping
            if loss_val < best_loss - 1e-6:
                best_loss = loss_val
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
                patience_count = 0
            else:
                patience_count += 1
            if patience_count >= self.patience:
                print(f"\n[lstm] Early stopping at epoch {epoch+1}/{self.epochs} (best loss={best_loss:.5f})",
                      flush=True)
                break

        # Restore best weights
        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.model.eval()
        self._last_window = y_scaled[-self.lookback :]

    def predict(self, horizon: int, recent_y: pd.Series | None = None) -> list[float]:
        if self.model is None:
            return []
        torch = self._ensure_torch()
        if recent_y is not None and len(recent_y) >= self.lookback:
            y = recent_y.astype(float).values[-self.lookback:]
            window = np.array((y - self.mu) / self.sigma, dtype=np.float32)
        else:
            window = np.array(self._last_window, dtype=np.float32)
        preds: list[float] = []
        for _ in range(horizon):
            x = torch.tensor(window[-self.lookback :, None][None, ...], dtype=torch.float32).to(self.device)
            with torch.no_grad():
                nxt = float(self.model(x).item())
            preds.append(nxt)
            window = np.append(window, nxt)
        return [float(p * self.sigma + self.mu) for p in preds]


class LSTMAgent(BaseAgent):
    name = "lstm"

    def __init__(self, lookback: int = 168, epochs: int = 100) -> None:
        self.lookback = lookback
        self.history: pd.Series | None = None
        self._net = _TorchLSTM(lookback=lookback, epochs=epochs, patience=10)

    def fit(self, X: pd.DataFrame, y: pd.Series, cfg: AgentConfig) -> LSTMAgent:
        lookback = int(cfg.hyperparams.get("lookback", self.lookback))
        epochs = int(cfg.hyperparams.get("epochs", 100))
        if lookback != self.lookback or epochs != self._net.epochs:
            self.lookback = lookback
            self._net = _TorchLSTM(lookback=lookback, epochs=epochs)
        self.history = y.copy()
        try:
            self._net.fit(y)
        except ImportError:
            self._net.model = None
        return self

    def predict(self, X: pd.DataFrame, horizon: int, future: pd.DataFrame | None = None) -> AgentOutput:
        t0 = time.perf_counter()
        hist = X["load_mw"] if "load_mw" in X.columns else self.history
        hist_tail = hist.tail(self.lookback) if hist is not None else pd.Series([10000.0])
        try:
            y_hat = self._net.predict(horizon, recent_y=hist)
        except ImportError:
            y_hat = []
        meta = {"backend": "pytorch" if self._net.model is not None else "ar_fallback"}
        if not y_hat:
            y1 = float(hist_tail.iloc[-1])
            y_hat = self._multi_step(y1, hist_tail, horizon)
            # Not an LSTM forecast: flagged so the panel excludes it.
            meta = {"backend": "ar_fallback", "fallback": "seasonal_naive (no trained LSTM)"}
        return AgentOutput(
            agent=self.name,
            y_hat=y_hat,
            latency_ms=self._latency_ms(t0),
            cost_usd=None,
            meta=meta,
        )
