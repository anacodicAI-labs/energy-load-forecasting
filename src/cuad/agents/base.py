from __future__ import annotations

import math
import pickle
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from cuad.data.schemas import AgentOutput

FEATURE_COLS = [
    "load_lag_24",
    "load_lag_48",
    "load_lag_168",
    "load_roll_mean_24",
    "load_roll_std_24",
    "temp_c",
    "wind_ms",
    "humidity",
    "precip",
    # Global horizontal irradiance, W/m^2. Absent on the noaa_isd provider and
    # from feature tables built before it was added; every consumer selects
    # `[c for c in FEATURE_COLS if c in X.columns]`, so a missing column is
    # skipped rather than fatal. Rebuild with `build-data` to pick it up.
    "solar_wm2",
    "hour",
    "dow",
    "month",
    "is_holiday",
    "is_weekend",
    "load_lag_1",
    "load_lag_2",
    "load_lag_6",
    "load_lag_12",
    "load_roll_mean_168",
    "load_roll_max_24",
    "load_roll_min_24",
    "hdd",
    "cdd",
    "sin_hour",
    "cos_hour",
    "sin_dow",
    "cos_dow",
    "sin_month",
    "cos_month",
    "load_diff_1",
    "load_diff_24",
    "temp_x_hour",
]

# Features computed from the load series itself. During a multi-step forecast
# these come from the recursion (past load + the agent's own predictions),
# never from the forecast hours' rows, which would leak the actual load.
LOAD_DERIVED_PREFIXES = ("load_lag_", "load_roll_", "load_diff_")

# Everything else is known for the hours being forecast under the evaluation
# protocol: calendar and Fourier terms always, weather because the benchmark
# uses OBSERVED weather over the horizon (a perfect weather forecast; see
# README "Forecast protocol").
EXOGENOUS_COLS = [c for c in FEATURE_COLS if not c.startswith(LOAD_DERIVED_PREFIXES)]


@dataclass
class AgentConfig:
    horizon: int = 24
    save_dir: Path | None = None
    hyperparams: dict[str, Any] = field(default_factory=dict)


class BaseAgent(ABC):
    name: str
    fit_seconds: float | None = None  # set by agents.tools.fit_agent

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series, cfg: AgentConfig) -> BaseAgent: ...

    @abstractmethod
    def predict(self, X: pd.DataFrame, horizon: int, future: pd.DataFrame | None = None) -> AgentOutput:
        """Forecast the ``horizon`` hours after the last row of ``X``.

        ``X`` is the context: feature rows plus observed ``load_mw``, ending
        just before the first forecast hour. ``future`` (optional) holds the
        rows OF the forecast hours, in order; agents that use exogenous
        features read only ``EXOGENOUS_COLS`` from it. Univariate agents ignore it.
        """

    def _recursive_multi_step(
        self,
        X: pd.DataFrame,
        horizon: int,
        predict_fn: Callable[[pd.DataFrame], float],
        history: pd.Series | None = None,
        future: pd.DataFrame | None = None,
    ) -> list[float]:
        """Recursive (autoregressive) multi-step forecasting.

        For each step h in [1..horizon]:
          1. Copies the last known feature row.
          2. Updates lag/rolling/diff features from a growing buffer of past +
             predicted load.
          3. Sets the exogenous features (weather, calendar, Fourier) for hour h:
             from ``future`` row h when given, so the forecast hour carries its
             own weather, day of week, month and holiday flag. Only
             EXOGENOUS_COLS are read from ``future``; a missing value keeps the
             last observed one. Without ``future`` (or past its end) weather is
             held at the last observed row and only the hour advances.
          4. Calls predict_fn(row_df) -> float to get the h-step prediction.
        """
        preds: list[float] = []
        last_row = X.iloc[-1].copy()
        fut = future.reset_index(drop=True) if future is not None and len(future) else None
        exog = [c for c in EXOGENOUS_COLS if fut is not None and c in fut.columns and c in last_row.index]

        # Build history buffer: use lag columns to approximate recent load history
        hist_buf: list[float] = []
        for lag in sorted([168, 48, 24, 12, 6, 2, 1]):
            col = f"load_lag_{lag}"
            if col in last_row.index and not pd.isna(last_row[col]):
                while len(hist_buf) < lag:
                    hist_buf.insert(0, float(last_row[col]))

        # Supplement with explicit history series if provided
        if history is not None and len(history) > 0:
            hist_list = history.astype(float).tolist()
            # Append real history; take last 168 points
            hist_buf = hist_list[-168:]

        # Ensure we have at least 168 points in the buffer
        if not hist_buf:
            fallback = float(last_row.get("load_lag_24", 10000.0))
            hist_buf = [fallback] * 168
        elif len(hist_buf) < 168:
            hist_buf = [hist_buf[0]] * (168 - len(hist_buf)) + hist_buf

        base_hour = int(last_row.get("hour", 0))

        for h in range(horizon):
            row = last_row.copy()
            buf = hist_buf  # reference; will append after prediction

            # --- Update lag features ---
            for lag in [1, 2, 6, 12, 24, 48, 168]:
                col = f"load_lag_{lag}"
                if col in row.index:
                    idx = len(buf) - lag
                    row[col] = buf[idx] if idx >= 0 else buf[0]

            # --- Update rolling features ---
            recent_24 = buf[-24:]
            if "load_roll_mean_24" in row.index:
                row["load_roll_mean_24"] = float(np.mean(recent_24))
            if "load_roll_std_24" in row.index:
                row["load_roll_std_24"] = float(np.std(recent_24))
            if "load_roll_max_24" in row.index:
                row["load_roll_max_24"] = float(np.max(recent_24))
            if "load_roll_min_24" in row.index:
                row["load_roll_min_24"] = float(np.min(recent_24))
            if "load_roll_mean_168" in row.index:
                row["load_roll_mean_168"] = float(np.mean(buf[-168:]))

            # --- Update load-diff features ---
            if "load_diff_1" in row.index and len(buf) >= 2:
                row["load_diff_1"] = buf[-1] - buf[-2]
            if "load_diff_24" in row.index and len(buf) >= 48:
                row["load_diff_24"] = buf[-24] - buf[-48]

            if fut is not None and h < len(fut):
                # --- The forecast hour's own weather and calendar ---
                for col in exog:
                    value = fut.at[h, col]
                    if pd.notna(value):
                        row[col] = value
            else:
                # --- No future row: advance the hour, hold everything else ---
                new_hour = (base_hour + h + 1) % 24
                if "hour" in row.index:
                    row["hour"] = new_hour
                if "sin_hour" in row.index:
                    row["sin_hour"] = math.sin(2.0 * math.pi * new_hour / 24.0)
                if "cos_hour" in row.index:
                    row["cos_hour"] = math.cos(2.0 * math.pi * new_hour / 24.0)
                if "temp_x_hour" in row.index and "temp_c" in row.index:
                    row["temp_x_hour"] = float(row["temp_c"]) * new_hour

            # Predict and buffer
            row_df = pd.DataFrame([row])
            y_pred = float(predict_fn(row_df))
            preds.append(y_pred)
            hist_buf = hist_buf + [y_pred]  # create new list to avoid aliasing

        return preds

    def _multi_step(self, y1: float, history: pd.Series, horizon: int) -> list[float]:
        """Deprecated: use _recursive_multi_step instead.

        Kept for backward compatibility. Falls back to seasonal-naive (last-week
        same-hour pattern), which is far more realistic than linear extrapolation.
        """
        if len(history) >= 168:
            base = history.astype(float).tolist()[-168:]
            return [base[h % 168] for h in range(horizon)]
        return [float(y1)] * horizon

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str | Path) -> BaseAgent:
        with Path(path).open("rb") as f:
            agent = pickle.load(f)
        if not isinstance(agent, BaseAgent):
            raise TypeError(f"expected BaseAgent at {path}")
        return agent

    def _latency_ms(self, t0: float) -> float:
        return (time.perf_counter() - t0) * 1000
