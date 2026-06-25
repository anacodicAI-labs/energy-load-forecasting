from __future__ import annotations

import pickle
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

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


@dataclass
class AgentConfig:
    horizon: int = 24
    save_dir: Path | None = None
    hyperparams: dict[str, Any] = field(default_factory=dict)


class BaseAgent(ABC):
    name: str

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series, cfg: AgentConfig) -> BaseAgent: ...

    @abstractmethod
    def predict(self, X: pd.DataFrame, horizon: int) -> AgentOutput: ...

    def _multi_step(self, y1: float, history: pd.Series, horizon: int) -> list[float]:
        if len(history) >= 2:
            slope = float(history.iloc[-1] - history.iloc[-2])
        else:
            slope = 0.0
        return [float(y1 + slope * h) for h in range(horizon)]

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
