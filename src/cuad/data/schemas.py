from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class FeatureRow(BaseModel):
    timestamp: datetime
    region: str = "ISO-NE"
    load_mw: float
    load_lag_24: float | None = None
    load_lag_48: float | None = None
    load_lag_168: float | None = None
    load_roll_mean_24: float | None = None
    load_roll_std_24: float | None = None
    temp_c: float | None = None
    wind_ms: float | None = None
    humidity: float | None = None
    precip: float | None = None
    solar_wm2: float | None = None  # global horizontal irradiance, W/m^2
    hour: int
    dow: int
    month: int
    is_holiday: bool = False
    is_weekend: bool = False
    event_flag: str | None = None
    imputed: bool = False


class SplitWindow(BaseModel):
    start: str
    end: str


class SplitSpec(BaseModel):
    version: str = "v1"
    region: str
    freq: str = "1H"
    train: SplitWindow
    calibration: SplitWindow
    test: SplitWindow
    rule: str = "temporal_only_no_shuffle"
    leakage_audit: str = "pending"
    config_hash: str = ""
    # Thresholds behind event_flag, fitted on the train split only (see
    # cuad.data.regimes). None when there was no temperature to fit them on.
    regime_thresholds: dict[str, float | None] = Field(default_factory=dict)


class LeakageReport(BaseModel):
    passed: bool
    violations: list[str] = Field(default_factory=list)


class AgentOutput(BaseModel):
    agent: str
    y_hat: list[float]
    quantiles: dict[float, list[float]] | None = None
    latency_ms: float
    cost_usd: float | None = None
    meta: dict[str, Any] = Field(default_factory=dict)


class Interval(BaseModel):
    alpha: float
    lo: list[float]
    hi: list[float]
    # Scale factor. With per-lead calibration this is the MEAN of the factors,
    # a summary only; the factors are in q_hat_by_lead (index 0 = lead 1).
    q_hat: float
    q_hat_by_lead: list[float] | None = None
    beta: float | None = None  # spread floor in MW; None for modes without a spread


class Attribution(BaseModel):
    per_agent_deviation: dict[str, list[float]]
    dominant_agent_per_hour: list[str]


class CVFold(BaseModel):
    fold_id: int
    train_start: int
    train_end: int
    val_start: int
    val_end: int


class CVFoldMetrics(BaseModel):
    fold_id: int
    n_samples: int
    MAPE: float
    RMSE: float
    MAE: float
    # None when undefined: a fold whose validation targets are constant has no
    # R^2, and Adj_R2 additionally needs n_samples > n_predictors + 1.
    R2: float | None = None
    Adj_R2: float | None = None


class CVResult(BaseModel):
    agent: str
    n_folds: int
    horizon: int
    step: int
    hyperparams: dict[str, Any] = Field(default_factory=dict)
    folds: list[CVFoldMetrics]
    aggregate: dict[str, float]


class TuningResult(BaseModel):
    agent: str
    metric: str
    best_hyperparams: dict[str, Any]
    best_score: float
    candidates: list[dict[str, Any]] = Field(default_factory=list)
