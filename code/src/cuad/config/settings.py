"""Central pydantic-settings for CUAD."""

from __future__ import annotations

import re
from datetime import date
from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# src/cuad/config/settings.py → project root is parents[3]
PROJECT_ROOT = Path(__file__).resolve().parents[3]
ENV_FILE = PROJECT_ROOT / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE) if ENV_FILE.is_file() else None,
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    project_root: Path = Field(default=PROJECT_ROOT)
    runs_dir: str = Field(default="runs", validation_alias="PANELCAST_ORCH_RUNS_DIR")
    saved_models_dir: str = Field(default="saved_models", validation_alias="PANELCAST_AGENTS_SAVE_DIR")

    data_region: str = Field(default="ISO-NE", validation_alias="PANELCAST_DATA_REGION")
    weather_provider: str = Field(default="open_meteo", validation_alias="PANELCAST_DATA_WEATHER_PROVIDER")
    weather_station: str = Field(default="BOS", validation_alias="PANELCAST_DATA_WEATHER_STATION")
    lags: str = Field(default="24,48,168", validation_alias="PANELCAST_DATA_LAGS")
    roll_windows: str = Field(default="24", validation_alias="PANELCAST_DATA_ROLL_WINDOWS")
    # Study period: the days build-data pulls when neither --days nor
    # --start/--end is given (local calendar days, inclusive).
    data_start: date = Field(default=date(2019, 1, 1), validation_alias="PANELCAST_DATA_START")
    data_end: date = Field(default=date(2024, 12, 31), validation_alias="PANELCAST_DATA_END")
    # "calendar" splits on local (US/Eastern) midnight: train before cal_start,
    # calibration from cal_start, test from test_start. The defaults are the
    # paper's design: train 2019-2022, calibrate 2023, test 2024.
    # "fraction" is the train_frac / cal_frac row split, for short --days builds.
    split_mode: str = Field(default="calendar", validation_alias="PANELCAST_DATA_SPLIT_MODE")
    cal_start: date = Field(default=date(2023, 1, 1), validation_alias="PANELCAST_DATA_CAL_START")
    test_start: date = Field(default=date(2024, 1, 1), validation_alias="PANELCAST_DATA_TEST_START")
    # Last local day of the test split, inclusive. Unset: the test split runs
    # to the end of the data (the paper's main run). Hours after it belong to
    # no split.
    test_end: date | None = Field(default=None, validation_alias="PANELCAST_DATA_TEST_END")
    # A named replication fold (e.g. "test2023": calibrate 2022, test 2023).
    # Gives the fold its own processed data (regime thresholds are fitted on
    # its own train years) and its own results folder, so it never overwrites
    # the main run. Raw downloads stay shared. Empty: the main run.
    fold: str = Field(default="", validation_alias="PANELCAST_FOLD")
    train_frac: float = Field(default=0.7, validation_alias="PANELCAST_DATA_TRAIN_FRAC")
    cal_frac: float = Field(default=0.15, validation_alias="PANELCAST_DATA_CAL_FRAC")
    cache_enabled: bool = Field(default=True, validation_alias="PANELCAST_DATA_CACHE_ENABLED")
    use_synthetic_if_missing: bool = Field(
        default=False, validation_alias="PANELCAST_DATA_USE_SYNTHETIC_IF_MISSING"
    )

    iso_ne_username: str = Field(default="", validation_alias="ISO_NE_USERNAME")
    iso_ne_password: str = Field(default="", validation_alias="ISO_NE_PASSWORD")
    noaa_token: str = Field(default="", validation_alias="NOAA_TOKEN")
    eia_api_key: str = Field(default="", validation_alias="EIA_API_KEY")
    acn_api_token: str = Field(default="", validation_alias="ACN_API_TOKEN")

    # The paper's seven-model panel. foundation_ts needs the `foundation` extra
    # (chronos-forecasting) and lstm needs torch; without them the benchmark
    # stops rather than scoring a smaller panel under the same name.
    panel: str = Field(
        default="ridge,lightgbm,xgboost,lstm,sarima,quantile,foundation_ts",
        validation_alias="PANELCAST_AGENTS_PANEL",
    )
    foundation_enabled: bool = Field(default=True, validation_alias="PANELCAST_AGENTS_FOUNDATION_ENABLED")
    # Any Chronos checkpoint BaseChronosPipeline loads (T5 or Bolt), and where
    # to run it: "auto" = cuda if available, else cpu.
    foundation_model: str = Field(default="amazon/chronos-bolt-base", validation_alias="PANELCAST_AGENTS_FOUNDATION_MODEL")
    foundation_device: str = Field(default="auto", validation_alias="PANELCAST_AGENTS_FOUNDATION_DEVICE")
    lstm_lookback: int = Field(default=168, validation_alias="PANELCAST_AGENTS_LSTM_LOOKBACK")
    use_tuned_params: bool = Field(default=False, validation_alias="PANELCAST_AGENTS_USE_TUNED_PARAMS")

    cv_n_folds: int = Field(default=5, validation_alias="PANELCAST_CV_N_FOLDS")
    cv_min_train_rows: int = Field(default=4032, validation_alias="PANELCAST_CV_MIN_TRAIN_ROWS")
    cv_val_rows: int = Field(default=168, validation_alias="PANELCAST_CV_VAL_ROWS")
    cv_horizon: int = Field(default=24, validation_alias="PANELCAST_CV_HORIZON")
    cv_step: int = Field(default=24, validation_alias="PANELCAST_CV_STEP")
    cv_tune_metric: str = Field(default="MAPE", validation_alias="PANELCAST_CV_TUNE_METRIC")

    alpha: float = Field(default=0.1, validation_alias="PANELCAST_UNCERTAINTY_ALPHA")
    combine_method: str = Field(default="mean", validation_alias="PANELCAST_UNCERTAINTY_COMBINE")
    spread_metric: str = Field(default="std", validation_alias="PANELCAST_UNCERTAINTY_SPREAD_METRIC")
    # per_lead (default, the paper's method): one factor per lead time.
    # split: one factor pooled over all leads. Also constant / two_sided / aci.
    conformal_mode: str = Field(default="per_lead", validation_alias="PANELCAST_UNCERTAINTY_MODE")
    aci_gamma: float = Field(default=0.005, validation_alias="PANELCAST_UNCERTAINTY_ACI_GAMMA")
    # beta, added to the spread in the score and the interval: "median" of the
    # calibration spreads (default), "p<percentile>" of them, or a number of MW.
    # Fixed from calibration data, never from test results.
    spread_beta: str = Field(default="median", validation_alias="PANELCAST_UNCERTAINTY_BETA")
    spread_floor: float = Field(default=1e-3, validation_alias="PANELCAST_UNCERTAINTY_SPREAD_FLOOR")
    two_sided_conformal: bool = Field(default=False, validation_alias="PANELCAST_UNCERTAINTY_TWO_SIDED")
    calibration_max_steps: int = Field(default=50, validation_alias="PANELCAST_UNCERTAINTY_CAL_MAX_STEPS")
    fast_calibration: bool = Field(default=True, validation_alias="PANELCAST_UNCERTAINTY_FAST_CALIBRATION")

    gate_enabled: bool = Field(default=False, validation_alias="PANELCAST_ORCH_GATE_ENABLED")
    parallel_agents: bool = Field(default=True, validation_alias="PANELCAST_ORCH_PARALLEL_AGENTS")

    api_port: int = Field(default=8000, validation_alias="PANELCAST_IF_API_PORT")
    mcp_enabled: bool = Field(default=False, validation_alias="PANELCAST_IF_MCP_ENABLED")

    # Reproducibility
    seed: int = Field(default=42, validation_alias="PANELCAST_SEED")

    # Forecast origins in calibration and test: one per day at this LOCAL
    # (US/Eastern) clock hour, default 0 = midnight, so lead h is always the
    # same hour of day. "none" switches to one origin every eval_roll_step rows.
    eval_origin_hour: str = Field(default="0", validation_alias="PANELCAST_EVAL_ORIGIN_HOUR")
    # Rolling-origin stride in hours, used only when eval_origin_hour is "none".
    eval_roll_step: int = Field(default=24, validation_alias="PANELCAST_EVAL_ROLL_STEP")
    # Horizons `eval` benchmarks. The paper uses 24 (leads 1-24 from each
    # daily origin). Shorter horizons with daily origins would only ever score
    # the hours right after midnight; for those set eval_origin_hour=none and
    # an eval_roll_step that is not a multiple of 24 (e.g. 23).
    eval_horizons: str = Field(default="24", validation_alias="PANELCAST_EVAL_HORIZONS")
    # 95 % confidence intervals on every reported metric: moving-block
    # bootstrap over consecutive forecast origins. A block of 7 daily origins
    # keeps a week (and a multi-day heatwave) together, so dependence across
    # neighbouring days widens the interval instead of being ignored. 1 = whole
    # origins drawn independently.
    eval_bootstrap_block_days: int = Field(default=7, validation_alias="PANELCAST_EVAL_BOOTSTRAP_BLOCK_DAYS")
    eval_bootstrap_n: int = Field(default=1000, validation_alias="PANELCAST_EVAL_BOOTSTRAP_N")

    @property
    def data_dir(self) -> Path:
        return self.project_root / "data"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @field_validator("test_end", mode="before")
    @classmethod
    def _blank_test_end_is_unset(cls, v: object) -> object:
        return None if isinstance(v, str) and not v.strip() else v

    @field_validator("fold")
    @classmethod
    def _fold_is_a_plain_name(cls, v: str) -> str:
        v = v.strip()
        if v and not re.fullmatch(r"[A-Za-z0-9_-]+", v):
            raise ValueError(f"PANELCAST_FOLD must be letters, digits, '_' or '-', got {v!r}")
        return v

    @property
    def region_processed_dir(self) -> Path:
        base = self.processed_dir / self.data_region
        return base / "folds" / self.fold if self.fold else base

    @property
    def features_path(self) -> Path:
        return self.region_processed_dir / "features.parquet"

    @property
    def splits_path(self) -> Path:
        return self.region_processed_dir / "splits.json"

    @property
    def runs_path(self) -> Path:
        return self.project_root / self.runs_dir

    @property
    def results_dir(self) -> Path:
        base = self.project_root / "results"
        return base / "folds" / self.fold if self.fold else base

    @property
    def best_params_path(self) -> Path:
        return self.results_dir / "best_params.json"

    def lag_hours(self) -> list[int]:
        return [int(x.strip()) for x in self.lags.split(",") if x.strip()]

    def roll_hour_windows(self) -> list[int]:
        return [int(x.strip()) for x in self.roll_windows.split(",") if x.strip()]

    def panel_names(self) -> list[str]:
        return [x.strip() for x in self.panel.split(",") if x.strip()]

    def origin_hour(self) -> int | None:
        """Local hour of the daily forecast origin, or None for fixed-stride origins."""
        text = str(self.eval_origin_hour).strip().lower()
        if text in ("", "none", "off"):
            return None
        hour = int(text)
        if not 0 <= hour <= 23:
            raise ValueError(f"PANELCAST_EVAL_ORIGIN_HOUR must be 0-23 or 'none', got {self.eval_origin_hour!r}")
        return hour

    def eval_horizon_list(self) -> list[int]:
        return [int(x.strip()) for x in self.eval_horizons.split(",") if x.strip()]

    def bootstrap_block_origins(self, spacing_h: int) -> int:
        """Bootstrap block length in forecast origins, for origins ``spacing_h`` hours apart."""
        days = max(1, int(self.eval_bootstrap_block_days))
        return max(1, round(days * 24 / max(1, int(spacing_h))))


@lru_cache
def get_settings() -> Settings:
    return Settings()
