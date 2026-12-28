from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cuad.agents.foundation_ts import FoundationTSAgent
from cuad.agents.lightgbm_agent import LightGBMAgent
from cuad.agents.lstm_agent import LSTMAgent
from cuad.agents.ridge import RidgeAgent
from cuad.agents.sarima_agent import SARIMAAgent
from cuad.agents.quantile_agent import QuantileAgent
from cuad.agents.xgboost_agent import XGBoostAgent
from cuad.agents.ets_agent import ETSAgent
from cuad.agents.prophet_agent import ProphetAgent
from cuad.agents.nbeats_agent import NBEATSAgent
from cuad.config.settings import Settings, get_settings
from cuad.agents.base import AgentConfig, BaseAgent


AGENT_CLASSES: dict[str, type[BaseAgent]] = {
    "ridge": RidgeAgent,
    "lightgbm": LightGBMAgent,
    "lstm": LSTMAgent,
    "foundation_ts": FoundationTSAgent,
    "sarima": SARIMAAgent,
    "ets": ETSAgent,
    "prophet": ProphetAgent,
    "quantile": QuantileAgent,
    "xgboost": XGBoostAgent,
    "nbeats": NBEATSAgent,
}

AGENT_FAMILIES: dict[str, str] = {
    "ridge": "linear",
    "lightgbm": "tree",
    "lstm": "neural",
    "foundation_ts": "foundation",
    "sarima": "statistical",
    "ets": "statistical",
    "prophet": "statistical",
    "quantile": "quantile",
    "xgboost": "tree",
    "nbeats": "neural",
}

# Agents whose fit() consumes the exogenous FEATURE_COLS (weather, calendar,
# lags). Every other agent is univariate: it ignores X and fits on the load
# series alone, so it has zero exogenous predictors. This is the single source
# of truth for the p in adjusted R^2 (see eval.metrics.adjusted_r2); keep it in
# sync when an agent changes what it fits on.
EXOGENOUS_FEATURE_AGENTS: frozenset[str] = frozenset(
    {"ridge", "lightgbm", "xgboost", "quantile"}
)


def load_best_params(path: Path | str | None = None) -> dict[str, dict[str, Any]]:
    s = get_settings()
    p = Path(path) if path is not None else s.best_params_path
    if not p.is_file():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def get_agent_hyperparams(agent_name: str, settings: Settings | None = None) -> dict[str, Any]:
    s = settings or get_settings()
    if not s.use_tuned_params:
        return {}
    return load_best_params(s.best_params_path).get(agent_name, {})


def create_agent(
    agent_name: str,
    *,
    hyperparams: dict[str, Any] | None = None,
    settings: Settings | None = None,
) -> BaseAgent:
    s = settings or get_settings()
    cls = AGENT_CLASSES.get(agent_name)
    if cls is None:
        raise ValueError(f"Unknown agent: {agent_name}")
    hp = hyperparams if hyperparams is not None else get_agent_hyperparams(agent_name, s)
    if agent_name == "lstm":
        return LSTMAgent(
            lookback=int(hp.get("lookback", s.lstm_lookback)),
            epochs=int(hp.get("epochs", 30)),
        )
    return cls()


def build_panel(settings: Settings | None = None) -> list[BaseAgent]:
    s = settings or get_settings()
    names = s.panel_names()
    if not s.foundation_enabled:
        names = [n for n in names if n != "foundation_ts"]
    return [create_agent(name, settings=s) for name in names]
