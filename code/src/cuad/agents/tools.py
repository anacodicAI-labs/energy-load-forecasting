from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Sequence

import pandas as pd

from cuad.config.settings import get_settings
from cuad.agents.base import AgentConfig, FEATURE_COLS, BaseAgent
from cuad.agents.registry import AGENT_CLASSES, build_panel, create_agent, get_agent_hyperparams
from cuad.data.schemas import AgentOutput


def _fit_one(
    agent_name: str,
    train_df: pd.DataFrame,
    horizon: int,
) -> BaseAgent:
    s = get_settings()
    hp = get_agent_hyperparams(agent_name, s)
    agent = create_agent(agent_name, hyperparams=hp, settings=s)
    cfg = AgentConfig(horizon=horizon, hyperparams=hp)
    cols = [c for c in FEATURE_COLS if c in train_df.columns]
    
    agent.fit(train_df[cols + ["load_mw"]].dropna(), train_df["load_mw"].dropna(), cfg)
    return agent


def fit_panel(train_df: pd.DataFrame, horizon: int, agent_names: list[str] | None = None, parallel: bool = False) -> list[BaseAgent]:
    """Train a panel of agents on the given training data once."""
    if agent_names is not None:
        names = agent_names
    else:
        names = [a.name for a in build_panel()]
        
    if parallel and len(names) > 1:
        agents: list[BaseAgent | None] = [None] * len(names)
        with ThreadPoolExecutor(max_workers=len(names)) as pool:
            futs = {
                pool.submit(_fit_one, n, train_df, horizon): i
                for i, n in enumerate(names)
            }
            for fut in as_completed(futs):
                idx = futs[fut]
                agents[idx] = fut.result()
        return [a for a in agents if a is not None]
    
    return [_fit_one(n, train_df, horizon) for n in names]


def _predict_one(agent: BaseAgent, features: pd.DataFrame, horizon: int) -> AgentOutput:
    t0 = time.perf_counter()
    cols = [c for c in FEATURE_COLS if c in features.columns]
    try:
        return agent.predict(features[cols].dropna(), horizon)
    except Exception as exc:
        return AgentOutput(
            agent=agent.name,
            y_hat=[0.0] * horizon,
            latency_ms=(time.perf_counter() - t0) * 1000,
            meta={"error": str(exc)},
        )


def predict_panel(agents: Sequence[BaseAgent], features: pd.DataFrame, horizon: int, parallel: bool = False) -> list[AgentOutput]:
    """Predict using a pre-trained panel of agents."""
    if parallel and len(agents) > 1:
        outputs: list[AgentOutput | None] = [None] * len(agents)
        with ThreadPoolExecutor(max_workers=len(agents)) as pool:
            futs = {
                pool.submit(_predict_one, a, features, horizon): i
                for i, a in enumerate(agents)
            }
            for fut in as_completed(futs):
                idx = futs[fut]
                outputs[idx] = fut.result()
        return [o for o in outputs if o is not None]
    
    outputs = [_predict_one(a, features, horizon) for a in agents]
    ok = [o for o in outputs if "error" not in o.meta]
    if len(ok) < 2:
        raise RuntimeError(f"Panel needs ≥2 agents; only {len(ok)} succeeded")
    return outputs


def _fit_predict_one(
    agent_name: str,
    features: pd.DataFrame,
    train_df: pd.DataFrame,
    horizon: int,
) -> AgentOutput:
    try:
        agent = _fit_one(agent_name, train_df, horizon)
        return _predict_one(agent, features, horizon)
    except Exception as exc:
        fallback = float(train_df["load_mw"].iloc[-1]) if not train_df.empty else 0.0
        return AgentOutput(
            agent=agent_name,
            y_hat=[fallback] * horizon,
            latency_ms=0.0,
            meta={"error": str(exc)},
        )


def forecast(agent_name: str, features: pd.DataFrame, horizon: int, *, train_df: pd.DataFrame | None = None) -> AgentOutput:
    if agent_name not in AGENT_CLASSES:
        return AgentOutput(
            agent=agent_name,
            y_hat=[0.0] * horizon,
            latency_ms=0.0,
            meta={"error": f"unknown agent {agent_name}"},
        )
    train = train_df if train_df is not None and len(train_df) > 10 else features
    return _fit_predict_one(agent_name, features, train, horizon)


def run_panel(
    features: pd.DataFrame,
    horizon: int,
    train_df: pd.DataFrame,
    *,
    parallel: bool = False,
    agent_names: list[str] | None = None,
) -> list[AgentOutput]:
    """Legacy helper that fits AND predicts. (Slow if called in a loop)"""
    agents = fit_panel(train_df, horizon, agent_names=agent_names, parallel=parallel)
    return predict_panel(agents, features, horizon, parallel=parallel)
