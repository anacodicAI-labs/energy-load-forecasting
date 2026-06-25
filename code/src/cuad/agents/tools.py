from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from cuad.config.settings import get_settings
from cuad.agents.base import AgentConfig, FEATURE_COLS
from cuad.agents.registry import AGENT_CLASSES, build_panel, create_agent, get_agent_hyperparams
from cuad.data.schemas import AgentOutput


def _fit_predict_one(
    agent_name: str,
    features: pd.DataFrame,
    train_df: pd.DataFrame,
    horizon: int,
) -> AgentOutput:
    s = get_settings()
    hp = get_agent_hyperparams(agent_name, s)
    agent = create_agent(agent_name, hyperparams=hp, settings=s)
    t0 = time.perf_counter()
    cfg = AgentConfig(horizon=horizon, hyperparams=hp)
    cols = [c for c in FEATURE_COLS if c in features.columns]
    try:
        agent.fit(train_df[cols + ["load_mw"]].dropna(), train_df["load_mw"].dropna(), cfg)
        return agent.predict(features[cols].dropna(), horizon)
    except Exception as exc:
        fallback = float(train_df["load_mw"].iloc[-1])
        return AgentOutput(
            agent=agent_name,
            y_hat=[fallback] * horizon,
            latency_ms=(time.perf_counter() - t0) * 1000,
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
    if agent_names is not None:
        names = agent_names
    else:
        panel = build_panel()
        names = [a.name for a in panel]
        
    if parallel and len(names) > 1:
        outputs: list[AgentOutput | None] = [None] * len(names)
        with ThreadPoolExecutor(max_workers=len(names)) as pool:
            futs = {
                pool.submit(_fit_predict_one, n, features, train_df, horizon): i
                for i, n in enumerate(names)
            }
            for fut in as_completed(futs):
                idx = futs[fut]
                outputs[idx] = fut.result()
        return [o for o in outputs if o is not None]
    outputs = [_fit_predict_one(n, features, train_df, horizon) for n in names]
    ok = [o for o in outputs if "error" not in o.meta]
    if len(ok) < 2:
        raise RuntimeError(f"Panel needs ≥2 agents; only {len(ok)} succeeded")
    return outputs
