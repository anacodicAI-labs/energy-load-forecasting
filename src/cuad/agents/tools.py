from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

from cuad.config.settings import get_settings
from cuad.agents.base import EXOGENOUS_COLS, AgentConfig, BaseAgent, FEATURE_COLS
from cuad.agents.registry import AGENT_CLASSES, build_panel, create_agent, get_agent_hyperparams
from cuad.data.schemas import AgentOutput


def set_global_seeds(seed: int) -> None:
    """Set random seeds for numpy, random, torch, and lightgbm for reproducibility."""
    import random as _random
    _random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def fit_agent(agent_name: str, train_df: pd.DataFrame, horizon: int) -> BaseAgent:
    """Create and fit one agent on train_df, seeded and with any tuned hyperparameters."""
    s = get_settings()
    # Seed before every fit so results are deterministic regardless of call order
    set_global_seeds(s.seed)
    hp = get_agent_hyperparams(agent_name, s)
    # Propagate seed into agent hyperparams where applicable (sklearn, lgb, xgb)
    if "random_state" not in hp:
        hp = {**hp, "random_state": s.seed}
    agent = create_agent(agent_name, hyperparams=hp, settings=s)
    cols = [c for c in FEATURE_COLS if c in train_df.columns]
    cfg = AgentConfig(horizon=horizon, hyperparams=hp)
    t0 = time.perf_counter()
    agent.fit(train_df[cols + ["load_mw"]].dropna(), train_df["load_mw"].dropna(), cfg)
    agent.fit_seconds = time.perf_counter() - t0  # training cost (paper Table 5)
    return agent


def predict_context(features: pd.DataFrame) -> pd.DataFrame:
    """The frame an agent forecasts from: the feature columns plus observed load.

    load_mw must stay in. Agents read it as the recent history the forecast
    starts from; without it they fall back to the series they were trained on
    and forecast from the end of the training data instead of from `features`.
    """
    cols = [c for c in FEATURE_COLS + ["load_mw"] if c in features.columns]
    return features[cols].dropna()


def future_context(rows: pd.DataFrame) -> pd.DataFrame:
    """The forecast hours' known inputs: EXOGENOUS_COLS only, in time order.

    Weather, calendar and Fourier columns of the hours being forecast. Load and
    every load-derived column are dropped, so nothing about the load being
    forecast can reach an agent. Rows are kept even if a value is missing (the
    recursion then holds the last observed value), so position h is lead h + 1.
    """
    cols = [c for c in EXOGENOUS_COLS if c in rows.columns]
    return rows[cols].reset_index(drop=True)


def _fit_predict_one(
    agent_name: str,
    features: pd.DataFrame,
    train_df: pd.DataFrame,
    horizon: int,
    future: pd.DataFrame | None = None,
) -> AgentOutput:
    t0 = time.perf_counter()
    print(f"[agent] {agent_name:20s} → fitting on {len(train_df)} rows ...", flush=True)
    try:
        agent = fit_agent(agent_name, train_df, horizon)
        result = agent.predict(predict_context(features), horizon, future=future)
        elapsed = time.perf_counter() - t0
        print(f"[agent] {agent_name:20s} ✓ done  ({elapsed:.1f}s)", flush=True)
        return result
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        print(f"[agent] {agent_name:20s} ✗ ERROR ({elapsed:.1f}s): {exc}", flush=True)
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
    future: pd.DataFrame | None = None,
) -> list[AgentOutput]:
    """Fit every panel agent on train_df and forecast the hours after ``features``.

    ``future`` is ``future_context`` of the forecast hours, if they are known.
    A failing agent returns a flat line flagged with meta["error"]; R3 excludes
    such outputs, and it raises if fewer than two usable forecasts remain.
    """
    if agent_names is not None:
        names = agent_names
    else:
        panel = build_panel()
        names = [a.name for a in panel]

    print(f"\n[panel] Running {len(names)} agents: {names}", flush=True)

    if parallel and len(names) > 1:
        outputs: list[AgentOutput | None] = [None] * len(names)
        with ThreadPoolExecutor(max_workers=len(names)) as pool:
            futs = {
                pool.submit(_fit_predict_one, n, features, train_df, horizon, future): i
                for i, n in enumerate(names)
            }
            for fut in as_completed(futs):
                idx = futs[fut]
                outputs[idx] = fut.result()
        outputs = [o for o in outputs if o is not None]
    else:
        outputs = [_fit_predict_one(n, features, train_df, horizon, future) for n in names]
    # Same check on both paths (the parallel one used to skip it).
    ok = [o for o in outputs if "error" not in o.meta]
    if len(ok) < 2:
        raise RuntimeError(f"Panel needs ≥2 agents; only {len(ok)} succeeded")
    print(f"\n[panel] All {len(outputs)} agents complete. {len(ok)} succeeded.", flush=True)
    return outputs
