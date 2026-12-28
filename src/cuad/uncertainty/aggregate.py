from __future__ import annotations

import numpy as np

from cuad.data.schemas import AgentOutput

# Fewer usable members than this and there is no disagreement to measure.
MIN_PANEL = 2


def degraded_reason(output: AgentOutput) -> str:
    """Why an agent's forecast must not enter the panel, or "" if it is usable.

    "error"    - the agent raised, or failed to fit (meta["error"]).
    "stub"     - a placeholder curve, e.g. foundation_ts without Chronos.
    "fallback" - the agent quietly substituted another method, e.g. SARIMA or
                 LSTM falling back to seasonal naive, XGBoost to LightGBM.

    Such an output is excluded from the point forecast and the disagreement
    for that origin, never averaged in.
    """
    meta = output.meta or {}
    if meta.get("error"):
        return "error"
    if meta.get("stub"):
        return "stub"
    if meta.get("fallback"):
        return "fallback"
    return ""


def usable(outputs: list[AgentOutput]) -> tuple[list[AgentOutput], dict[str, str]]:
    """Split outputs into (usable, {agent: reason} for the excluded ones)."""
    keep: list[AgentOutput] = []
    excluded: dict[str, str] = {}
    for o in outputs:
        reason = degraded_reason(o)
        if reason:
            excluded[o.agent] = reason
        else:
            keep.append(o)
    return keep, excluded


def combine(outputs: list[AgentOutput], method: str = "mean", weights: dict[str, float] | None = None) -> list[float]:
    if not outputs:
        return []
    horizon = len(outputs[0].y_hat)
    mat = np.array([o.y_hat for o in outputs if o.y_hat])
    if method == "median":
        return np.median(mat, axis=0).tolist()
    if method == "weighted" and weights:
        w = np.array([weights.get(o.agent, 1.0) for o in outputs])
        w = w / w.sum()
        return (mat * w[:, None]).sum(axis=0).tolist()
    return mat.mean(axis=0).tolist()
