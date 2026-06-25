from __future__ import annotations

import numpy as np

from cuad.data.schemas import AgentOutput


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
