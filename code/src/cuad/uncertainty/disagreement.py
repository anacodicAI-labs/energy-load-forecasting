from __future__ import annotations

import numpy as np

from cuad.config.settings import get_settings
from cuad.data.schemas import AgentOutput


def spread(outputs: list[AgentOutput], metric: str = "std") -> list[float]:
    if not outputs:
        return []
    s = get_settings()
    mat = np.array([o.y_hat for o in outputs if o.y_hat])
    if metric == "quantile_range":
        lo = np.quantile(mat, 0.1, axis=0)
        hi = np.quantile(mat, 0.9, axis=0)
        sp = hi - lo
    else:
        sp = mat.std(axis=0)
    return np.maximum(sp, s.spread_floor).tolist()
