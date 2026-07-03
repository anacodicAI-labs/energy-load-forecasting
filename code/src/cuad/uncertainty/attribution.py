from __future__ import annotations

import numpy as np

from cuad.data.schemas import AgentOutput, Attribution


def attribute(outputs: list[AgentOutput], point: list[float]) -> Attribution:
    per: dict[str, list[float]] = {}
    dom: list[str] = []
    for o in outputs:
        dev = [a - b for a, b in zip(o.y_hat, point)]
        per[o.agent] = dev
    for h in range(len(point)):
        best_agent = max(outputs, key=lambda o: abs(per[o.agent][h]))
        dom.append(best_agent.agent)
    return Attribution(per_agent_deviation=per, dominant_agent_per_hour=dom)
