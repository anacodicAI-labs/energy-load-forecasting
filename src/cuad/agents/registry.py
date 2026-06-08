from __future__ import annotations

from cuad.agents.foundation_ts import FoundationTSAgent
from cuad.agents.lightgbm_agent import LightGBMAgent
from cuad.agents.lstm_agent import LSTMAgent
from cuad.agents.ridge import RidgeAgent
from cuad.config.settings import Settings, get_settings
from cuad.agents.base import AgentConfig, BaseAgent

AGENT_CLASSES: dict[str, type[BaseAgent]] = {
    "ridge": RidgeAgent,
    "lightgbm": LightGBMAgent,
    "lstm": LSTMAgent,
    "foundation_ts": FoundationTSAgent,
}

AGENT_FAMILIES: dict[str, str] = {
    "ridge": "linear",
    "lightgbm": "tree",
    "lstm": "neural",
    "foundation_ts": "foundation",
}


def build_panel(settings: Settings | None = None) -> list[BaseAgent]:
    s = settings or get_settings()
    names = s.panel_names()
    if not s.foundation_enabled:
        names = [n for n in names if n != "foundation_ts"]
    panel: list[BaseAgent] = []
    for name in names:
        cls = AGENT_CLASSES.get(name)
        if cls is None:
            raise ValueError(f"Unknown agent: {name}")
        if name == "lstm":
            panel.append(LSTMAgent(lookback=s.lstm_lookback))
        else:
            panel.append(cls())
    return panel
