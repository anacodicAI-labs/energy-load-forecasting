from __future__ import annotations

import numpy as np
import pandas as pd

from cuad.agents.base import AgentConfig
from cuad.agents.lstm_agent import LSTMAgent
from cuad.config.settings import get_settings
from cuad.data.splits import load_splits, slice_by_split


def test_lstm_predictions_are_mw_scale():
    """LSTM output must stay on the MW scale of the training series.

    Guards the z-score standardization in lstm_agent.py: without it the model
    saturates on raw ~10000 MW inputs and collapses toward zero while still
    reporting backend=pytorch (no error), so the panel treats it as healthy.
    """
    s = get_settings()
    features = pd.read_parquet(s.features_path)
    splits = load_splits(s.splits_path)
    train = slice_by_split(features, splits, "train")

    # A recent slice of the real training series keeps the fit fast while
    # staying on the true MW scale.
    train = train.tail(2000)
    y = train["load_mw"].astype(float)
    train_median = float(y.median())

    agent = LSTMAgent(lookback=168, epochs=10)
    agent.fit(train, y, AgentConfig(horizon=24, hyperparams={"lookback": 168, "epochs": 10}))
    out = agent.predict(train, horizon=24)

    # Force the trained path; the AR fallback would not exercise standardization.
    assert out.meta.get("backend") == "pytorch"
    pred_median = float(np.median(out.y_hat))
    assert train_median / 3.0 <= pred_median <= train_median * 3.0, (
        f"LSTM median {pred_median:.1f} not within 3x of training median {train_median:.1f}"
    )
