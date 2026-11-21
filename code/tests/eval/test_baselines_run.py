from __future__ import annotations

import pytest


def _lightgbm_available() -> bool:
    try:
        import lightgbm  # noqa: F401

        return True
    except OSError:
        return False


def test_baselines_run():
    from cuad.config.settings import get_settings
    from cuad.eval.baselines import run_baseline
    import pandas as pd

    s = get_settings()
    if not s.features_path.is_file():
        pytest.skip("features not built")
    features = pd.read_parquet(s.features_path)
    names = ["seasonal_naive", "constant_width", "cuad"]
    if _lightgbm_available():
        names.insert(1, "lightgbm_only")
    for name in names:
        row = run_baseline(name, features, horizon=6)
        assert "point" in row
        assert "y_true" in row
        assert len(row["point"]) == len(row["y_true"])
        assert len(row["point"]) > 0


def test_rolling_origin_context_ends_before_truth():
    import pandas as pd

    from cuad.eval.baselines import rolling_origin_eval

    train_df = pd.DataFrame({"load_mw": [10.0, 10.0]})
    cal_df = pd.DataFrame({"load_mw": [20.0, 20.0]})
    test_df = pd.DataFrame({"load_mw": [999.0, 1_000.0]})
    features = pd.concat([train_df, cal_df, test_df], ignore_index=True)

    result = rolling_origin_eval(
        "seasonal_naive",
        features,
        1,
        train_df=train_df,
        cal_df=cal_df,
        test_df=test_df,
        step=1,
    )

    assert result["y_true"][0] == 999.0
    assert result["point"][0] == 20.0


def test_calibration_uses_requested_horizon():
    import pandas as pd

    from cuad.data.schemas import AgentOutput
    from cuad.eval.baselines import _calibrate_panel

    class RecordingAgent:
        def __init__(self, name: str, prediction: float) -> None:
            self.name = name
            self.prediction = prediction
            self.horizons: list[int] = []

        def predict(self, features: pd.DataFrame, horizon: int, future=None) -> AgentOutput:
            self.horizons.append(horizon)
            return AgentOutput(
                agent=self.name,
                y_hat=[self.prediction] * horizon,
                latency_ms=0.0,
            )

    agents = [RecordingAgent("a", 10.0), RecordingAgent("b", 20.0)]
    train_df = pd.DataFrame({"load_mw": [5.0, 5.0]})
    cal_df = pd.DataFrame({"load_mw": [30.0, 40.0]})

    cal_point, cal_spread, cal_y = _calibrate_panel(
        agents,
        cal_df,
        train_df,
        horizon=2,
    )

    assert agents[0].horizons == [2]
    assert agents[1].horizons == [2]
    assert len(cal_point) == len(cal_spread) == len(cal_y) == 2
    assert cal_y == [30.0, 40.0]


def test_run_evaluation_reuses_predictions_for_dm(monkeypatch, tmp_path):
    from types import SimpleNamespace

    import pandas as pd

    from cuad.eval import runner

    features_path = tmp_path / "features.parquet"
    features_path.touch()
    settings = SimpleNamespace(
        features_path=features_path,
        project_root=tmp_path,
        data_region="ISO-NE",
        alpha=0.1,
        seed=42,
        eval_horizon_list=lambda: [1, 4, 12, 24, 48],
    )
    calls: dict[tuple[str, int], int] = {}

    def fake_run_baseline(
        name: str,
        features: pd.DataFrame,
        horizon: int,
        trained_panel: list | None = None,
    ) -> dict:
        key = (name, horizon)
        calls[key] = calls.get(key, 0) + 1
        raw = {
            "y_true": [100.0] * horizon,
            "point": [100.0] * horizon,
        }
        if name == "cuad":
            raw["lo"] = [90.0] * horizon
            raw["hi"] = [110.0] * horizon
        return raw

    monkeypatch.setattr(runner, "get_settings", lambda: settings)
    monkeypatch.setattr(runner, "BASELINES", ("nbeats", "cuad"))
    monkeypatch.setattr(runner, "run_baseline", fake_run_baseline)
    monkeypatch.setattr(runner, "train_eval_panel", lambda features, horizon: [])
    monkeypatch.setattr(runner.pd, "read_parquet", lambda _: pd.DataFrame())

    payload = runner.run_evaluation(write_table=False)

    assert len(payload["rows"]) == 10
    assert len(calls) == 10
    assert set(calls.values()) == {1}


def test_run_evaluation_reports_pooled_and_aci_variants_without_dm(monkeypatch, tmp_path):
    from types import SimpleNamespace

    import pandas as pd

    from cuad.eval import runner

    features_path = tmp_path / "features.parquet"
    features_path.touch()
    settings = SimpleNamespace(features_path=features_path, project_root=tmp_path, data_region="ISO-NE", alpha=0.1, seed=42,
                               eval_horizon_list=lambda: [1, 4, 12, 24, 48])

    def fake_run_baseline(name, features, horizon, trained_panel=None) -> dict:
        raw = {"y_true": [100.0] * horizon, "point": [101.0] * horizon}
        if name == "cuad":
            for key in ("lo", "pooled_lo", "aci_lo"):
                raw[key] = [90.0] * horizon
            for key in ("hi", "pooled_hi", "aci_hi"):
                raw[key] = [110.0] * horizon
        return raw

    monkeypatch.setattr(runner, "get_settings", lambda: settings)
    monkeypatch.setattr(runner, "BASELINES", ("seasonal_naive", "cuad"))
    monkeypatch.setattr(runner, "run_baseline", fake_run_baseline)
    monkeypatch.setattr(runner, "train_eval_panel", lambda features, horizon: [])
    monkeypatch.setattr(runner.pd, "read_parquet", lambda _: pd.DataFrame())

    payload = runner.run_evaluation(write_table=False)
    assert set(payload["cuad_details"]) == {"1", "4", "12", "24", "48"}
    assert "cpu_count" in payload["hardware"]
    rows = payload["rows"]
    h24 = {r["method"]: r for r in rows if r["horizon"] == 24}
    assert set(h24) == {"seasonal_naive", "cuad", "cuad_pooled", "cuad_aci"}
    for variant in ("cuad", "cuad_pooled", "cuad_aci"):
        assert h24[variant]["DM_stat"] is None and h24[variant]["PICP"] == 1.0
    assert h24["seasonal_naive"]["DM_stat"] is not None


def test_run_evaluation_trains_one_panel_per_horizon(monkeypatch, tmp_path):
    from types import SimpleNamespace

    import pandas as pd

    from cuad.eval import runner

    features_path = tmp_path / "features.parquet"
    features_path.touch()
    settings = SimpleNamespace(
        features_path=features_path,
        project_root=tmp_path,
        data_region="ISO-NE",
        alpha=0.1,
        seed=42,
        eval_horizon_list=lambda: [1, 4, 12, 24, 48],
    )
    trained: list[int] = []
    received: dict[tuple[str, int], object] = {}

    def fake_train_panel(features: pd.DataFrame, horizon: int) -> list:
        trained.append(horizon)
        return [f"panel-h{horizon}"]

    def fake_run_baseline(name, features, horizon, trained_panel=None) -> dict:
        received[(name, horizon)] = trained_panel
        return {"y_true": [100.0] * horizon, "point": [100.0] * horizon}

    monkeypatch.setattr(runner, "get_settings", lambda: settings)
    monkeypatch.setattr(runner, "BASELINES", ("seasonal_naive", "constant_width", "cuad"))
    monkeypatch.setattr(runner, "run_baseline", fake_run_baseline)
    monkeypatch.setattr(runner, "train_eval_panel", fake_train_panel)
    monkeypatch.setattr(runner.pd, "read_parquet", lambda _: pd.DataFrame())

    runner.run_evaluation(write_table=False)

    assert trained == [1, 4, 12, 24, 48]
    for h in trained:
        assert received[("seasonal_naive", h)] is None
        assert received[("constant_width", h)] is received[("cuad", h)]
        assert received[("cuad", h)] == [f"panel-h{h}"]


def test_constant_width_trains_panel_once(monkeypatch):
    from types import SimpleNamespace

    import pandas as pd

    from cuad.data.schemas import AgentOutput
    from cuad.eval import baselines

    class RecordingAgent:
        def __init__(self, name: str, prediction: float) -> None:
            self.name = name
            self.prediction = prediction
            self.predict_calls = 0

        def predict(self, features: pd.DataFrame, horizon: int, future=None) -> AgentOutput:
            self.predict_calls += 1
            return AgentOutput(
                agent=self.name,
                y_hat=[self.prediction] * horizon,
                latency_ms=0.0,
            )

    agents = [
        RecordingAgent("a", 10.0),
        RecordingAgent("b", 20.0),
    ]
    frames = {
        "train": pd.DataFrame({"load_mw": [10.0, 11.0]}),
        "calibration": pd.DataFrame({"load_mw": [20.0, 21.0, 22.0]}),
        "test": pd.DataFrame({"load_mw": [30.0, 31.0, 32.0, 33.0]}),
    }
    settings = SimpleNamespace(
        splits_path="splits.json",
        eval_roll_step=1,
        seed=42,
        combine_method="mean",
        spread_metric="std",
        alpha=0.1,
        origin_hour=lambda: None,
    )
    train_calls = []

    def fake_train_panel(train_df: pd.DataFrame, horizon: int):
        train_calls.append(horizon)
        return agents

    def fail_run_panel(*args, **kwargs):
        raise AssertionError("constant_width retrained the panel")

    monkeypatch.setattr(baselines, "get_settings", lambda: settings)
    monkeypatch.setattr(baselines, "load_splits", lambda _: {})
    monkeypatch.setattr(
        baselines,
        "slice_by_split",
        lambda features, splits, name: frames[name],
    )
    monkeypatch.setattr(baselines, "_train_panel_once", fake_train_panel)
    monkeypatch.setattr(baselines, "run_panel", fail_run_panel, raising=False)

    result = baselines.run_baseline(
        "constant_width",
        pd.concat(frames.values(), ignore_index=True),
        horizon=1,
    )

    assert train_calls == [1]
    # predict-only: 3 calibration origins + 4 test origins, never a refit
    assert agents[0].predict_calls == 7
    assert agents[1].predict_calls == 7
    assert len(result["point"]) == 4
