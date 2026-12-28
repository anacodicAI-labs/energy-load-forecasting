from __future__ import annotations

from pathlib import Path
import importlib.util

import numpy as np
import pandas as pd
import pytest

from cuad.config.settings import get_settings
from cuad.data.schemas import AgentOutput
from cuad.data.sources.calendar import LOCAL_TZ
from cuad.eval import store_eval
from cuad.eval.forecast_store import generate_forecasts, load_forecasts

from .conftest import H


def test_store_layout(built):
    _, _, store, meta = built
    n_cal, n_test = meta["origins"]["n_calibration"], meta["origins"]["n_test"]
    assert len(store) == (n_cal + n_test) * H
    assert set(store["split"]) == {"calibration", "test"}
    assert sorted(store["lead"].unique()) == list(range(1, H + 1))
    for m in ("ridge", "lightgbm", "quantile"):
        assert {f"pred__{m}", f"status__{m}", f"ms__{m}"} <= set(store.columns)
        assert (store[f"status__{m}"] == "").all()
    assert {"q0.05__quantile", "q0.95__quantile"} <= set(store.columns)

    # forecasts issued at local midnight; each lead's hour follows its origin
    issued = pd.to_datetime(store["issued_at"], utc=True).dt.tz_convert(LOCAL_TZ)
    assert set(issued.dt.hour) == {0}
    lag = pd.to_datetime(store["timestamp"], utc=True) - pd.to_datetime(store["issued_at"], utc=True)
    assert (lag == pd.to_timedelta(store["lead"] - 1, unit="h")).all()

    # baselines only on test rows
    assert store.loc[store["split"] == "calibration", "base__ets"].isna().all()
    assert store.loc[store["split"] == "test", "base__ets"].notna().all()
    assert set(meta["baselines"]) >= {"seasonal_naive", "ets"}


def test_failed_baseline_is_recorded_not_fatal(built):
    _, _, _, meta = built
    if importlib.util.find_spec("neuralforecast") is not None:
        pytest.skip("neuralforecast installed: nbeats runs")
    assert "nbeats" in meta["baseline_errors"] and "nbeats" not in meta["baselines"]


def test_store_round_trips_through_disk(built):
    _, _, store, meta = built
    disk, disk_meta = load_forecasts(get_settings().results_dir / "forecasts", H)
    assert disk_meta["panel"] == meta["panel"] and disk_meta["version"] == meta["version"]
    pd.testing.assert_frame_equal(
        disk.drop(columns=["issued_at", "timestamp"]), store.drop(columns=["issued_at", "timestamp"]), check_dtype=False
    )


def test_member_unusable_at_every_calibration_origin_stops_before_test(built):
    features, panel, _, _ = built

    class _Stub:
        name = "chronos"

        def predict(self, X, horizon, future=None):
            return AgentOutput(agent="chronos", y_hat=[0.0] * horizon, latency_ms=1.0, meta={"stub": True})

    with pytest.raises(RuntimeError, match="no usable forecast"):
        generate_forecasts(features, H, settings=get_settings(), fitted_panel=[*panel, _Stub()], baselines=())


def test_excluded_member_is_left_out_of_cuad_but_kept_in_its_own_row(built):
    _, _, store, meta = built
    s = get_settings()
    st = store.copy()
    test_first = st.index[(st["split"] == "test") & (st["origin"] == st.loc[st["split"] == "test", "origin"].min())]
    st.loc[test_first, "status__quantile"] = "fallback"
    st.loc[test_first, "pred__quantile"] = 9e9

    cu = store_eval.cuad_intervals(st, meta, s)
    assert max(cu["point"]) < 1e9  # the fallback never enters the panel
    raws, _ = store_eval.method_raws(st, meta, s)
    assert max(raws["quantile_alone"]["point"]) == 9e9  # the single-model row reports what it returned
    assert store_eval.exclusions(st, meta)["test"] == {"quantile": {"fallback": 1}}


def test_evaluate_store_rows_and_details(built):
    _, _, store, meta = built
    rows, details = store_eval.evaluate_store(store, meta, get_settings())
    by = {r["method"]: r for r in rows}
    assert {"seasonal_naive", "ets", "ridge_alone", "lightgbm_alone", "quantile_alone",
            "constant_width", "cuad", "cuad_pooled", "cuad_aci"} <= set(by)
    for v in ("cuad", "cuad_pooled", "cuad_aci"):
        assert by[v]["DM_stat"] is None and by[v]["PICP"] is not None
    assert by["ets"]["DM_stat"] is not None
    assert by["cuad"]["MAPE"] == by["cuad_pooled"]["MAPE"] == by["constant_width"]["MAPE"]
    assert len(details["q_hat_by_lead"]) == H and details["beta"] > 0
    assert set(details["cost"]) == {"ridge", "lightgbm", "quantile"}
    assert all(c["n_predictions"] > 0 and c["fit_s"] > 0 for c in details["cost"].values())


def test_run_evaluation_generates_one_store_per_horizon(built, monkeypatch):
    from cuad.eval import runner

    _, _, store, meta = built
    calls = []

    def fake_generate(features, horizon, *, settings, save_dir):
        calls.append(horizon)
        return store, meta  # the panel is trained (once) inside generate_forecasts

    monkeypatch.setattr(runner, "generate_forecasts", fake_generate)
    payload = runner.run_evaluation(write_table=False)
    assert calls == [H]
    rows = payload["rows"]
    # every method is scored on the same hours: a row has a DM test against
    # CUAD unless it shares CUAD's point forecast
    assert all((r["DM_stat"] is None) == (r["method"] in store_eval.SAME_POINT) for r in rows)


def test_run_evaluation_from_store_never_trains(built, monkeypatch):
    from cuad.eval import baselines, forecast_store, runner

    def boom(*a, **k):
        raise AssertionError("from_store must not train or forecast")

    monkeypatch.setattr(baselines, "_train_panel_once", boom)
    monkeypatch.setattr(forecast_store, "_train_panel_once", boom)
    monkeypatch.setattr(runner, "generate_forecasts", boom)
    payload = runner.run_evaluation(write_table=True, from_store=True)
    assert {r["method"] for r in payload["rows"]} >= {"cuad", "cuad_pooled", "cuad_aci"}
    assert set(payload["cuad_details"]) == {str(H)}
    assert (get_settings().results_dir / "RESULTS.md").is_file()


def test_store_keeps_each_hour_temperature_for_the_report(built):
    features, _, store, _ = built
    assert "temp_c" in store.columns and store["temp_c"].notna().all()
    f = features.set_index(pd.to_datetime(features["timestamp"], utc=True))["temp_c"]
    looked_up = f.reindex(pd.to_datetime(store["timestamp"], utc=True)).to_numpy()
    assert np.allclose(store["temp_c"].to_numpy(), looked_up)


def test_store_records_whether_the_code_was_committed(built, monkeypatch):
    from cuad.eval import forecast_store

    _, _, _, meta = built
    assert {"git_commit", "git_dirty", "fold"} <= set(meta)
    assert meta["git_dirty"] in (True, False, None)
    assert meta["fold"] is None  # the main run

    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return type("Done", (), {"returncode": 0, "stdout": " M src/cuad/eval/report.py\n"})()

    monkeypatch.setattr(forecast_store.subprocess, "run", fake_run)
    assert forecast_store._git_dirty() is True
    assert calls[0][:4] == ["git", "status", "--porcelain", "--untracked-files=no"]
    assert (Path(calls[0][-1]) / "src" / "cuad").is_dir()  # the repository root
