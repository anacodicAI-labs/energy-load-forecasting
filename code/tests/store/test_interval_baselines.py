"""Phase 4 comparison intervals (paper Table 3) and the design ablation (Table 4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cuad.config.settings import get_settings
from cuad.eval import store_eval
from cuad.eval.runner import score_row
from cuad.uncertainty.conformal import conformal_quantile, fit_per_lead, resolve_beta

H3 = 3


def _fake_store(n_cal: int = 60, n_test: int = 20, *, band: float = 30.0, seed: int = 0, quantile: bool = True):
    """Exchangeable toy store: error grows with lead; quantile bands of fixed width."""
    rng = np.random.default_rng(seed)
    rows = []
    for split, n in (("calibration", n_cal), ("test", n_test)):
        for o in range(n):
            vol = float(rng.uniform(50, 150))
            for k in range(H3):
                y = 1000.0 + rng.normal(0, 40.0 * (k + 1))
                r = {
                    "split": split, "origin": o, "issued_at": pd.NaT, "lead": k + 1, "timestamp": pd.NaT,
                    "y_true": y, "vol24": vol,
                    "pred__a": 1000.0 + rng.normal(0, 20), "status__a": "", "ms__a": 1.0,
                    "pred__b": 1000.0 + rng.normal(0, 20), "status__b": "", "ms__b": 2.0,
                }
                if quantile:
                    r.update({
                        "pred__quantile": 1000.0, "status__quantile": "", "ms__quantile": 3.0,
                        "q0.05__quantile": 1000.0 - band, "q0.95__quantile": 1000.0 + band,
                    })
                rows.append(r)
    panel = ["a", "b"] + (["quantile"] if quantile else [])
    meta = {"horizon": H3, "panel": panel, "origins": {"spacing_h": 24}, "feature_cols": [], "baselines": [], "fit_seconds": {}}
    return pd.DataFrame(rows), meta


def _parts():
    store, meta = _fake_store()
    s = get_settings()
    cu = store_eval.cuad_intervals(store, meta, s)
    return store, meta, s, cu, store_eval.interval_baselines(store, meta, s, cu)


def test_raw_spread_is_the_uncalibrated_gaussian_band():
    _, _, s, cu, ex = _parts()
    tp, ts = np.asarray(cu["point"]), np.asarray(cu["spread"])
    assert ex["raw_spread"]["z"] == pytest.approx(1.6448536)
    assert np.allclose(ex["raw_spread"]["lo"], tp - 1.6448536 * ts)
    assert np.allclose(ex["raw_spread"]["hi"], tp + 1.6448536 * ts)


def test_constant_width_lead_is_per_lead_absolute_error_quantile():
    _, _, s, cu, ex = _parts()
    cp, _, cy = cu["_cal"]
    err = np.abs(np.asarray(cy) - np.asarray(cp)).reshape(-1, H3)
    q = [conformal_quantile(err[:, k], s.alpha) for k in range(H3)]
    assert ex["constant_width_lead"]["q_hat_by_lead"] == pytest.approx(q)
    half = np.tile(q, len(cu["point"]) // H3)
    assert np.allclose(ex["constant_width_lead"]["hi"], np.asarray(cu["point"]) + half)


def test_volatility_scaled_is_cuad_with_vol24_as_the_scale():
    _, _, s, cu, ex = _parts()
    cp, _, cy = cu["_cal"]
    beta_v = resolve_beta(s.spread_beta, cu["_cal_vol"])
    lc = fit_per_lead(cp, list(cu["_cal_vol"]), cy, H3, s.alpha, beta=beta_v)
    half = np.tile(lc.q_hat, len(cu["point"]) // H3) * (np.asarray(cu["_test_vol"]) + beta_v)
    assert ex["volatility_scaled"]["beta"] == pytest.approx(beta_v)
    assert np.allclose(ex["volatility_scaled"]["lo"], np.asarray(cu["point"]) - half)


def test_cqr_formula():
    store, meta, s, _, ex = _parts()
    cal = store[store["split"] == "calibration"].sort_values(["origin", "lead"])
    y = cal["y_true"].to_numpy().reshape(-1, H3)
    lo = cal["q0.05__quantile"].to_numpy().reshape(-1, H3)
    hi = cal["q0.95__quantile"].to_numpy().reshape(-1, H3)
    scores = np.maximum(lo - y, y - hi)
    q = [conformal_quantile(scores[:, k], s.alpha) for k in range(H3)]
    assert ex["cqr"]["q_hat_by_lead"] == pytest.approx(q)
    test = store[store["split"] == "test"].sort_values(["origin", "lead"])
    assert np.allclose(ex["cqr"]["lo"], test["q0.05__quantile"].to_numpy() - np.tile(q, len(test) // H3))
    assert ex["cqr"]["point"] == test["pred__quantile"].tolist()


def test_cqr_repairs_bands_that_are_far_too_narrow():
    # +-30 MW bands against errors of 40-120 MW std: raw coverage is poor;
    # CQR widens each lead to about 90 %.
    store, meta = _fake_store(n_cal=1500, n_test=1500, seed=1)
    s = get_settings()
    cu = store_eval.cuad_intervals(store, meta, s)
    ex = store_eval.interval_baselines(store, meta, s, cu)
    y = np.asarray(cu["y_true"])
    test = store[store["split"] == "test"].sort_values(["origin", "lead"])
    raw_hit = ((y >= test["q0.05__quantile"].to_numpy()) & (y <= test["q0.95__quantile"].to_numpy())).mean()
    hit = ((y >= np.asarray(ex["cqr"]["lo"])) & (y <= np.asarray(ex["cqr"]["hi"]))).reshape(-1, H3).mean(axis=0)
    assert raw_hit < 0.6
    assert np.all(np.abs(hit - 0.9) < 0.03)


def test_cqr_skipped_without_quantile_member():
    store, meta = _fake_store(quantile=False)
    raws, notes = store_eval.method_raws(store, meta, get_settings())
    assert "cqr" not in raws and "cqr" in notes["skipped"]


def test_same_point_rows_have_no_dm_and_others_do():
    store, meta = _fake_store()
    rows, details = store_eval.evaluate_store(store, meta, get_settings())
    by = {r["method"]: r for r in rows}
    for m in store_eval.SAME_POINT:
        assert by[m]["DM_stat"] is None, m
    assert by["cqr"]["DM_stat"] is not None
    assert by["a_alone"]["DM_stat"] is not None
    assert {"raw_spread", "constant_width_lead", "volatility_scaled", "cqr"} <= set(details["interval_baselines"])
    for m in ("cuad", "cqr", "raw_spread"):
        assert by[m]["Width_MW"] > 0 and by[m]["Pinball"] > 0


def test_score_row_pinball_and_width_hand_check():
    row = score_row("x", 1, {"y_true": [0.0], "point": [0.0], "lo": [-1.0], "hi": [1.0]}, n_predictors=0, alpha=0.1)
    assert row["Width_MW"] == 2.0
    assert row["Pinball"] == pytest.approx(0.05)  # 0.05 * 1 below, 0.05 * 1 above, averaged


def test_design_ablation_rows():
    store, meta = _fake_store()
    s = get_settings()
    res = store_eval.design_ablation(store, meta, s)
    rows = {r["Variant"]: r for r in res["results"]}
    assert list(rows) == [
        "Default", "Spread = interquartile range", "Spread = range",
        "Floor beta = 0", "Floor beta = 10th percentile", "Pooled factor over lead times",
    ]
    raws, _ = store_eval.method_raws(store, meta, s)
    y = raws["cuad"]["y_true"]
    from cuad.eval.metrics import picp

    assert rows["Default"]["PICP"] == pytest.approx(picp(y, raws["cuad"]["lo"], raws["cuad"]["hi"]))
    assert rows["Pooled factor over lead times"]["PICP"] == pytest.approx(
        picp(y, raws["cuad_pooled"]["lo"], raws["cuad_pooled"]["hi"])
    )
    assert rows["Floor beta = 0"]["beta"] == 0.0
    assert rows["Floor beta = 10th percentile"]["beta"] < rows["Default"]["beta"]
    assert rows["Spread = range"]["Width_MW"] != rows["Default"]["Width_MW"]


def test_new_rows_on_the_synthetic_store(built):
    _, _, store, meta = built
    rows, details = store_eval.evaluate_store(store, meta, get_settings())
    names = {r["method"] for r in rows}
    assert {"raw_spread", "constant_width_lead", "volatility_scaled", "cqr"} <= names
    assert details["rows_skipped"] == {}
