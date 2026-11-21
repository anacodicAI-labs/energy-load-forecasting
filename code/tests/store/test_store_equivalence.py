"""The store-based benchmark reproduces the per-method path exactly."""

from __future__ import annotations

import numpy as np
import pytest

from cuad.config.settings import get_settings
from cuad.eval import store_eval

from .conftest import H


def _same(a, b):
    assert len(a) == len(b)
    assert np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), rtol=1e-9, atol=1e-6)


def test_cuad_and_its_intervals_match_cuad_interval(built):
    from cuad.eval.baselines import run_baseline

    features, panel, store, meta = built
    old = run_baseline("cuad", features, H, trained_panel=panel)
    new = store_eval.cuad_intervals(store, meta, get_settings())

    _same(old["y_true"], new["y_true"])
    _same(old["point"], new["point"])
    _same(old["spread"], new["spread"])
    for key in ("lo", "hi", "pooled_lo", "pooled_hi", "aci_lo", "aci_hi"):
        _same(old[key], new[key])
    assert old["beta"] == pytest.approx(new["beta"])
    _same(old["q_hat_by_lead"], new["q_hat_by_lead"])


def test_constant_width_and_single_member_rows_match(built):
    from cuad.eval.baselines import run_baseline

    features, panel, store, meta = built
    raws, _ = store_eval.method_raws(store, meta, get_settings())

    cw = run_baseline("constant_width", features, H, trained_panel=panel)
    _same(cw["lo"], raws["constant_width"]["lo"])
    _same(cw["hi"], raws["constant_width"]["hi"])

    # a member alone == that model fitted and run on its own
    _same(run_baseline("lightgbm_only", features, H)["point"], raws["lightgbm_alone"]["point"])
    q = run_baseline("quantile", features, H)
    _same(q["point"], raws["quantile_alone"]["point"])
    _same(q["lo"], raws["quantile_alone"]["lo"])
    _same(q["hi"], raws["quantile_alone"]["hi"])


@pytest.mark.parametrize("method", ["seasonal_naive", "ets"])
def test_external_baselines_match(built, method):
    from cuad.eval.baselines import run_baseline

    features, _, store, meta = built
    raws, _ = store_eval.method_raws(store, meta, get_settings())
    old = run_baseline(method, features, H)
    _same(old["y_true"], raws[method]["y_true"])
    _same(old["point"], raws[method]["point"])


def test_ablations_match_the_retraining_versions(built):
    from cuad.eval.ablation import run_agent_ablation, run_conformal_ablation

    features, _, store, meta = built
    s = get_settings()
    new_agent = store_eval.agent_ablation(store, meta, s)
    old_agent = run_agent_ablation(features, horizon=H)
    assert [r["Variant"] for r in new_agent["results"]] == [r["Variant"] for r in old_agent["results"]]
    for a, b in zip(new_agent["results"], old_agent["results"]):
        for k in ("MAPE", "PICP", "PINAW", "Winkler"):
            assert a[k] == pytest.approx(b[k]), (a["Variant"], k)

    new_conf = store_eval.conformal_ablation(store, meta, s)
    old_conf = run_conformal_ablation(features, horizon=H)
    assert [r["Mode"] for r in new_conf["results"]] == [r["Mode"] for r in old_conf["results"]]
    for a, b in zip(new_conf["results"], old_conf["results"]):
        for k in ("PICP", "PINAW", "Winkler"):
            assert a[k] == pytest.approx(b[k]), (a["Mode"], k)
