"""Phase 5: paper CSVs, figures and LaTeX numbers from the synthetic forecast store."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cuad.config.settings import get_settings
from cuad.eval import report, store_eval
from cuad.eval.metrics import hourly_scores

from .conftest import H

ROOT = Path(__file__).resolve().parents[2]


def _check_numbers():
    spec = importlib.util.spec_from_file_location("check_numbers", ROOT / "scripts" / "check_numbers.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def reported(built, store_root, tmp_path_factory):
    """write_report on the shared store, once per module, into its own directory."""
    from .conftest import _env

    _, _, store, meta = built
    out = tmp_path_factory.mktemp("report")
    with pytest.MonkeyPatch.context() as mp:
        _env(mp, store_root)
        written = report.write_report(store, meta, get_settings(), out)
    get_settings.cache_clear()
    return out, written


def test_every_paper_file_is_written(reported):
    out, written = reported
    expected = {
        "benchmark_main", "coverage_by_horizon", "spread_vs_error", "spread_error_correlation",
        "coverage_by_regime", "coverage_rolling", "panel_test_week", "ablation_design",
        "ablation_agents", "ablation_conformal", "cost_latency", "headline", "report_meta",
    }
    assert expected <= set(written)
    assert all(p.is_file() for p in written.values())


def test_benchmark_csv_is_evaluate_store(built, reported):
    _, _, store, meta = built
    out, _ = reported
    rows, _ = store_eval.evaluate_store(store, meta, get_settings())
    bench = pd.read_csv(out / "benchmark_main.csv").set_index("method")
    for r in rows:
        for k in ("MAPE", "RMSE", "PICP", "Winkler", "Winkler_CI_lower", "MAPE_CI_upper"):
            if r.get(k) is not None:
                assert bench.loc[r["method"], k] == pytest.approx(r[k]), (r["method"], k)
    # calibration MAPE only on member rows, and it picks the headline's best member
    head = json.loads((out / "headline.json").read_text())
    cal = bench["calibration_MAPE"].dropna()
    assert set(cal.index) == {f"{m}_alone" for m in meta["panel"]}
    assert cal.idxmin() == f"{head['best_single_member']['member']}_alone"


def test_regime_counts_partition_the_test_hours(reported):
    out, _ = reported
    reg = pd.read_csv(out / "coverage_by_regime.csv")
    cu = reg[reg["method"] == "cuad"].set_index("regime")["n"]
    assert cu["normal"] + cu["holiday"] + cu["heatwave"] + cu["cold_snap"] == cu["all"]
    assert cu["holiday"] + cu["heatwave"] + cu["cold_snap"] == cu["stress"]


def test_regimes_join_from_features_for_old_stores(built):
    _, _, store, meta = built
    s = get_settings()
    with_col = report.test_context(store, meta, s)["regime"]
    without = report.test_context(store.drop(columns=["regime"]), meta, s)["regime"]
    assert list(with_col) == list(without)


def test_coverage_by_lead_and_q_hat(built, reported):
    _, _, store, meta = built
    out, _ = reported
    byh = pd.read_csv(out / "coverage_by_horizon.csv")
    cu = store_eval.cuad_intervals(store, meta, get_settings())
    lead = byh[byh["method"] == "cuad"].sort_values("h")
    assert list(lead["h"]) == list(range(1, H + 1))
    assert lead["q_hat"].tolist() == pytest.approx(cu["q_hat_by_lead"])
    y, lo, hi = (np.asarray(cu[k]).reshape(-1, H) for k in ("y_true", "lo", "hi"))
    assert lead["picp"].tolist() == pytest.approx(((y >= lo) & (y <= hi)).mean(axis=0).tolist())


def test_test_week_is_the_most_heatwave_week(built, reported):
    _, _, store, _ = built
    out, _ = reported
    week = pd.read_csv(out / "panel_test_week.csv")
    test = store_eval._split(store, "test")
    heat = (test["regime"] == "heatwave").to_numpy().reshape(-1, H).sum(axis=1)
    w = min(report.WEEK_ORIGINS, len(heat))
    best = np.convolve(heat, np.ones(w, dtype=int), mode="valid").max()
    assert (week["regime"] == "heatwave").sum() == best
    assert len(week) == w * H
    assert {"lo_cuad", "hi_cuad", "lo_const", "hi_const", "pred_ridge", "inside_cuad_only"} <= set(week.columns)


def test_leave_one_out_deltas_match_agent_ablation(built, reported):
    _, _, store, meta = built
    out, _ = reported
    loo = pd.read_csv(out / "ablation_agents.csv").set_index("removed")
    abl = {r["Variant"]: r for r in store_eval.agent_ablation(store, meta, get_settings())["results"]}
    for m in meta["panel"]:
        expected = abl[f"w/o {m}"]["Winkler"] - abl["Full Panel"]["Winkler"]
        assert loo.loc[m, "d_winkler"] == pytest.approx(expected)
        assert loo.loc[m, "d_winkler_lo"] <= loo.loc[m, "d_winkler"] <= loo.loc[m, "d_winkler_hi"]


def test_headline_reduction_is_paired_and_consistent(reported):
    out, _ = reported
    head = json.loads((out / "headline.json").read_text())
    bench = pd.read_csv(out / "benchmark_main.csv").set_index("method")
    red = head["winkler_reduction_vs_constant_width_lead_pct"]
    expected = 100 * (1 - bench.loc["cuad", "Winkler"] / bench.loc["constant_width_lead", "Winkler"])
    assert red["value"] == pytest.approx(expected)
    assert red["lo"] <= red["value"] <= red["hi"]


def test_spread_deciles_and_correlation(built, reported):
    _, _, store, meta = built
    out, _ = reported
    dec = pd.read_csv(out / "spread_vs_error.csv")
    assert dec["n"].sum() == meta["origins"]["n_test"] * H
    assert (dec["mae_lo"] <= dec["mae"]).all() and (dec["mae"] <= dec["mae_hi"]).all()
    corr = pd.read_csv(out / "spread_error_correlation.csv").set_index("measure")
    cu = store_eval.cuad_intervals(store, meta, get_settings())
    from scipy.stats import spearmanr

    err = np.abs(np.asarray(cu["y_true"]) - np.asarray(cu["point"]))
    assert corr.loc["spearman_all", "rho"] == pytest.approx(spearmanr(cu["spread"], err).statistic)
    per_lead = [spearmanr(np.asarray(cu["spread"]).reshape(-1, H)[:, k], err.reshape(-1, H)[:, k]).statistic
                for k in range(H)]
    assert corr.loc["spearman_within_lead", "rho"] == pytest.approx(np.nanmean(per_lead))


def test_check_numbers_passes_and_writes_latex(reported, tmp_path):
    out, _ = reported
    mod = _check_numbers()
    assert mod.main(["--results", str(out), "--out", str(tmp_path)]) == 0
    tex = (tmp_path / "numbers.tex").read_text()
    assert "\\newcommand{\\CuadCov}" in tex and "\\newcommand{\\WinklerRedBase}" in tex
    for t in ("table2", "table3", "table4", "table5"):
        body = (tmp_path / f"{t}.tex").read_text()
        assert body.strip() and all(line.endswith("\\\\") for line in body.strip().splitlines())
    prov = pd.read_csv(tmp_path / "provenance.csv")
    assert {"macro", "value", "file", "selector"} == set(prov.columns) and prov["macro"].is_unique


def test_check_numbers_catches_a_changed_number(reported, tmp_path):
    out, _ = reported
    work = tmp_path / "results"
    work.mkdir()
    for f in out.iterdir():
        if f.is_file():
            (work / f.name).write_bytes(f.read_bytes())
    bench = pd.read_csv(work / "benchmark_main.csv")
    bench.loc[bench["method"] == "cuad", "Winkler"] *= 0.9
    bench.to_csv(work / "benchmark_main.csv", index=False)
    assert _check_numbers().main(["--results", str(work)]) == 1


@pytest.mark.skipif(importlib.util.find_spec("matplotlib") is None, reason="matplotlib not installed")
def test_figures_are_drawn_from_the_csvs(reported, tmp_path):
    from cuad.eval.figures import make_figures

    out, _ = reported
    files = make_figures(out, tmp_path)
    names = {p.stem for p in files}
    assert {"fig1_test_week", "fig6_coverage_by_lead", "fig7_spread_vs_error", "fig8_coverage_by_regime",
            "fig9_rolling_coverage", "fig10_leave_one_out"} == names
    assert all(p.stat().st_size > 1000 for p in files)


def test_cli_report_runs_from_the_store_only(built, monkeypatch):
    from cuad import cli
    from cuad.eval import baselines, forecast_store

    def boom(*a, **k):
        raise AssertionError("report must not train")

    monkeypatch.setattr(baselines, "_train_panel_once", boom)
    monkeypatch.setattr(forecast_store, "_train_panel_once", boom)
    assert cli.main(["report", "--horizon", str(H), "--no-figures"]) == 0
    res = get_settings().results_dir
    assert (res / "benchmark_main.csv").is_file() and (res / "paper" / "numbers.tex").is_file()


def test_hourly_winkler_is_what_the_rows_average(built):
    _, _, store, meta = built
    raws, _ = store_eval.method_raws(store, meta, get_settings())
    r = raws["cuad"]
    sc = hourly_scores(r["y_true"], r["point"], r["lo"], r["hi"], alpha=get_settings().alpha)
    rows, _ = store_eval.evaluate_store(store, meta, get_settings())
    assert sc["winkler"].mean() == pytest.approx(next(x for x in rows if x["method"] == "cuad")["Winkler"])
