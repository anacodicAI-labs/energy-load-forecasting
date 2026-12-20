from __future__ import annotations

import cuad.eval.results as results_mod
from cuad.config.settings import Settings
from cuad.eval.results import render_latex_table, render_markdown_table, write_results

_ROW = {
    "method": "ets", "horizon": 24, "MAPE": 7.2, "MAPE_CI_lower": 6.9, "MAPE_CI_upper": 7.5,
    "RMSE": 1200.0, "DM_stat": 13.52, "DM_p_value": 0.0,
}


def test_tables_show_signed_dm_stat_and_no_cwc():
    md = render_markdown_table([_ROW])
    header, _, row = md.splitlines()[:3]
    assert "DM stat" in header and "CWC" not in header
    assert "| 13.52 | <0.001 |" in row
    tex = render_latex_table([_ROW])
    assert "DM stat" in tex and "CWC" not in tex
    assert "& 13.52 & <0.001" in tex


def test_a_fold_writes_its_tables_into_its_own_folder(tmp_path, monkeypatch):
    fold = Settings(project_root=tmp_path, fold="test2023")
    monkeypatch.setattr(results_mod, "get_settings", lambda: fold)
    md, tex = write_results([_ROW])
    assert md == tmp_path / "results" / "folds" / "test2023" / "RESULTS.md"
    assert tex.parent == md.parent and md.exists() and tex.exists()
    # The main run's tables are never overwritten by a fold.
    assert not (tmp_path / "results" / "RESULTS.md").exists()
    assert not (tmp_path / "results" / "RESULTS.tex").exists()
