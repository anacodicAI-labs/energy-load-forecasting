from __future__ import annotations

from cuad.eval.results import render_latex_table, render_markdown_table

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
