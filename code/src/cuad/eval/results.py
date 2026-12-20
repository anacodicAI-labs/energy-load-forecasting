from __future__ import annotations

from pathlib import Path

from cuad.config.settings import get_settings


DM_NOTE = (
    "DM stat: Diebold-Mariano test of CUAD against that row's method (MAE loss, "
    "HLN-corrected, at the row's horizon). Positive means CUAD's errors are larger, "
    "negative means CUAD is more accurate. Rows that only change the interval around CUAD's own "
    "point forecast (cuad, cuad_pooled, cuad_aci, constant_width, constant_width_lead, raw_spread, "
    "volatility_scaled) have no DM test."
)


def render_markdown_table(rows: list[dict]) -> str:
    if not rows:
        return "| Method | Horizon | MAPE | MAPE_CI_lower | MAPE_CI_upper | RMSE | R2 | Adj_R2 | PICP | PICP_CI_lower | PICP_CI_upper | PINAW | Winkler | Energy Score | DM stat | DM p-val |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    cols = ["method", "horizon", "MAPE", "MAPE_CI_lower", "MAPE_CI_upper", "RMSE", "R2", "Adj_R2", "PICP", "PICP_CI_lower", "PICP_CI_upper", "PINAW", "Winkler", "Energy_Score", "DM_stat", "DM_p_value"]
    header = "| " + " | ".join(c.replace("_", " ") for c in cols) + " |"
    sep = "|" + "|".join(["---"] * len(cols)) + "|"
    lines = [header, sep]
    for r in rows:
        vals = []
        for c in cols:
            val = r.get(c)
            if val is None:
                vals.append("-")
            elif isinstance(val, float):
                if c in ["MAPE", "RMSE", "Winkler", "Energy_Score", "DM_stat"]:
                    vals.append(f"{val:.2f}")
                elif c == "DM_p_value":
                    vals.append("<0.001" if val < 0.001 else f"{val:.3f}")
                else:
                    vals.append(f"{val:.3f}")
            else:
                vals.append(str(val))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def render_latex_table(rows: list[dict]) -> str:
    if not rows:
        return ""
    body = []
    for r in rows:
        dm_val = r.get("DM_p_value")
        dm_str = f"{dm_val:.3f}" if dm_val is not None else "-"
        if dm_val is not None and dm_val < 0.001:
            dm_str = "<0.001"
            
        picp_val = r.get("PICP")
        picp_str = f"{picp_val:.3f}" if picp_val is not None else "-"
        
        pinaw_val = r.get("PINAW")
        pinaw_str = f"{pinaw_val:.3f}" if pinaw_val is not None else "-"
        
        dm_stat_val = r.get("DM_stat")
        dm_stat_str = f"{dm_stat_val:.2f}" if dm_stat_val is not None else "-"
        
        winkler_val = r.get("Winkler")
        winkler_str = f"{winkler_val:.2f}" if winkler_val is not None else "-"
        
        es_val = r.get("Energy_Score")
        es_str = f"{es_val:.2f}" if es_val is not None else "-"

        picp_lower_val = r.get("PICP_CI_lower")
        picp_lower_str = (f"{picp_lower_val:.3f}" if picp_lower_val is not None else "-")

        picp_upper_val = r.get("PICP_CI_upper")
        picp_upper_str = (f"{picp_upper_val:.3f}" if picp_upper_val is not None else "-")

        r2_val = r.get("R2")
        r2_str = f"{r2_val:.3f}" if r2_val is not None else "-"

        adj_r2_val = r.get("Adj_R2")
        adj_r2_str = f"{adj_r2_val:.3f}" if adj_r2_val is not None else "-"

        body.append(
            f"{r.get('method', '')} & {r.get('horizon', 24)} & {r.get('MAPE', 0.0):.2f} & {r.get('MAPE_CI_lower', 0.0):.2f} & {r.get('MAPE_CI_upper', 0.0):.2f} & {r.get('RMSE', 0.0):.2f} & "
            f"{r2_str} & {adj_r2_str} & "
            f"{picp_str} & {picp_lower_str} & {picp_upper_str} & {pinaw_str} & {winkler_str} & {es_str} & {dm_stat_str} & {dm_str} \\\\"
        )
    return (
        "\\begin{tabular}{llrrrrrrrrrrrrrr}\n\\toprule\n"
        "Method & Horizon & MAPE & MAPE CI lower & MAPE CI upper & RMSE & $R^2$ & Adj. $R^2$ & PICP & PICP CI lower & PICP CI upper & PINAW & Winkler & Energy Score & DM stat & DM p-val \\\\\n\\midrule\n"
        + "\n".join(body)
        + "\n\\bottomrule\n\\end{tabular}\n"
    )


def write_results(rows: list[dict], *, out_dir: Path | None = None) -> tuple[Path, Path]:
    s = get_settings()
    out_dir = out_dir or s.results_dir  # a fold writes into results/folds/<name>/
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "RESULTS.md"
    tex_path = out_dir / "RESULTS.tex"
    md_path.write_text("# CUAD Benchmark Results\n\n" + DM_NOTE + "\n\n" + render_markdown_table(rows), encoding="utf-8")
    tex_path.write_text(render_latex_table(rows), encoding="utf-8")
    return md_path, tex_path
