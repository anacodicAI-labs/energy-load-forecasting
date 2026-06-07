from __future__ import annotations

from pathlib import Path

from cuad.config.settings import get_settings


def render_markdown_table(rows: list[dict]) -> str:
    if not rows:
        return "| Method | MAPE | RMSE | Coverage | Sharpness |\n|--------|------|------|----------|----------|\n"
    cols = ["method", "MAPE", "RMSE", "coverage_90", "sharpness"]
    header = "| " + " | ".join(c.replace("_90", "") for c in cols) + " |"
    sep = "|" + "|".join(["---"] * len(cols)) + "|"
    lines = [header, sep]
    for r in rows:
        lines.append(
            "| "
            + " | ".join(
                str(r.get(c, r.get(c.replace("coverage_90", "coverage"), ""))) for c in cols
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


def render_latex_table(rows: list[dict]) -> str:
    if not rows:
        return ""
    body = []
    for r in rows:
        body.append(
            f"{r.get('method', '')} & {r.get('MAPE', ''):.2f} & {r.get('RMSE', ''):.2f} & "
            f"{r.get('coverage_90', r.get('coverage', '')):.3f} & {r.get('sharpness', ''):.2f} \\\\"
        )
    return (
        "\\begin{tabular}{lrrrr}\n\\toprule\n"
        "Method & MAPE & RMSE & Coverage & Sharpness \\\\\n\\midrule\n"
        + "\n".join(body)
        + "\n\\bottomrule\n\\end{tabular}\n"
    )


def write_results(rows: list[dict], *, out_dir: Path | None = None) -> tuple[Path, Path]:
    s = get_settings()
    out_dir = out_dir or (s.project_root / "results")
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "RESULTS.md"
    tex_path = out_dir / "RESULTS.tex"
    md_path.write_text("# CUAD Benchmark Results\n\n" + render_markdown_table(rows), encoding="utf-8")
    tex_path.write_text(render_latex_table(rows), encoding="utf-8")
    return md_path, tex_path
