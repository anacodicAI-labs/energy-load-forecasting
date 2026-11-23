"""Cost-per-forecast table from existing run artifacts (Phase 2, Task 6).

Read-only. Reads each agent's output from runs/<run_id>/r2_panel.json and joins
it to accuracy the eval already wrote.

"Cost" means latency_ms for now. cost_usd is not usable (0.0 or None for local
models), so latency is the stand-in until the team picks a real proxy. Change it
in agent_cost().
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from cuad.config.settings import get_settings
from cuad.orchestration.artifact_layout import artifact_path


# ---------------------------------------------------------------------------
# Cost proxy (the one place to change)
# ---------------------------------------------------------------------------

def agent_cost(agent_output: dict) -> float:
    """Cost of one agent, its latency_ms for now. The only place that sets it."""
    return float(agent_output.get("latency_ms") or 0.0)


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def _fallback_reason(meta: dict) -> str:
    """Why an output is not a real forecast ("error", "stub", "fallback"), or "".

    Same rule the panel uses to exclude a member (aggregate.degraded_reason). A
    fallback still has a latency, but that is not the model's real cost, so we
    flag it instead of counting it.
    """
    if meta.get("error"):
        return "error"
    if meta.get("stub"):
        return "stub"
    if meta.get("fallback"):
        return "fallback"
    return ""


def load_panel_costs(run_id: str, runs_dir: Path | str | None = None) -> pd.DataFrame:
    """One row per agent from a run's r2_panel.json.

    Columns: agent, latency_ms, cost_usd, is_fallback, fallback_reason. Fallback
    rows are flagged, not dropped, so the table stays auditable.
    """
    base = Path(runs_dir) if runs_dir is not None else get_settings().runs_path
    path = artifact_path(base, run_id, "r2_panel")
    panel = json.loads(Path(path).read_text(encoding="utf-8"))

    rows: list[dict] = []
    for agent in panel:
        reason = _fallback_reason(agent.get("meta") or {})
        rows.append(
            {
                "agent": agent.get("agent"),
                "latency_ms": agent_cost(agent),
                "cost_usd": agent.get("cost_usd"),
                "is_fallback": bool(reason),
                "fallback_reason": reason,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Accuracy join
# ---------------------------------------------------------------------------

def _load_accuracy(metrics_path: Path, *, horizon: int | None = None) -> dict[str, dict]:
    """Read {name: {MAPE, RMSE}} from an eval metrics file, or {} if it is missing.

    Rows are keyed by method. With a horizon set, only that horizon is used;
    otherwise the first row per name wins.
    """
    if not metrics_path.is_file():
        return {}
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    out: dict[str, dict] = {}
    for row in payload.get("rows", []):
        name = row.get("method")
        if not name or name in out:
            continue
        if horizon is not None and row.get("horizon") != horizon:
            continue
        out[name] = {"MAPE": row.get("MAPE"), "RMSE": row.get("RMSE")}
    return out


def build_cost_accuracy_table(
    run_id: str,
    *,
    runs_dir: Path | str | None = None,
    metrics_path: Path | str | None = None,
    horizon: int | None = None,
) -> pd.DataFrame:
    """One row per non-fallback agent: its cost plus accuracy.

    Cost comes from r2_panel.json. Accuracy is read from the eval output, never
    recomputed. The eval scores whole methods, not single panel agents, so the
    agents have no accuracy row yet and MAPE/RMSE come back empty. The join is by
    agent name and fills in once per-agent scores exist.
    """
    s = get_settings()
    costs = load_panel_costs(run_id, runs_dir)
    costs = costs.loc[~costs["is_fallback"]].reset_index(drop=True)

    mpath = Path(metrics_path) if metrics_path is not None else s.results_dir / "cuad_metrics.json"
    acc = _load_accuracy(mpath, horizon=horizon)
    agents = list(costs["agent"])
    costs["MAPE"] = [acc.get(n, {}).get("MAPE") for n in agents]
    costs["RMSE"] = [acc.get(n, {}).get("RMSE") for n in agents]
    return costs


# ---------------------------------------------------------------------------
# Output (mirrors eval/results.write_results)
# ---------------------------------------------------------------------------

def _render_markdown(df: pd.DataFrame) -> str:
    """Render a DataFrame as a markdown table by hand (tabulate is not installed)."""
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "|" + "|".join(["---"] * len(cols)) + "|"
    lines = [header, sep]
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if v is None or (isinstance(v, float) and pd.isna(v)):
                vals.append("-")
            elif isinstance(v, float):
                vals.append(f"{v:.3f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def write_cost_table(df: pd.DataFrame, *, out_dir: Path | None = None) -> tuple[Path, Path]:
    """Write cost_table.md and cost_table.csv to the results dir."""
    out_dir = out_dir or get_settings().results_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "cost_table.md"
    csv_path = out_dir / "cost_table.csv"
    md_path.write_text("# CUAD Cost Table\n\n" + _render_markdown(df), encoding="utf-8")
    df.to_csv(csv_path, index=False)
    return md_path, csv_path
