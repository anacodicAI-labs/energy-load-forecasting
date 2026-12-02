"""Paper figures, drawn only from the result CSVs that ``eval.report`` writes.

Reading the committed CSVs (never the forecast store) means anyone can redraw
every figure from the released files. Each figure is saved as PDF (fonts
embedded) and PNG under ``results/figures/``; a figure whose CSV is missing is
skipped.

Colors follow the method, never its rank: each interval method keeps one
categorical slot (a palette validated for colour-vision deficiency) and one
marker shape in every figure, so the figures also read in greyscale.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"
MEMBER_GREY = "#9a9893"

# method -> (color, marker); fixed for every figure
METHOD_STYLE: dict[str, tuple[str, str]] = {
    "cuad": ("#2a78d6", "o"),
    "constant_width_lead": ("#eb6834", "s"),
    "cqr": ("#1baf7a", "^"),
    "volatility_scaled": ("#eda100", "D"),
    "cuad_pooled": ("#e87ba4", "v"),
    "cuad_aci": ("#008300", "P"),
    "raw_spread": ("#6250d6", "X"),
    "constant_width": ("#e34948", "*"),
}
REGIME_SHADE = {"heatwave": ("#e34948", "Heatwave"), "cold_snap": ("#6250d6", "Cold snap"), "holiday": (INK2, "Holiday")}
REGIME_NAMES = {"normal": "Normal", "holiday": "Holiday", "heatwave": "Heatwave", "cold_snap": "Cold snap", "stress": "All stress"}

FULL_W, HALF_W = 6.9, 3.4  # inches: MDPI full text width / one column

# Fig 6 and Fig 8 show these, in this order. The uncalibrated raw spread is
# left out of Fig 6: its coverage is far below the others and would flatten the
# axis around 90 %, where the pooled-vs-per-lead difference lives (it is in Table 3).
FIG6_METHODS = ("volatility_scaled", "constant_width_lead", "cqr", "cuad_pooled", "cuad", "cuad_aci")
FIG8_METHODS = ("cuad", "cuad_aci", "constant_width_lead", "cqr", "volatility_scaled")
FIG8_REGIMES = ("normal", "holiday", "heatwave", "cold_snap")
# Fig 11: CUAD against the two per-lead baselines that do not use disagreement,
# and CQR. The pooled constant width and ACI are in the CSV, not the figure.
FIG11_METHODS = ("cuad", "constant_width_lead", "volatility_scaled", "cqr")


def _rc() -> dict:
    return {
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "grid.linestyle": "-",
        "axes.axisbelow": True, "legend.frameon": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,  # embed TrueType: journals reject Type 3
        "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    }


def _figure(w: float, h: float, ncols: int = 1):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(w, h), layout="constrained")
    axes = fig.subplots(1, ncols)
    return fig, np.atleast_1d(axes)


def _save(fig, out: Path, name: str) -> list[Path]:
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    FigureCanvasAgg(fig)
    paths = [out / f"{name}.pdf", out / f"{name}.png"]
    fig.savefig(paths[0])
    fig.savefig(paths[1], dpi=300)
    return paths


def _target(ax, y: float = 0.9, text: str = "90% target") -> None:
    """The nominal level as a reference line; named in the legend, not on the plot."""
    ax.axhline(y, color=INK2, lw=0.8, zorder=1, label=text)


def _label(df: pd.DataFrame, method: str) -> str:
    if "label" not in df.columns:
        return method
    sub = df.loc[df["method"] == method, "label"]
    return str(sub.iloc[0]) if len(sub) else method


# --- figures -------------------------------------------------------------------


def fig1_test_week(res: Path, out: Path) -> list[Path]:
    from matplotlib.dates import DateFormatter, DayLocator
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    df = pd.read_csv(res / "panel_test_week.csv")
    t = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert("US/Eastern").dt.tz_localize(None)
    gw = 1e-3
    fig, (ax,) = _figure(FULL_W, 2.8)
    cw_col, _ = METHOD_STYLE["constant_width_lead"]
    cu_col, _ = METHOD_STYLE["cuad"]
    ax.fill_between(t, df["lo_const"] * gw, df["hi_const"] * gw, color=cw_col, alpha=0.18, lw=0)
    ax.fill_between(t, df["lo_cuad"] * gw, df["hi_cuad"] * gw, color=cu_col, alpha=0.25, lw=0)
    for c in [c for c in df.columns if c.startswith("pred_")]:
        ax.plot(t, df[c] * gw, color=MEMBER_GREY, lw=0.5, alpha=0.9)
    ax.plot(t, df["point"] * gw, color=cu_col, lw=1.0)
    ax.plot(t, df["y_true"] * gw, color=INK, lw=1.3)
    hit = df["inside_cuad_only"].astype(bool)
    if hit.any():
        ax.plot(t[hit], df.loc[hit, "y_true"] * gw, ls="none", marker="o", ms=5, mfc="white", mec=INK, mew=1.0, zorder=5)
    ax.set_ylabel("Load (GW)")
    ax.xaxis.set_major_locator(DayLocator())
    ax.xaxis.set_major_formatter(DateFormatter("%a %d %b"))
    ax.margins(x=0)
    handles = [
        Line2D([], [], color=INK, lw=1.3, label="Actual load"),
        Line2D([], [], color=cu_col, lw=1.0, label="Panel mean (CUAD point)"),
        Line2D([], [], color=MEMBER_GREY, lw=0.6, label="Panel members"),
        Patch(color=cu_col, alpha=0.25, lw=0, label="CUAD 90% interval"),
        Patch(color=cw_col, alpha=0.18, lw=0, label="Constant-width 90% interval"),
    ]
    if hit.any():
        handles.append(Line2D([], [], ls="none", marker="o", ms=5, mfc="white", mec=INK,
                              label="Outside constant-width, inside CUAD"))
    fig.legend(handles=handles, loc="outside lower center", ncols=3)
    return _save(fig, out, "fig1_test_week")


def fig6_coverage_by_lead(res: Path, out: Path) -> list[Path]:
    df = pd.read_csv(res / "coverage_by_horizon.csv")
    fig, (a1, a2) = _figure(FULL_W, 2.9, ncols=2)
    for m in FIG6_METHODS:
        d = df[df["method"] == m].sort_values("h")
        if d.empty:
            continue
        color, marker = METHOD_STYLE[m]
        kw = dict(color=color, marker=marker, ms=3.5, lw=1.2, mec="white", mew=0.4, label=_label(df, m))
        a1.plot(d["h"], d["picp"], **kw)
        a2.plot(d["h"], d["mean_width"], **kw)
    _target(a1)
    a1.set_xlabel("Lead time (h)")
    a1.set_ylabel("Coverage")
    a2.set_xlabel("Lead time (h)")
    a2.set_ylabel("Mean width (MW)")
    for a in (a1, a2):
        a.set_xlim(0.5, df["h"].max() + 0.5)
    handles, labels = a1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4)
    return _save(fig, out, "fig6_coverage_by_lead")


def fig7_spread_vs_error(res: Path, out: Path) -> list[Path]:
    df = pd.read_csv(res / "spread_vs_error.csv").sort_values("spread_bin")
    corr_path = res / "spread_error_correlation.csv"
    fig, (a1, a2) = _figure(FULL_W, 2.7, ncols=2)
    x = df["spread_bin"].to_numpy()
    color, marker = METHOD_STYLE["cuad"]
    a1.errorbar(x, df["mae"], yerr=[df["mae"] - df["mae_lo"], df["mae_hi"] - df["mae"]],
                color=color, marker=marker, ms=4, lw=1.2, elinewidth=0.8, capsize=2, mec="white", mew=0.4)
    a1.set_ylabel("Mean absolute error (MW)")
    if corr_path.is_file():
        corr = pd.read_csv(corr_path).set_index("measure")
        if "spearman_within_lead" in corr.index:
            r = corr.loc["spearman_within_lead"]
            a1.set_title(f"Spearman $\\rho$ within lead = {r['rho']:.2f} [{r['ci_lo']:.2f}, {r['ci_hi']:.2f}]",
                         loc="left", color=INK)
    for m in ("cuad", "constant_width_lead"):
        col = f"picp_{m}"
        if col not in df.columns:
            continue
        c, mk = METHOD_STYLE[m]
        a2.errorbar(x, df[col], yerr=[df[col] - df[f"{col}_lo"], df[f"{col}_hi"] - df[col]],
                    color=c, marker=mk, ms=4, lw=1.2, elinewidth=0.8, capsize=2, mec="white", mew=0.4,
                    label="CUAD" if m == "cuad" else "Constant-width (per lead)")
    _target(a2)
    a2.set_ylabel("Coverage")
    a2.set_title("Coverage of the 90% interval", loc="left", color=INK)
    handles, labels = a2.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3)
    ticks = [f"{v:.0f}" for v in df["spread_mid"]]
    for a in (a1, a2):
        a.set_xticks(x, ticks, rotation=45)
        a.set_xlabel("Panel spread decile, median spread (MW)")
    return _save(fig, out, "fig7_spread_vs_error")


def fig8_coverage_by_regime(res: Path, out: Path) -> list[Path]:
    df = pd.read_csv(res / "coverage_by_regime.csv")
    regimes = [r for r in FIG8_REGIMES if ((df["regime"] == r) & (df["n"] > 0)).any()]
    methods = [m for m in FIG8_METHODS if (df["method"] == m).any()]
    fig, (ax,) = _figure(FULL_W, 2.9)
    width = 0.8 / max(1, len(methods))
    for j, m in enumerate(methods):
        d = df[(df["method"] == m)].set_index("regime").reindex(regimes)
        xs = np.arange(len(regimes)) - 0.4 + width * (j + 0.5)
        c, mk = METHOD_STYLE[m]
        ax.errorbar(xs, d["picp"], yerr=[d["picp"] - d["picp_lo"], d["picp_hi"] - d["picp"]],
                    ls="none", color=c, marker=mk, ms=5, elinewidth=1.0, capsize=2, mec="white", mew=0.5,
                    label=_label(df, m))
    n = df[df["method"] == methods[0]].set_index("regime")["n"]
    ax.set_xticks(np.arange(len(regimes)), [f"{REGIME_NAMES[r]}\nn = {int(n[r])} h" for r in regimes])
    ax.grid(axis="x", visible=False)
    _target(ax)
    ax.set_ylabel("Coverage")
    fig.legend(loc="outside lower center", ncols=3)
    return _save(fig, out, "fig8_coverage_by_regime")


def fig9_rolling_coverage(res: Path, out: Path) -> list[Path]:
    from matplotlib.dates import DateFormatter, MonthLocator
    from matplotlib.patches import Patch

    df = pd.read_csv(res / "coverage_rolling.csv")
    df["date"] = pd.to_datetime(df["date"])
    fig, (ax,) = _figure(FULL_W, 2.6)
    days = df[df["method"] == "cuad"].set_index("date")["regime_of_day"]
    shaded = set()
    for d, r in days.items():
        if r in REGIME_SHADE:
            ax.axvspan(d, d + pd.Timedelta(days=1), color=REGIME_SHADE[r][0], alpha=0.12, lw=0, zorder=0)
            shaded.add(r)
    for m in ("cuad", "cuad_aci"):
        d = df[df["method"] == m].dropna(subset=["picp_30d"])
        if d.empty:
            continue
        c, _ = METHOD_STYLE[m]
        ax.plot(d["date"], d["picp_30d"], color=c, lw=1.3, label=_label(df, m))
    _target(ax)
    ax.set_ylabel("Coverage, trailing 30 days")
    ax.xaxis.set_major_locator(MonthLocator())
    ax.xaxis.set_major_formatter(DateFormatter("%b"))
    ax.margins(x=0)
    handles, labels = ax.get_legend_handles_labels()
    for r in REGIME_SHADE:
        if r in shaded:
            handles.append(Patch(color=REGIME_SHADE[r][0], alpha=0.12, lw=0))
            labels.append(REGIME_SHADE[r][1])
    fig.legend(handles, labels, loc="outside lower center", ncols=5)
    return _save(fig, out, "fig9_rolling_coverage")


def fig10_leave_one_out(res: Path, out: Path) -> list[Path]:
    df = pd.read_csv(res / "ablation_agents.csv")
    if "d_winkler" not in df.columns:
        return []
    df = df.dropna(subset=["d_winkler"]).sort_values("d_winkler")
    helps, hurts = METHOD_STYLE["cuad"][0], METHOD_STYLE["constant_width"][0]
    colors = [helps if v > 0 else hurts for v in df["d_winkler"]]
    names = [
        f"{lab} ({ms:.0f} ms)" if pd.notna(ms) else str(lab)
        for lab, ms in zip(df["label"], df.get("latency_ms", pd.Series([np.nan] * len(df))))
    ]
    fig, (a1, a2) = _figure(FULL_W, 0.4 + 0.28 * len(df) + 0.6, ncols=2)
    y = np.arange(len(df))
    for ax, key, unit in ((a1, "winkler", "Change in Winkler score (MW)"), (a2, "picp", "Change in coverage (pp)")):
        v = df[f"d_{key}"].to_numpy()
        ax.barh(y, v, color=colors, height=0.6)
        ax.errorbar(v, y, xerr=[v - df[f"d_{key}_lo"], df[f"d_{key}_hi"] - v], ls="none", color=INK, elinewidth=0.8, capsize=2)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_xlabel(unit)
        ax.grid(axis="y", visible=False)
    a1.set_yticks(y, names)
    a2.set_yticks(y, [""] * len(y))
    from matplotlib.patches import Patch

    legend = []
    if (df["d_winkler"] > 0).any():
        legend.append(Patch(color=helps, label="Winkler rises without it (model helps)"))
    if (df["d_winkler"] <= 0).any():
        legend.append(Patch(color=hurts, label="Winkler falls without it (model hurts)"))
    fig.legend(handles=legend, loc="outside lower center", ncols=2)
    return _save(fig, out, "fig10_leave_one_out")


DIFFICULTY_TITLES = {
    "disagreement": "Model disagreement (within lead time)",
    "volatility": "24 h load volatility at issue",
    "temperature": "Distance of temperature from 18 °C",
}


def fig11_coverage_by_difficulty(res: Path, out: Path) -> list[Path]:
    """Coverage per decile of each difficulty measure: easy hours left, hard hours right."""
    df = pd.read_csv(res / "coverage_by_difficulty.csv")
    measures = [m for m in DIFFICULTY_TITLES if (df["difficulty"] == m).any()]
    methods = [m for m in FIG11_METHODS if (df["method"] == m).any()]
    if not measures or not methods:
        return []
    fig, axes = _figure(FULL_W, 2.6, ncols=len(measures))
    offsets = np.linspace(-0.24, 0.24, len(methods))
    for ax, name in zip(axes, measures):
        sub = df[(df["difficulty"] == name) & df["group"].str.match(r"^D\d+$")].copy()
        sub["decile"] = sub["group"].str[1:].astype(int)
        for off, m in zip(offsets, methods):
            d = sub[sub["method"] == m].sort_values("decile")
            c, mk = METHOD_STYLE[m]
            ax.errorbar(d["decile"] + off, d["picp"], yerr=[d["picp"] - d["picp_lo"], d["picp_hi"] - d["picp"]],
                        color=c, marker=mk, ms=3.5, lw=1.0, elinewidth=0.7, capsize=0, mec="white", mew=0.4,
                        label=_label(df, m))
        _target(ax)
        ax.set_title(DIFFICULTY_TITLES[name])
        ax.set_xticks([1, 10], ["D1\neasiest", "D10\nhardest"])
        ax.set_xlim(0.4, 10.6)
        ax.grid(axis="x", visible=False)
    # one coverage scale for all panels, so a gap reads the same size in each
    shown = df[df["method"].isin(methods) & df["group"].str.match(r"^D\d+$")]
    lo, hi = min(shown["picp_lo"].min(), 0.9), max(shown["picp_hi"].max(), 0.9)
    pad = 0.03 * (hi - lo)
    for ax in axes:
        ax.set_ylim(lo - pad, hi + pad)
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)
    axes[0].set_ylabel("Coverage")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=len(methods) + 1)
    return _save(fig, out, "fig11_coverage_by_difficulty")


FIGURES = {
    "panel_test_week.csv": fig1_test_week,
    "coverage_by_horizon.csv": fig6_coverage_by_lead,
    "spread_vs_error.csv": fig7_spread_vs_error,
    "coverage_by_regime.csv": fig8_coverage_by_regime,
    "coverage_rolling.csv": fig9_rolling_coverage,
    "ablation_agents.csv": fig10_leave_one_out,
    "coverage_by_difficulty.csv": fig11_coverage_by_difficulty,
}


def make_figures(results_dir: Path | str, out_dir: Path | str | None = None) -> list[Path]:
    """Draw every figure whose CSV exists in ``results_dir``; returns the files written."""
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        print("[figures] matplotlib not installed (pip install -e '.[dev]'): figures skipped")
        return []
    import matplotlib as mpl

    res = Path(results_dir)
    out = Path(out_dir) if out_dir is not None else res / "figures"
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    with mpl.rc_context(_rc()):
        for csv, draw in FIGURES.items():
            if (res / csv).is_file():
                written.extend(draw(res, out))
    return written
