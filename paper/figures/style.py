"""Shared figure style for the CUAD-STLF paper.

One palette, used with the same meaning in every figure, so the paper reads as one system:
  BLUE   observed load / input data
  ORANGE the model panel and its disagreement
  AQUA   the calibrated CUAD interval (the method's output)
  GREY   baselines (e.g. constant-width interval)
Same palette as the team's previous MDPI papers.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

SURFACE, INK, MUTED = "#fcfcfb", "#0b0b0b", "#52514e"
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#9a9893"
LIGHT = {BLUE: "#e8f1fb", ORANGE: "#fdeee7", AQUA: "#e5f6ef", GREY: "#efeeec", INK: "#ffffff"}

HERE = os.path.dirname(os.path.abspath(__file__))

# Committed result CSVs live in the code repo; override with CUAD_RESULTS.
RESULTS = os.environ.get(
    "CUAD_RESULTS",
    os.path.join(HERE, "..", "..", "..", "..", "..", "..", "code", "production-repos",
                 "ai-in-climiate-energy-environment", "research_energy-load-forecasting",
                 "code", "results"),
)

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "font.family": "DejaVu Sans",
})


def new_canvas(w, h, xlim=(0, 100), ylim=(0, 50)):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, label, color, sub=None, lw=1.6, fill=True, fs=9.5, sub_fs=7.8,
        weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.3",
                                linewidth=lw, edgecolor=color,
                                facecolor=LIGHT.get(color, "white") if fill else "white"))
    if not sub:
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=fs,
                color=INK, weight=weight)
        return
    # title pinned near the top edge, description flowing downward beneath it
    ax.text(x + w / 2, y + h - 1.2, label, ha="center", va="top", fontsize=fs,
            color=INK, weight=weight)
    ax.text(x + w / 2, y + h - 1.2 - fs * 0.42, sub, ha="center", va="top",
            fontsize=sub_fs, color=MUTED, linespacing=1.3)


def arrow(ax, x1, y1, x2, y2, color=MUTED, rad=0.0, lw=1.3, style="-|>"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=12,
                                 linewidth=lw, color=color,
                                 connectionstyle=f"arc3,rad={rad}"))


def clean_axes(ax, grid_axis="y"):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    if grid_axis:
        ax.grid(axis=grid_axis, alpha=0.25, linewidth=0.6)
        ax.set_axisbelow(True)


def save(fig, name):
    out = os.path.join(HERE, name)
    fig.savefig(out + ".pdf", bbox_inches="tight", facecolor=SURFACE)
    fig.savefig(out + "_check.png", dpi=110, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print("wrote", out + ".pdf")


def result_csv(name):
    """Path to a committed result CSV, or None if it does not exist yet."""
    p = os.path.join(RESULTS, name)
    return p if os.path.exists(p) else None


def placeholder(name, title, needs, shows, w=8.6, h=3.4):
    """Draw a clearly marked TODO panel for a figure whose data does not exist yet."""
    fig, ax = new_canvas(w, h, ylim=(0, 40))
    ax.add_patch(FancyBboxPatch((2, 2), 96, 36, boxstyle="round,pad=0.4,rounding_size=1.5",
                                linewidth=1.6, edgecolor="#c0392b", facecolor="#fdf2f0",
                                linestyle=(0, (5, 3))))
    ax.text(50, 33, "TODO — FIGURE PENDING RESULTS", ha="center", fontsize=11,
            color="#c0392b", weight="bold")
    ax.text(50, 27.5, title, ha="center", fontsize=10, color=INK)
    ax.text(6, 20.5, "Shows:", fontsize=8.5, color=INK, weight="bold")
    ax.text(16, 20.5, shows, fontsize=8.2, color=INK, va="top", wrap=True, linespacing=1.3)
    ax.text(6, 9.5, "Needs:", fontsize=8.5, color=INK, weight="bold")
    ax.text(16, 9.5, needs, fontsize=8.2, color=MUTED, va="top", family="DejaVu Sans Mono",
            linespacing=1.3)
    save(fig, name)
