"""Graphical abstract: question, method, result. Result values are the 2024 test year."""
import os

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from style import AQUA, BLUE, GREY, HERE, INK, MUTED, ORANGE, RESULTS, arrow, box, plt

res = RESULTS
d = pd.read_csv(os.path.join(res, "coverage_by_difficulty.csv"))


def cov(method):
    r = d[(d.difficulty == "disagreement") & (d.group == "hardest_20pct") & (d.method == method)]
    return 100 * float(r.picp.iloc[0])


fig = plt.figure(figsize=(11, 5.6))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 110)
ax.set_ylim(0, 56)
ax.axis("off")
ax.text(55, 52.3, "When forecasters argue, widen the margin", ha="center", fontsize=20, weight="bold", color=INK)

# 1. seven forecasters, agreeing then arguing
ax.text(19, 45.5, "7 different models forecast demand", ha="center", fontsize=11.5, color=INK)
t = np.linspace(0, 1, 120)
base = 27 + 6 * np.sin(2.3 * np.pi * t - 1.2)
spread = 0.35 + 5.2 * np.exp(-((t - 0.72) / 0.16) ** 2)
for k, off in enumerate(np.linspace(-1, 1, 7)):
    ax.plot(4 + 30 * t, base + off * spread + 0.18 * np.sin(17 * t + k), color=ORANGE, linewidth=1.1, alpha=0.85)
ax.text(8.5, 14.5, "agree", ha="center", fontsize=12, color=MUTED, style="italic")
ax.text(26, 14.5, "argue", ha="center", fontsize=12, color=ORANGE, style="italic", weight="bold")

arrow(ax, 36, 29, 41, 29, MUTED, lw=2.2)

# 2. calibrated band
ax.text(56.5, 45.5, "Their spread sets the 90% range", ha="center", fontsize=11.5, color=INK)
w = 1.6 + 1.05 * spread
ax.fill_between(43 + 27 * t, base - w, base + w, color=AQUA, alpha=0.28, linewidth=0)
ax.plot(43 + 27 * t, base, color=BLUE, linewidth=2.2)
ax.text(48, 14.5, "narrow", ha="center", fontsize=12, color=MUTED, style="italic")
ax.text(62, 14.5, "wide", ha="center", fontsize=12, color=AQUA, style="italic", weight="bold")

arrow(ax, 72, 29, 77, 29, MUTED, lw=2.2)

# 3. result, real numbers
ax.text(93, 45.5, "Hours where models argue most", ha="center", fontsize=11.5, color=INK)
y0, k = 18.0, 0.23
for x, val, col, lab in ((82, cov("constant_width_lead"), GREY, "fixed width"), (96, cov("cuad"), AQUA, "CUAD")):
    ax.add_patch(Rectangle((x, y0), 9, val * k, color=col))
    ax.text(x + 4.5, y0 + val * k - 3.6, f"{val:.1f}%", ha="center", fontsize=17, weight="bold", color="white")
    ax.text(x + 4.5, 14.8, lab, ha="center", fontsize=11.5, color=INK)
ax.plot([80, 107], [y0 + 90 * k] * 2, color=INK, linestyle="--", linewidth=1)
ax.text(93.5, y0 + 90 * k + 0.9, "90% target", ha="center", fontsize=9, color=INK)
ax.plot([80, 107], [y0, y0], color=MUTED, linewidth=1)

box(ax, 4, 3, 102, 6,
    "ISO New England hourly load, 2024. Same average score as a fixed width per lead time;\nthe gain is on the uncertain hours.", BLUE, fs=11)
for ext, kw in (("png", {"dpi": 200}), ("pdf", {})):
    fig.savefig(os.path.join(HERE, f"graphical_abstract.{ext}"), facecolor="white", **kw)
