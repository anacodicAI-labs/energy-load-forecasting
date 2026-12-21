"""fig2: the core idea in one picture, for readers with no forecasting background.

Schematic (no data): on a calm hour the models agree, so the calibrated interval is narrow;
on a heatwave hour they disagree, so it widens. A constant-width interval (grey) is the same
in both cases. Positions are illustrative and the axis has no numbers on purpose.
"""
import numpy as np

from style import AQUA, BLUE, GREY, INK, MUTED, ORANGE, SURFACE, plt, save

MODELS = ["Ridge", "LightGBM", "XGBoost", "LSTM", "SARIMA", "Quantile", "Chronos"]
MARKERS = ["o", "s", "D", "^", "v", "P", "*"]

fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4), sharey=True)
fig.patch.set_facecolor(SURFACE)

cases = [
    ("A calm spring night", "the seven models agree", [49.0, 50.2, 49.6, 50.6, 48.8, 50.0, 49.3],
     50.4, 1.0),
    ("A heatwave afternoon", "the seven models disagree", [44, 51, 47, 58, 41, 53, 60],
     61.5, 1.0),
]
CONST_HALF = 5.5          # one fixed half-width for the constant interval in both panels

for ax, (title, sub, preds, truth, q) in zip(axes, cases):
    ax.set_facecolor(SURFACE)
    preds = np.array(preds, float)
    point = preds.mean()
    spread = preds.std()
    half = max(1.6, 2.1 * q * spread)             # schematic calibrated half-width

    # model dots
    xs = np.linspace(0.6, 2.4, len(preds))
    for x, p, m in zip(xs, preds, MARKERS):
        ax.scatter(x, p, marker=m, s=46, color=ORANGE, edgecolor="white", linewidth=0.6,
                   zorder=4)
    ax.hlines(point, 0.4, 2.6, color=ORANGE, linewidth=1.4, linestyle="--", zorder=3)
    ax.text(2.65, point, "consensus", va="center", fontsize=7.5, color=ORANGE)

    # constant-width interval (grey) and CUAD interval (aqua)
    ax.add_patch(plt.Rectangle((3.4, point - CONST_HALF), 0.55, 2 * CONST_HALF,
                               color=GREY, alpha=0.35, linewidth=0))
    ax.add_patch(plt.Rectangle((4.3, point - half), 0.55, 2 * half,
                               color=AQUA, alpha=0.45, linewidth=0))
    ax.text(3.675, point - CONST_HALF - 2.2, "constant\nwidth", ha="center", va="top",
            fontsize=7.3, color=MUTED)
    ax.text(4.575, point - half - 2.2, "CUAD", ha="center", va="top", fontsize=7.6,
            color=AQUA, weight="bold")

    # what actually happened
    ax.scatter([3.675, 4.575], [truth, truth], marker="x", s=55, color=BLUE, linewidth=2,
               zorder=5)
    ax.text(5.05, truth, "actual\nload", va="center", fontsize=7.5, color=BLUE)

    ax.set_title(title, fontsize=10, color=INK, pad=4)
    ax.text(1.5, 34.5, sub, ha="center", fontsize=8, color=MUTED, style="italic")
    ax.set_xlim(0, 6)
    ax.set_ylim(33, 70)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(MUTED)

axes[0].set_ylabel("electricity demand  →", fontsize=9, color=INK)
fig.suptitle("Agreement is confidence: the interval widens exactly when the models disagree",
             fontsize=10.5, color=INK, y=1.02)
fig.text(0.5, -0.04, "Schematic. Orange marks = the seven model forecasts for the same hour. "
         "The grey interval has the same width in both panels and misses the heatwave; "
         "the CUAD interval is scaled by disagreement.", ha="center", fontsize=7.6,
         color=MUTED)
plt.tight_layout()
save(fig, "fig2_concept")
