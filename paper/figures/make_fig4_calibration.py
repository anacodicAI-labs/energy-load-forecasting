"""fig4: how calibration turns raw disagreement into an honest interval (three steps).

Diagram only. The right-hand mini-panel is schematic: it shows that the scale factor is
fitted separately for each lead time and typically grows with it; the bar heights are
illustrative, not results.
"""
import numpy as np

from style import AQUA, INK, MUTED, ORANGE, SURFACE, arrow, box, plt, save

fig = plt.figure(figsize=(9.6, 3.5))
fig.patch.set_facecolor(SURFACE)
ax = fig.add_axes([0.0, 0.0, 0.70, 1.0])
ax.set_facecolor(SURFACE)
ax.set_xlim(0, 100)
ax.set_ylim(0, 50)
ax.axis("off")

ax.text(50, 46.5, "Calibration in three steps", ha="center", fontsize=10.5, color=INK)

box(ax, 1, 18, 29, 20, "1  Score the past", ORANGE,
    sub="for each past hour:\nhow wrong was the consensus,\nmeasured in units of spread\n\n"
        r"$r = |y - \hat{y}|\,/\,(s + \beta)$", fs=9.2, sub_fs=8.0)
box(ax, 35.5, 18, 29, 20, "2  Pick the 90th percentile", AQUA,
    sub="sort the scores; the 90th-percentile\nscore becomes the scale factor\n\n"
        r"$\hat{q}_h = Q_{0.9}\{\,r \text{ at lead } h\,\}$", fs=9.2, sub_fs=8.0)
box(ax, 70, 18, 29, 20, "3  Build the interval", AQUA,
    sub="stretch today's spread\nby that factor\n\n"
        r"$\hat{y} \pm \hat{q}_h\,(s + \beta)$", fs=9.2, sub_fs=8.0)
arrow(ax, 30.6, 28, 35.0, 28, MUTED)
arrow(ax, 65.1, 28, 69.6, 28, MUTED)

ax.text(50, 11.5, r"$y$ = actual load,  $\hat{y}$ = consensus forecast,  $s$ = spread "
        r"across the seven models,  $\beta$ = small floor,  $h$ = hours ahead",
        ha="center", fontsize=7.8, color=MUTED)
ax.text(50, 6.0, "Guarantee: on data like the calibration year, the interval contains the "
        "actual load in at least 90% of hours.", ha="center", fontsize=8.2, color=INK)

# schematic mini-panel: one scale factor per lead time
ax2 = fig.add_axes([0.76, 0.22, 0.22, 0.58])
ax2.set_facecolor(SURFACE)
h = np.arange(1, 25)
q = 1.2 + 0.9 * np.sqrt(h / 24)                  # illustrative shape only
ax2.bar(h, q, color=AQUA, alpha=0.75, width=0.8)
ax2.set_xticks([1, 6, 12, 18, 24])
ax2.set_yticks([])
ax2.set_xlabel("hours ahead, $h$", fontsize=8)
ax2.set_title("one scale factor per lead time\n(schematic)", fontsize=8, color=INK)
for s in ("top", "right", "left"):
    ax2.spines[s].set_visible(False)
ax2.spines["bottom"].set_color(MUTED)
ax2.tick_params(labelsize=7.5)
save(fig, "fig4_calibration")
