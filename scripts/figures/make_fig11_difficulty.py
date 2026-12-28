"""fig11: coverage on easy to hard hours, under three definitions of "hard"."""
import os

import pandas as pd

from style import AQUA, BLUE, INK, ORANGE, RESULTS, clean_axes, plt, save

res = RESULTS
d = pd.read_csv(os.path.join(res, "coverage_by_difficulty.csv"))
series = [("cuad", "CUAD", BLUE, "o", 2.4), ("constant_width_lead", "Constant width per lead", ORANGE, "s", 2.4),
          ("volatility_scaled", "Volatility-scaled", "#e8a400", "D", 1.2), ("cqr", "CQR", AQUA, "^", 1.2)]
panels = [("disagreement", "Hard = models disagree"), ("volatility", "Hard = load is volatile"),
          ("temperature", "Hard = hot or cold")]
fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.6), sharey=True)
x = list(range(1, 11))
for ax, (key, title) in zip(axes, panels):
    for m, lab, col, mk, lw in series:
        g = d[(d.difficulty == key) & (d.method == m)].set_index("group").loc[[f"D{i}" for i in x]]
        if m in ("cuad", "constant_width_lead"):
            ax.fill_between(x, g.picp_lo * 100, g.picp_hi * 100, color=col, alpha=0.15, linewidth=0)
        ax.plot(x, g.picp * 100, color=col, marker=mk, markersize=4.5, linewidth=lw, label=lab)
    ax.axhline(90, color=INK, linewidth=0.9, linestyle="--", label="90% target")
    clean_axes(ax)
    ax.set_title(title, fontsize=10.5)
    ax.set_xticks([1, 10], ["easiest", "hardest"], fontsize=9.5)
    ax.set_xlabel("decile of hours", fontsize=9)
axes[0].set_ylabel("Hours inside the interval (%)", fontsize=10)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(rect=(0, 0.05, 1, 1))
save(fig, "fig11_coverage_by_difficulty")
