"""fig12: observed minus nominal coverage at six nominal levels, both test years."""
import os

import pandas as pd

from lines import CONST, CUAD, VOL
from style import INK, MUTED, RESULTS, clean_axes, plt, save

spec = [("volatility_scaled", "Volatility-scaled", VOL, "D", 1.3), ("constant_width_lead", "Constant width", CONST, "s", 2.3),
        ("cuad", "CUAD", CUAD, "o", 2.6)]
fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.5), sharey=True)
for ax, sub, title in ((axes[0], "", "Test year 2024"), (axes[1], "folds/test2023", "Test year 2023 (replication)")):
    d = pd.read_csv(os.path.join(RESULTS, sub, "levels_reliability.csv"))
    ax.axhspan(-9, 0, color="#c0392b", alpha=0.045, linewidth=0, zorder=0)
    ax.axhline(0, color=INK, linewidth=1.1, linestyle=(0, (5, 3)), zorder=1)
    for m, lab, c, mk, lw in spec:
        g = d[d.method == m]
        x = range(len(g))
        if m != "volatility_scaled":
            ax.fill_between(x, 100 * (g.lo - g.nominal), 100 * (g.hi - g.nominal), color=c, alpha=0.13, linewidth=0)
        ax.plot(x, 100 * (g.coverage - g.nominal), color=c, marker=mk, markersize=5.5 if lw > 2 else 4, linewidth=lw, label=lab)
    clean_axes(ax)
    ax.set_ylim(-9, 5)
    ax.set_xticks(range(6), [f"{100 * v:.0f}%" for v in g.nominal])
    ax.set_title(title, fontsize=10.4, loc="left")
    ax.set_xlabel("Nominal level of the interval")
axes[0].text(5.2, 0.25, "exact", fontsize=8, color=MUTED, ha="right", va="bottom")
axes[0].text(0, -8.6, "covers too few hours", fontsize=8, color=MUTED, va="bottom")
axes[0].text(0, 4.7, "covers too many hours", fontsize=8, color=MUTED, va="top")
axes[0].set_ylabel("Observed minus nominal\ncoverage (points)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h[::-1], l[::-1], loc="lower center", ncol=3, frameon=False, fontsize=8.8, bbox_to_anchor=(0.5, -0.03))
fig.tight_layout(rect=(0, 0.06, 1, 1))
save(fig, "fig12_calibration_levels")
