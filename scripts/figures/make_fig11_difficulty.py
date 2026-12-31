"""fig11: coverage from easy to hard hours, under three definitions of "hard"."""
import os

import pandas as pd

from lines import CONST, CQR, CUAD, VOL, note, target
from style import RESULTS, plt, save

d = pd.read_csv(os.path.join(RESULTS, "coverage_by_difficulty.csv"))
spec = [("volatility_scaled", "Volatility-scaled", VOL, "D", 1.1), ("cqr", "CQR", CQR, "^", 1.1),
        ("constant_width_lead", "Constant width", CONST, "s", 2.4), ("cuad", "CUAD", CUAD, "o", 2.6)]
panels = [("disagreement", "Models disagree"), ("volatility", "Load is volatile"), ("temperature", "Hot or cold")]
x = list(range(1, 11))
fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.9), sharey=True, gridspec_kw={"width_ratios": [1.5, 1, 1]})
for ax, (key, title) in zip(axes, panels):
    for m, lab, c, mk, lw in spec:
        g = d[(d.difficulty == key) & (d.method == m)].set_index("group").loc[[f"D{i}" for i in x]]
        main = m in ("cuad", "constant_width_lead")
        if main:
            ax.fill_between(x, g.picp_lo * 100, g.picp_hi * 100, color=c, alpha=0.13, linewidth=0)
        ax.plot(x, g.picp * 100, color=c, marker=mk, markersize=5 if main else 3.2, linewidth=lw,
                alpha=1 if main else 0.75, label=lab, zorder=3 if main else 2)
        if key == "disagreement" and main:
            last, first = 100 * g.picp.iloc[-1], 100 * g.picp.iloc[0]
            if m == "cuad":
                note(ax, f"CUAD {last:.1f}%", (10, last), (8.6, 98.3))
                note(ax, f"CUAD {first:.1f}%", (1, first), (2.6, 72.5))
            else:
                note(ax, f"constant width {last:.1f}%", (10, last), (7.6, 70.5))
    target(ax, 64, 100)
    ax.set_title(title, fontsize=10.4, loc="left")
    ax.set_xticks([1, 10], ["easiest\ntenth", "hardest\ntenth"], fontsize=8.8)
axes[0].set_ylabel("Hours inside the interval (%)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h[::-1], l[::-1], loc="lower center", ncol=4, frameon=False, fontsize=8.8, bbox_to_anchor=(0.5, -0.03))
fig.tight_layout(rect=(0, 0.055, 1, 1))
save(fig, "fig11_coverage_by_difficulty")
