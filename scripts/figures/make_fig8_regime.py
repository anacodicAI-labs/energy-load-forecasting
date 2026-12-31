"""fig8: coverage by weather and calendar regime."""
import os

import pandas as pd

from lines import CONST, CQR, CUAD, VOL
from style import INK, MUTED, RESULTS, clean_axes, plt, save

d = pd.read_csv(os.path.join(RESULTS, "coverage_by_regime.csv")).set_index(["regime", "method"])
rows = [("normal", "Normal"), ("holiday", "Holiday"), ("heatwave", "Heatwave"), ("cold_snap", "Cold snap")]
spec = [("cuad", "CUAD", CUAD, "o", 8), ("constant_width_lead", "Constant width", CONST, "s", 7),
        ("volatility_scaled", "Volatility-scaled", VOL, "D", 5), ("cqr", "CQR", CQR, "^", 6)]
fig, ax = plt.subplots(figsize=(8.0, 3.9))
ax.axvspan(50, 90, color="#c0392b", alpha=0.045, linewidth=0, zorder=0)
ax.axvline(90, color=INK, linewidth=1.1, linestyle=(0, (5, 3)), zorder=1)
for i, (r, lab) in enumerate(rows):
    y0 = len(rows) - 1 - i
    if i:
        ax.axhline(y0 + 0.5, color=MUTED, alpha=0.2, linewidth=0.7)
    for k, (m, name, c, mk, s) in enumerate(spec):
        v = d.loc[(r, m)]
        y = y0 + 0.27 - 0.18 * k
        ax.plot([100 * v.picp_lo, 100 * v.picp_hi], [y, y], color=c, linewidth=2.2, alpha=0.4, solid_capstyle="round")
        ax.plot(100 * v.picp, y, mk, color=c, markersize=s, markeredgecolor="white", markeredgewidth=0.8,
                label=name if i == 0 else None)
        if k < 2:
            ax.text(101.2, y, f"{100 * v.picp:.1f}", fontsize=8.6, va="center", color=INK)
ax.set_yticks([3, 2, 1, 0], [f"{lab}\n{int(d.loc[(r, 'cuad')].n):,} hours" for r, lab in rows], fontsize=9)
clean_axes(ax, "x")
ax.set_xlim(50, 104)
ax.set_ylim(-0.5, 3.5)
ax.set_xticks([50, 60, 70, 80, 90, 100])
ax.text(89.5, 3.56, "90% target", fontsize=8, color=MUTED, va="bottom", ha="right")
ax.set_xlabel("Hours inside the interval (%)")
ax.legend(loc="upper center", bbox_to_anchor=(0.47, -0.15), ncol=4, frameon=False, fontsize=8.8)
ax.set_title("CUAD stays within four points of the target in every regime", fontsize=10.2, loc="left", pad=16)
fig.tight_layout()
save(fig, "fig8_coverage_by_regime")
