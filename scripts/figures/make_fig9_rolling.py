"""fig9: trailing 30-day coverage through the test year."""
import os

import pandas as pd
from matplotlib.dates import DateFormatter, MonthLocator
from matplotlib.patches import Patch

from lines import CONST, CUAD, target
from style import INK, MUTED, RESULTS, plt, save

d = pd.read_csv(os.path.join(RESULTS, "coverage_rolling.csv"), parse_dates=["date"])
shade = {"heatwave": ("#c0392b", "Heatwave"), "cold_snap": ("#2a78d6", "Cold snap"), "holiday": ("#9a9893", "Holiday")}
fig, ax = plt.subplots(figsize=(8.6, 3.7))
lo, hi = 65, 100
days = d[d.method == "cuad"].set_index("date").regime_of_day
for day, r in days.items():
    if r in shade:
        ax.fill_between([day, day + pd.Timedelta(days=1)], lo, lo + 1.6, color=shade[r][0], alpha=0.9, linewidth=0)
for m, lab, c, ls, lw in (("constant_width_lead", "Constant width", CONST, "-", 1.7),
                          ("cuad_aci", "CUAD, adaptive", "#12467f", (0, (4, 2)), 1.7), ("cuad", "CUAD", CUAD, "-", 2.5)):
    g = d[(d.method == m) & d.picp_30d.notna()].set_index("date").picp_30d * 100
    ax.plot(g.index, g, color=c, linestyle=ls, linewidth=lw, label=lab)
    if m != "cuad_aci":
        k = g.idxmin()
        ax.annotate(f"{lab} {g[k]:.1f}%", xy=(k, g[k]), xytext=(k + pd.Timedelta(days=50), g[k] - (0 if m == "cuad" else -1.5)),
                    fontsize=8.6, color=INK, va="center", arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.8, shrinkB=3))
target(ax, lo, hi)
ax.set_xlim(pd.Timestamp("2024-01-01"), pd.Timestamp("2025-01-01"))
ax.xaxis.set_major_locator(MonthLocator())
ax.xaxis.set_major_formatter(DateFormatter("%b"))
ax.set_ylabel("Hours inside the interval,\ntrailing 30 days (%)")
h, l = ax.get_legend_handles_labels()
h, l = h[::-1], l[::-1]
for c, lab in shade.values():
    h.append(Patch(color=c)); l.append(lab)
fig.legend(h, l, loc="lower center", ncol=6, frameon=False, fontsize=8.6, bbox_to_anchor=(0.5, -0.03))
fig.tight_layout(rect=(0, 0.055, 1, 1))
save(fig, "fig9_rolling_coverage")
