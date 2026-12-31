"""fig6: coverage and width at each lead time."""
import os

import pandas as pd

from lines import CONST, CUAD, target
from style import INK, MUTED, RESULTS, clean_axes, plt, save

d = pd.read_csv(os.path.join(RESULTS, "coverage_by_horizon.csv"))
g = {m: x.set_index("h") for m, x in d.groupby("method")}
spec = [("cuad_pooled", "CUAD, one factor for all hours", "#9a9893", "-", 1.6, None),
        ("cuad_aci", "CUAD, adaptive", "#12467f", (0, (4, 2)), 1.5, None),
        ("constant_width_lead", "Constant width", CONST, "-", 2.2, "s"),
        ("cuad", "CUAD", CUAD, "-", 2.6, "o")]
fig, (a, b) = plt.subplots(1, 2, figsize=(8.4, 3.5), gridspec_kw={"width_ratios": [1.25, 1]})
for m, lab, c, ls, lw, mk in spec:
    a.plot(g[m].index, 100 * g[m].picp, color=c, linestyle=ls, linewidth=lw, marker=mk, markersize=4.2, label=lab)
    b.plot(g[m].index, g[m].mean_width / 1000, color=c, linestyle=ls, linewidth=lw, marker=mk, markersize=4.2)
target(a, 60, 103)
a.text(1, 63, "tinted: below the 90% target", fontsize=8, color=MUTED, va="top")
w = g["cuad_pooled"].picp.idxmin()
a.annotate(f"one shared factor\nmisses mid-day: {100 * g['cuad_pooled'].picp[w]:.1f}%", xy=(w, 100 * g["cuad_pooled"].picp[w]),
           xytext=(15.2, 66.5), fontsize=8.6, color=INK, va="center",
           arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.8, shrinkB=4))
a.set_title("One factor per hour ahead keeps coverage near the target", fontsize=9.8, loc="left")
a.set_ylabel("Hours inside the interval (%)")
clean_axes(b)
b.set_ylim(0, None)
b.set_title("Intervals are widest around mid-day", fontsize=9.8, loc="left")
b.set_ylabel("Mean interval width (GW)")
for ax in (a, b):
    ax.set_xticks([1, 6, 12, 18, 24])
    ax.set_xlabel("Lead time = hour of the local day")
h, l = a.get_legend_handles_labels()
fig.legend(h[::-1], l[::-1], loc="lower center", ncol=4, frameon=False, fontsize=8.8, bbox_to_anchor=(0.5, -0.03))
fig.tight_layout(rect=(0, 0.06, 1, 1))
save(fig, "fig6_coverage_by_lead")
