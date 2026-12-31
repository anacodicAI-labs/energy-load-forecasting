"""fig10: what each model contributes, by leaving it out."""
import os

import pandas as pd

from lines import CUAD
from style import INK, MUTED, RESULTS, clean_axes, plt, save

d = pd.read_csv(os.path.join(RESULTS, "ablation_agents.csv")).sort_values("d_winkler").reset_index(drop=True)
fig, (a, b) = plt.subplots(1, 2, figsize=(8.4, 3.6), sharey=True, gridspec_kw={"width_ratios": [1.35, 1]})
for ax, k in ((a, "winkler"), (b, "picp")):
    for i, r in d.iterrows():
        v, lo, hi = r[f"d_{k}"], r[f"d_{k}_lo"], r[f"d_{k}_hi"]
        sure = lo > 0 or hi < 0
        ax.plot([lo, hi], [i, i], color=CUAD if sure else "#9a9893", linewidth=4.5, alpha=0.35, solid_capstyle="round")
        ax.plot(v, i, "o", markersize=8.5, color=CUAD if sure else "#fcfcfb", markeredgecolor=CUAD if sure else "#77756f",
                markeredgewidth=1.6)
    ax.axvline(0, color=INK, linewidth=1.0)
    clean_axes(ax, "x")
    ax.set_ylim(-0.6, len(d) - 0.4)
a.set_yticks(range(len(d)), [f"{r.label}  ({r.latency_ms:.0f} ms)" for r in d.itertuples()], fontsize=9, color=INK)
a.set_xlabel("Change in Winkler score without the model (MW)")
b.set_xlabel("Change in coverage (points)")
a.set_title("Right of zero: the interval is worse without it", fontsize=9.8, loc="left")
for c, e, lab in ((CUAD, CUAD, "95% interval excludes zero"), ("#fcfcfb", "#77756f", "effect uncertain")):
    a.plot([], [], "o", markersize=8, color=c, markeredgecolor=e, markeredgewidth=1.6, label=lab)
h, l = a.get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=8.8, bbox_to_anchor=(0.5, -0.03))
fig.tight_layout(rect=(0, 0.055, 1, 1))
save(fig, "fig10_leave_one_out")
