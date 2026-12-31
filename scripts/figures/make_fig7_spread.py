"""fig7: error and coverage by size of the panel's disagreement."""
import os

import pandas as pd

from lines import CONST, CUAD, note, target
from style import INK, RESULTS, clean_axes, plt, save

d = pd.read_csv(os.path.join(RESULTS, "spread_vs_error.csv")).sort_values("spread_bin")
x = d.spread_bin.values
fig, (a, b) = plt.subplots(1, 2, figsize=(8.4, 3.7))
a.bar(x, d.mae, width=0.78, color="#eb6834", alpha=0.85, linewidth=0)
a.errorbar(x, d.mae, yerr=[d.mae - d.mae_lo, d.mae_hi - d.mae], fmt="none", ecolor=INK, elinewidth=0.9, capsize=2)
for i, dx in ((0, -0.35), (-1, 0.4)):
    a.text(x[i] + dx, d.mae_hi.values[i] + (190 if i == 0 else 50), f"{d.mae.values[i]:.0f} MW", ha="left" if i == 0 else "right",
           fontsize=8.8, color=INK)
clean_axes(a)
a.set_ylim(0, 1290)
a.set_ylabel("Mean absolute error (MW)")
a.set_title("The more the models disagree, the larger the error", fontsize=9.8, loc="left")
for m, lab, c, mk in (("constant_width_lead", "Constant width", CONST, "s"), ("cuad", "CUAD", CUAD, "o")):
    b.fill_between(x, 100 * d[f"picp_{m}_lo"], 100 * d[f"picp_{m}_hi"], color=c, alpha=0.13, linewidth=0)
    b.plot(x, 100 * d[f"picp_{m}"], color=c, marker=mk, markersize=5, linewidth=2.4, label=lab)
last = d.iloc[-1]
note(b, f"CUAD {100 * last.picp_cuad:.1f}%", (10, 100 * last.picp_cuad), (8.6, 98))
note(b, f"constant width {100 * last.picp_constant_width_lead:.1f}%", (10, 100 * last.picp_constant_width_lead), (6.6, 71))
target(b, 66, 100)
b.set_ylabel("Hours inside the interval (%)")
b.set_title("CUAD widens there, the constant width does not", fontsize=9.8, loc="left")
for ax in (a, b):
    ax.set_xticks(x, [f"{v:.0f}" for v in d.spread_mid], fontsize=8.2)
    ax.set_xlabel("Median model spread in each tenth of hours (MW)", fontsize=8.6)
h, l = b.get_legend_handles_labels()
fig.legend(h[::-1], l[::-1], loc="lower center", ncol=2, frameon=False, fontsize=8.8, bbox_to_anchor=(0.5, -0.03))
fig.tight_layout(rect=(0, 0.055, 1, 1))
save(fig, "fig7_spread_vs_error")
