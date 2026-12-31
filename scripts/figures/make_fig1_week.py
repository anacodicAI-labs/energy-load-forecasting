"""fig1: the test week with the most heatwave hours."""
import os

import pandas as pd
from matplotlib.dates import DateFormatter, DayLocator

from lines import CONST, CUAD
from style import INK, MUTED, RESULTS, clean_axes, plt, save

d = pd.read_csv(os.path.join(RESULTS, "panel_test_week.csv"))
t = pd.to_datetime(d.timestamp, utc=True).dt.tz_convert("US/Eastern").dt.tz_localize(None)
g = d.select_dtypes("number") / 1000
fig, ax = plt.subplots(figsize=(8.6, 3.9))
ax.fill_between(t, g.lo_cuad, g.hi_cuad, color=CUAD, alpha=0.20, linewidth=0, label="CUAD 90% interval")
ax.plot(t, g.lo_const, color=CONST, linewidth=1.0)
ax.plot(t, g.hi_const, color=CONST, linewidth=1.0, label="Constant-width 90% interval (edges)")
for i, c in enumerate(c for c in d.columns if c.startswith("pred_")):
    ax.plot(t, g[c], color="#9a9893", linewidth=0.55, alpha=0.8, label="Seven models" if i == 0 else None)
ax.plot(t, g.point, color=CUAD, linewidth=1.5, label="Panel mean")
ax.plot(t, g.y_true, color=INK, linewidth=1.7, label="Actual load")
hit = d.inside_cuad_only.astype(bool)
ax.plot(t[hit], g.y_true[hit], "o", markersize=6, markerfacecolor="white", markeredgecolor=INK, markeredgewidth=1.2,
        zorder=5, label="Caught by CUAD only")
gap = pd.concat([g.y_true - g.hi_const, g.lo_const - g.y_true], axis=1).max(axis=1).where(hit)
k = gap.idxmax()
ax.annotate(f"{t[k]:%a %H}:00, actual load is {1000 * gap[k]:.0f} MW\noutside the constant width,\ninside CUAD",
            xy=(t[k], g.y_true[k]), xytext=(t[k] + pd.Timedelta(hours=5), 11.2), fontsize=8.6, color=INK,
            ha="left", va="center", linespacing=1.25,
            arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.9, shrinkB=5))
clean_axes(ax)
ax.set_ylim(9.6, 26)
ax.set_xlim(t.iloc[0], t.iloc[-1])
ax.xaxis.set_major_locator(DayLocator())
ax.xaxis.set_major_formatter(DateFormatter("%a %d %b"))
ax.set_ylabel("Load (GW)")
fig.legend(loc="lower center", ncol=3, frameon=False, fontsize=8.8, bbox_to_anchor=(0.5, -0.08))
fig.tight_layout(rect=(0, 0.05, 1, 1))
save(fig, "fig1_test_week")
