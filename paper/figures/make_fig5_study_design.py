"""fig5: the study design — which years train, calibrate and test, and how forecasts roll.

Design figure (planned protocol). Regenerate if the split years change.
"""
from style import AQUA, BLUE, INK, MUTED, ORANGE, arrow, new_canvas, save
from matplotlib.patches import Rectangle

fig, ax = new_canvas(9.6, 3.0, xlim=(2018.6, 2025.4), ylim=(0, 30))

ax.text(2022, 28, "Study design: strictly forward in time — no future data ever reaches a model",
        ha="center", fontsize=10.5, color=INK)

# ISO New England publishes hourly system load only from 1 June 2019.
segs = [(2019 + 151 / 365, 2023, BLUE, "TRAIN  Jun 2019–2022", "models learn"),
        (2023, 2024, ORANGE, "CALIBRATE\n2023", "scale factors\nfitted"),
        (2024, 2025, AQUA, "TEST\n2024", "every number\nreported")]
for a, b, c, lab, sub in segs:
    ax.add_patch(Rectangle((a, 13.5), b - a - 0.02, 9.5, facecolor=c, alpha=0.22,
                           edgecolor=c, linewidth=1.4))
    ax.text((a + b) / 2, 22.2, lab, ha="center", va="top", fontsize=8.2, color=INK,
            weight="bold", linespacing=1.1)
    ax.text((a + b) / 2, 17.4, sub, ha="center", va="top", fontsize=7.2, color=MUTED,
            linespacing=1.1)

for yr in range(2019, 2026):
    ax.plot([yr, yr], [12.7, 13.5], color=MUTED, linewidth=0.8)
    ax.text(yr, 11.1, str(yr), ha="center", fontsize=7.6, color=MUTED)

# rolling origins in the test year
for k in range(8):
    x = 2024.04 + k * 0.115
    ax.plot([x, x + 0.065], [7.8, 7.8], color=AQUA, linewidth=3, solid_capstyle="butt")
    ax.plot([x, x], [7.2, 8.4], color=INK, linewidth=0.8)
ax.text(2024.5, 4.6, "forecast issued daily at local midnight, 24 h ahead\n(366 forecasts × 24 hours)",
        ha="center", fontsize=7.4, color=MUTED)
ax.text(2020.9, 6.4, "regime windows tagged in the test year:\nheatwaves, cold snaps, "
        "holidays (Section 3.3)", ha="center", va="center", fontsize=7.6, color=INK)
arrow(ax, 2022.3, 6.4, 2023.95, 7.8, MUTED, rad=-0.15)
save(fig, "fig5_study_design")
