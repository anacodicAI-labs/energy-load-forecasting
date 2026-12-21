"""fig3: the CUAD pipeline, R1 to R5, and what each stage hands to the next."""
from style import AQUA, BLUE, INK, MUTED, ORANGE, arrow, box, new_canvas, save

fig, ax = new_canvas(9.6, 4.3, ylim=(-6, 50))

ax.text(50, 47, "CUAD: one table in, a calibrated interval and an audit record out",
        ha="center", fontsize=10.5, color=INK)

# R1 data
box(ax, 0.5, 25, 15, 13, "R1  Data", BLUE,
    sub="hourly load,\nweather, calendar\n→ one table")

# R2 panel: seven model boxes stacked
ax.text(31, 41.2, "R2  Panel of seven models", ha="center", fontsize=9, color=INK)
names = ["Ridge", "LightGBM", "XGBoost", "LSTM", "SARIMA", "Quantile reg.", "Chronos"]
families = ["linear", "trees", "trees", "recurrent", "statistical", "quantile",
            "foundation"]
for i, (n, f) in enumerate(zip(names, families)):
    y = 36.0 - i * 4.9
    box(ax, 21, y, 20, 3.6, f"{n}  ·  {f}", ORANGE, lw=1.1, fs=7.6)
arrow(ax, 16.2, 31.5, 20.6, 31.5, BLUE)
ax.text(31, 0.4, "independent; same features;\nno model sees another's output",
        ha="center", fontsize=7.2, color=MUTED, style="italic")

# R3 aggregate
box(ax, 47, 25, 15, 13, "R3  Combine", ORANGE,
    sub="point = consensus\nspread = how much\nthey disagree")
arrow(ax, 41.6, 31.5, 46.6, 31.5, ORANGE)

# R4 calibrate
box(ax, 67, 25, 15, 13, "R4  Calibrate", AQUA,
    sub="scale the spread so\n90% really means 90%\n(per lead time)")
arrow(ax, 62.6, 31.5, 66.6, 31.5, ORANGE)
box(ax, 67, 8, 15, 10, "calibration year", MUTED, sub="past forecasts vs\nwhat happened",
    fill=False, lw=1.0, fs=8)
arrow(ax, 74.5, 18.4, 74.5, 24.6, MUTED)

# R5 output
box(ax, 86, 27, 13.5, 11, "R5  Forecast", AQUA, sub="point + [low, high]\n+ who pulled it",
    fs=8.6)
box(ax, 86, 10, 13.5, 11, "audit record", INK, sub="every stage saved;\nre-runnable",
    fs=8.4, lw=1.2)
arrow(ax, 82.6, 33.0, 85.6, 33.0, AQUA)
arrow(ax, 82.6, 28.0, 85.6, 17.5, MUTED, rad=-0.1)

ax.text(50, -4.4, "Colours carry the same meaning in every figure: blue = data, "
        "orange = the model panel and its disagreement, green = the calibrated interval.",
        ha="center", fontsize=7.6, color=MUTED)
save(fig, "fig3_system")
