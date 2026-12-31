"""Shared pieces of the coverage figures: the 90% target line and the under-coverage zone."""
from style import INK, MUTED, clean_axes

CUAD, CONST, VOL, CQR = "#2a78d6", "#eb6834", "#c98500", "#1baf7a"   # one colour per method, everywhere
NAMES = {"cuad": "CUAD", "constant_width_lead": "Constant width", "volatility_scaled": "Volatility-scaled",
         "cqr": "CQR", "cuad_aci": "CUAD, adaptive", "cuad_pooled": "CUAD, one pooled factor"}


def target(ax, lo, hi, label_x=None, label="90% target", va="bottom"):
    ax.axhspan(lo, 90, color="#c0392b", alpha=0.045, linewidth=0, zorder=0)
    ax.axhline(90, color=INK, linewidth=1.1, linestyle=(0, (5, 3)), zorder=1)
    ax.set_ylim(lo, hi)
    clean_axes(ax)
    if label_x is not None:
        ax.text(label_x, 90 + (0.35 if va == "bottom" else -0.35), label, fontsize=8, color=MUTED, va=va, ha="left")


def note(ax, text, xy, xytext, ha="center"):
    ax.annotate(text, xy=xy, xytext=xytext, fontsize=8.6, color=INK, ha=ha, va="center", linespacing=1.25,
                arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.8, shrinkA=2, shrinkB=5))
