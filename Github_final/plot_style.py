# -*- coding: utf-8 -*-
"""Shared plotting style and data helpers for the paper figures."""

import os
import json

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
OUT_DIR = os.path.join(HERE, "output")

COL_WIDTH = 3.40
DBL_WIDTH = 6.75

# Okabe-Ito colour-blind-safe palette
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7",
          "#E69F00", "#56B4E9", "#8C564B", "#7F7F7F"]
MARKERS = ["o", "s", "^", "v", "D", "<", ">", "p"]
GRAY = "#4D4D4D"

# Fixed colour and marker for each N_m
NM_STYLE = {
    0:   dict(color="#0072B2", marker="o", label=r"$N_m=0$"),
    1:   dict(color="#D55E00", marker="s", label=r"$N_m=1$"),
    2:   dict(color="#009E73", marker="^", label=r"$N_m=2$"),
    3:   dict(color="#CC79A7", marker="v", label=r"$N_m=3$"),
    4:   dict(color="#E69F00", marker="D", label=r"$N_m=4$"),
    50:  dict(color="#D55E00", marker="s", label=r"$N_m=50$"),
    100: dict(color="#009E73", marker="^", label=r"$N_m=100$"),
    200: dict(color="#CC79A7", marker="v", label=r"$N_m=200$"),
    300: dict(color="#E69F00", marker="D", label=r"$N_m=300$"),
    400: dict(color="#56B4E9", marker="<", label=r"$N_m=400$"),
    500: dict(color="#8C564B", marker=">", label=r"$N_m=500$"),
}

PRE_RC = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "Nimbus Roman No9 L",
                   "TeX Gyre Termes", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,

    "font.size": 9.5,
    "axes.labelsize": 10.5,
    "axes.titlesize": 10.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "legend.title_fontsize": 8.5,
    "axes.labelpad": 3.0,

    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.size": 4.0,
    "ytick.major.size": 4.0,
    "xtick.minor.size": 2.0,
    "ytick.minor.size": 2.0,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.minor.width": 0.6,
    "ytick.minor.width": 0.6,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "xtick.major.pad": 3.0,
    "ytick.major.pad": 3.0,

    "axes.linewidth": 0.9,
    "lines.linewidth": 1.1,
    "lines.markersize": 4.0,
    "lines.markeredgewidth": 0.6,
    "patch.linewidth": 0.6,
    "errorbar.capsize": 2.0,

    "legend.frameon": False,
    "legend.handlelength": 2.0,
    "legend.handletextpad": 0.55,
    "legend.labelspacing": 0.32,
    "legend.borderaxespad": 0.35,
    "legend.columnspacing": 1.2,

    "figure.dpi": 150,
    "figure.facecolor": "white",
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.formatter.use_mathtext": True,
    "axes.formatter.limits": (-3, 3),
}


def use_style():
    mpl.rcParams.update(PRE_RC)


def ensure_dirs():
    os.makedirs(OUT_DIR, exist_ok=True)


def style_axes(ax):
    """Inward ticks on all four sides and uniform spine width."""
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_linewidth(0.9)
        ax.spines[side].set_color("black")
    ax.tick_params(which="both", direction="in", top=True, right=True)
    return ax


def make_fig(ncols=1, height=2.55, width=None):
    width = (COL_WIDTH * ncols) if width is None else width
    fig, axes = plt.subplots(1, ncols, figsize=(width, height), dpi=150, squeeze=False)
    fig.set_facecolor("white")
    axes = axes[0]
    return fig, (axes[0] if ncols == 1 else axes)


def save_figure(fig, name, caption=None):
    """Save output/<name>.pdf and .png, and optionally <name>.caption.txt."""
    ensure_dirs()
    stem = os.path.join(OUT_DIR, name)
    pdf, png = stem + ".pdf", stem + ".png"
    fig.savefig(pdf)
    fig.savefig(png)
    if caption:
        with open(stem + ".caption.txt", "w", encoding="utf-8") as f:
            f.write(caption.strip() + "\n")
    print("saved: " + pdf)
    return pdf, png


def load_data(name):
    """Load data/<name>.npz; the 'meta' entry is returned as a dict."""
    path = os.path.join(DATA_DIR, name + ".npz")
    with np.load(path, allow_pickle=True) as z:
        out = {k: z[k] for k in z.files}
    if "meta" in out:
        out["meta"] = json.loads(str(out["meta"]))
    return out


def fmt_T(T):
    """Format a step count as 2x10^6 or 10^7."""
    if T is None:
        return "?"
    T = int(T)
    if T < 10_000:
        return "%d" % T
    mant, exp = ("%.0e" % T).split("e")
    exp = int(exp)
    if mant == "1":
        return r"10^{%d}" % exp
    return r"%s\times10^{%d}" % (mant, exp)


def panel_label(ax, text, x=0.04, y=0.96, fontsize=10.5):
    ax.text(x, y, text, transform=ax.transAxes, ha="left", va="top",
            fontsize=fontsize, fontweight="bold")


def param_note(ax, text, loc="upper right", fontsize=8, color=GRAY,
               dx=0.035, dy=0.045, bbox=False):
    table = {"upper right": ("right", "top"), "upper left": ("left", "top"),
             "lower right": ("right", "bottom"), "lower left": ("left", "bottom"),
             "center right": ("right", "center"), "center left": ("left", "center"),
             "upper center": ("center", "top"), "lower center": ("center", "bottom")}
    if loc not in table:
        raise ValueError("param_note: unknown loc=%r" % (loc,))
    h = table[loc]
    xx = 1 - dx if h[0] == "right" else dx
    if h[0] == "center":
        xx = 0.5
    if h[1] == "center":
        yy = 0.5
    else:
        yy = 1 - dy if h[1] == "top" else dy
    kw = dict(transform=ax.transAxes, ha=h[0], va=h[1],
              fontsize=fontsize, color=color, linespacing=1.25)
    if bbox:
        kw["bbox"] = dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85)
    ax.text(xx, yy, text, **kw)


def ref_labels(ax, u_order=2.0 / 3.0, u_disorder=1.0 / 3.0,
               side="left", fontsize=8, color="0.40"):
    def _put(x, y, text, ha, va):
        ax.text(x, y, text, transform=ax.get_yaxis_transform(),
                ha=ha, va=va, fontsize=fontsize, color=color,
                bbox=dict(boxstyle="round,pad=0.12", fc="white",
                          ec="none", alpha=0.85))

    if side == "split":
        _put(0.985, u_order, r"$2/3$", "right", "bottom")
        _put(0.015, u_disorder, r"$1/3$", "left", "bottom")
        return
    x = 0.015 if side == "left" else 0.985
    ha = "left" if side == "left" else "right"
    _put(x, u_order, r"$2/3$", ha, "top")
    _put(x, u_disorder, r"$1/3$", ha, "bottom" if side == "left" else "top")
