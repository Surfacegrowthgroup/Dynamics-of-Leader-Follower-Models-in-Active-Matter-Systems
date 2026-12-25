# -*- coding: utf-8 -*-
"""Figure 7: order parameter versus noise for several N_m."""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import plot_style as P

SMALL_NMS = (0, 1, 2, 3, 4)
LARGE_NMS = (0, 50, 100, 300)
FIGSIZE = (3.40, 5.30)
MARK_EVERY = 25
INSET_MARK_EVERY = 5
INSET_POS = (0.13, 0.14, 0.30, 0.35)
ZOOM_SMALL = (0.598, 0.648, 0.05, 1.00)
ZOOM_LARGE = (0.44, 0.66, 0.05, 1.00)


def draw_curve(ax, d, nm, label=False, markers=True, markevery=1, ms=3.0):
    idx = int(np.where(d["nms"] == nm)[0][0])
    eta, va, err = d["eta"][idx], d["mean"][idx], d["sem"][idx]
    st = P.NM_STYLE[nm]
    ax.plot(eta, va, "-", lw=1.0, color=st["color"], zorder=3)
    ax.fill_between(eta, va - err, va + err, color=st["color"],
                    alpha=0.15, lw=0, zorder=2)
    if markers:
        ax.plot(eta[::markevery], va[::markevery], st["marker"], ms=ms,
                mew=0.45, mfc="white", mec=st["color"], zorder=4)
    if label:
        ax.plot([], [], "-", color=st["color"], lw=1.1,
                marker=st["marker"], ms=3.4, mfc="white", mec=st["color"],
                label=st["label"])
    return eta, va, err


def finish_axes(ax, tag=None, ylim=(0.0, 1.05)):
    ax.set_xlabel(r"$\eta$")
    ax.set_ylabel(r"$\langle V_a\rangle$")
    ax.set_ylim(*ylim)
    P.style_axes(ax)
    if tag is not None:
        P.panel_label(ax, tag, x=0.04, y=0.95, fontsize=10.5)


def add_inset(ax, d, nms, zoom):
    x0, x1, y0, y1 = zoom
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                           ec="0.55", lw=0.55, ls=(0, (2.5, 2.5)), zorder=1))
    ax_in = ax.inset_axes(list(INSET_POS))
    for nm in nms:
        draw_curve(ax_in, d, nm, markevery=INSET_MARK_EVERY, ms=2.1)
    ax_in.set_xlim(x0, x1)
    ax_in.set_ylim(y0, y1)
    ax_in.tick_params(which="both", labelsize=6.4, pad=1.2,
                      direction="in", top=True, right=True)
    for side in ("top", "right", "bottom", "left"):
        ax_in.spines[side].set_linewidth(0.65)
    ax_in.set_facecolor("white")
    ax_in.patch.set_alpha(0.97)
    return ax_in


def draw_panel(ax, d, nms, zoom, tag):
    for nm in nms:
        eta, va, err = draw_curve(ax, d, nm, label=True,
                                  markevery=MARK_EVERY, ms=3.0)
        print("  %s Nm=%-4d %3d eta points" % (tag, nm, len(eta)))
    ax.set_xlim(0.0, 1.0)
    finish_axes(ax, tag=tag)
    ax.legend(loc="upper right", handlelength=2.0, labelspacing=0.24,
              fontsize=7.8, borderaxespad=0.35)

    idx = [int(np.where(d["nms"] == nm)[0][0]) for nm in nms]
    ts = [int(d["T"][i]) for i in idx]
    n_used = max(int(d["nrep"][i].max()) for i in idx)
    if len(set(ts)) == 1:
        note = (r"$N=100$" + "\n" + r"$T=$" + r"$" + P.fmt_T(ts[0]) + r"$"
                + "\n" + r"reps $=%d$" % n_used)
    else:
        note = (r"$N=100$" + "\n" + r"$T=$" + r"$" + P.fmt_T(min(ts)) + r"$"
                + "–" + r"$" + P.fmt_T(max(ts)) + r"$"
                + "\n" + r"reps $=%d$" % n_used)
    ax.text(0.975, 0.20, note, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=7.4, color=P.GRAY, linespacing=1.25,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.88))

    add_inset(ax, d, nms, zoom)


def main():
    d = P.load_data("fig7_Va_eta_curves")
    P.use_style()
    fig, axes = plt.subplots(2, 1, figsize=FIGSIZE, dpi=150, sharex=True)
    fig.set_facecolor("white")
    ax_a, ax_b = axes

    draw_panel(ax_a, d, SMALL_NMS, ZOOM_SMALL, "(a)")
    draw_panel(ax_b, d, LARGE_NMS, ZOOM_LARGE, "(b)")
    ax_a.set_xlabel("")

    fig.tight_layout(pad=0.25, w_pad=0.6)
    caption = (
        "FIG. 7. The order parameter $\\langle V_a\\rangle$ as a function of "
        "the noise intensity $\\eta$ for different values of the maximum number "
        "of followers per leader $N_m$. (a) $N_m=0,1,2,3,4$ and (b) "
        "$N_m=0,50,100,300$. The insets show enlarged views of the regions "
        "marked by the dashed boxes. Symbols mark every 25th data point; "
        "shaded bands are standard errors of the mean over three independent "
        "runs. Fixed parameters: $N=100$, $L=3.3$, $V=0.1$, $R=1.0$, $R_f=0.1$."
    )
    P.save_figure(fig, "fig7_Va_eta_multi", caption=caption)
    plt.close(fig)


if __name__ == "__main__":
    main()
