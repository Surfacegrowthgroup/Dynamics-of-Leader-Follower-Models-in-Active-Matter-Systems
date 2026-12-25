# -*- coding: utf-8 -*-
"""Figure 8(b): Binder cumulant versus noise for four N_m values."""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import plot_style as P

FIGSIZE = (3.40, 2.85)
MARK_EVERY = 25
ZOOM = (0.48, 0.66, -0.40, 0.72)
INSET_POS = (0.14, 0.14, 0.32, 0.36)
U_ORDER, U_DISORDER = 2.0 / 3.0, 1.0 / 3.0


def plot_binder(ax, d, nm, label=False, show_err=True, ms=2.8, lw=1.0,
                markevery=25):
    idx = int(np.where(d["nms"] == nm)[0][0])
    eta, u, err = d["eta"][idx], d["mean"][idx], d["sem"][idx]
    st = P.NM_STYLE[nm]
    ax.plot(eta, u, "-", lw=lw, color=st["color"], zorder=2)
    if show_err:
        ax.errorbar(eta, u, yerr=err, fmt="none", ecolor=st["color"],
                    elinewidth=0.4, capsize=1.1,
                    errorevery=max(1, markevery), zorder=2)
    idx_m = np.arange(0, len(eta), max(1, markevery))
    ax.plot(eta[idx_m], u[idx_m], st["marker"], ms=ms, mew=0.35, mfc="white",
            mec=st["color"], zorder=3,
            label=st["label"] if label else None)
    return eta, u, err


def main():
    d = P.load_data("fig8b_binder_curves")
    P.use_style()
    fig, ax = P.make_fig(1, height=FIGSIZE[1], width=FIGSIZE[0])

    for nm in (0, 50, 100, 300):
        eta, u, err = plot_binder(ax, d, nm, label=True, show_err=True,
                                  markevery=MARK_EVERY)
        print("  Nm=%-4d G_min=%.4f at eta=%.3f"
              % (nm, np.nanmin(u), eta[np.nanargmin(u)]))

    ax.axhline(U_ORDER, color="0.55", lw=0.65, ls=(0, (4, 2)), zorder=1)
    ax.axhline(U_DISORDER, color="0.55", lw=0.65, ls=(0, (1, 1.5)), zorder=1)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-1.05, 0.82)
    ax.set_xlabel(r"$\eta$")
    ax.set_ylabel(r"$G$")
    P.style_axes(ax)
    ax.text(0.04, 0.96, "(b)", transform=ax.transAxes, ha="left", va="top",
            fontsize=10.0, fontweight="bold")
    P.ref_labels(ax, U_ORDER, U_DISORDER, side="split")
    ax.legend(loc="center right", handlelength=1.8, labelspacing=0.22,
              fontsize=7.4, borderaxespad=0.35)

    ts = [int(t) for t in d["T"]]
    n_used = max(int(d["nrep"][i].max()) for i in range(len(ts)))
    note = (r"$N=100$" + "\n" + r"$T=$" + r"$" + P.fmt_T(min(ts)) + r"$"
            + "–" + r"$" + P.fmt_T(max(ts)) + r"$"
            + "\n" + r"reps $=%d$" % n_used)
    ax.text(0.975, 0.04, note, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=7.2, color=P.GRAY, linespacing=1.25,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.88))

    ax.add_patch(Rectangle((ZOOM[0], ZOOM[2]), ZOOM[1] - ZOOM[0],
                           ZOOM[3] - ZOOM[2], fill=False,
                           ec="0.55", lw=0.55, ls=(0, (2.5, 2.5)), zorder=1))
    ax_in = ax.inset_axes(list(INSET_POS))
    for nm in (0, 50, 100, 300):
        plot_binder(ax_in, d, nm, show_err=False, ms=2.0, lw=0.85,
                    markevery=8)
    ax_in.set_xlim(ZOOM[0], ZOOM[1])
    ax_in.set_ylim(ZOOM[2], ZOOM[3])
    ax_in.axhline(U_ORDER, color="0.55", lw=0.55, ls=(0, (4, 2)), zorder=1)
    ax_in.axhline(U_DISORDER, color="0.55", lw=0.55, ls=(0, (1, 1.5)), zorder=1)
    ax_in.tick_params(which="both", labelsize=6.4, pad=1.2,
                      direction="in", top=True, right=True)
    for side in ("top", "right", "bottom", "left"):
        ax_in.spines[side].set_linewidth(0.65)
    ax_in.set_facecolor("white")
    ax_in.patch.set_alpha(0.97)

    fig.tight_layout(pad=0.25)
    caption = (
        "FIG. 8(b). Binder cumulant $G(\\eta)=1-\\langle V_a^4\\rangle/"
        "(3\\langle V_a^2\\rangle^2)$ as a function of $\\eta$ for $N_m=0$, "
        "$50$, $100$, and $300$. The dashed and dotted lines mark $G=2/3$ and "
        "$G=1/3$, respectively. The inset shows an enlarged view of the region "
        "marked by the dashed box. Data are steady-state averages over "
        "$t\\geq T_0$ and three independent runs; error bars are standard "
        "errors of the mean. Fixed parameters: $N=100$, $L=3.3$, $V=0.1$, "
        "$R=1.0$, $R_f=0.1$."
    )
    P.save_figure(fig, "fig8b_Binder_eta_multi", caption=caption)
    plt.close(fig)


if __name__ == "__main__":
    main()
