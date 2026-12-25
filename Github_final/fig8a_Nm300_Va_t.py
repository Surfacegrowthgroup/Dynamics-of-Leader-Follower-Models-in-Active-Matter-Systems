# -*- coding: utf-8 -*-
"""Figure 8(a): time evolution of Va for N_m = 300 at four noise levels."""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import plot_style as P

FIG_W = 3.40
FIG_H = 2.60
ETA_COLORS = ("#D62728", "#FF7F0E", "#17BECF", "#1F77B4")
LINEWIDTH = 0.75


def main():
    d = P.load_data("fig8a_Nm300_Va_t")
    meta = d["meta"]
    eta = d["eta"]
    mean = d["va_mean"]
    sem = d["va_sem"]
    T = meta["T"]

    P.use_style()
    fig, ax = P.make_fig(ncols=1, height=FIG_H, width=FIG_W)
    t = np.arange(T)
    for ie, e in enumerate(eta):
        color = ETA_COLORS[ie]
        ax.fill_between(t, mean[ie] - sem[ie], mean[ie] + sem[ie],
                        color=color, alpha=0.10, lw=0, zorder=2)
        ax.plot(t, mean[ie], "-", color=color, lw=LINEWIDTH, zorder=3,
                label=r"$\eta=%.2g$" % e)

    ax.set_xlim(0, T)
    ax.set_ylim(0.0, 1.12)
    ax.set_xlabel(r"$T$")
    ax.set_ylabel(r"$V_a$")
    P.style_axes(ax)
    ax.tick_params(which="both", labelsize=8.8, pad=2.5)
    ax.xaxis.set_major_locator(MultipleLocator(5000))
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.text(0.035, 0.96, "(a)", transform=ax.transAxes, ha="left", va="top",
            fontsize=10.0, fontweight="bold")
    ax.legend(loc="lower left", frameon=False, handlelength=1.8,
              labelspacing=0.25, fontsize=7.8, borderaxespad=0.4)

    fig.tight_layout(pad=0.25)
    caption = (
        "FIG. 8(a). Time evolution of the order parameter $V_a$ for "
        "$N_m=%d$ at different noise intensities $\\eta=0.3$, $0.35$, $0.4$, "
        "and $0.45$. Each curve is the average of %d independent runs; shaded "
        "bands are standard errors of the mean. Parameters: $N=%d$, $L=%.1f$, "
        "$V=%.1f$, $R=%.1f$, $R_f=%.1f$, and $T=%d$ steps. All time steps are "
        "shown."
        % (meta["Nm"], meta["reps"], meta["N"], meta["L"], meta["V"],
           meta["R"], meta["Rf"], meta["T"])
    )
    P.save_figure(fig, "fig8a_Nm300_Va_t", caption=caption)
    plt.close(fig)


if __name__ == "__main__":
    main()
