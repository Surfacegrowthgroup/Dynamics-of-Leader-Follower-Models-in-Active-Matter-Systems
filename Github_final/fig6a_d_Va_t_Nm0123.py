# -*- coding: utf-8 -*-
"""Figure 6(a)-(d): time series of Va for N_m = 0, 1, 2, 3."""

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
FIG_H = 3.10
NMS = (0, 1, 2, 3)


def main():
    d = P.load_data("fig6_Va_t_Nm0123")
    meta = d["meta"]
    P.use_style()

    fig, axes = plt.subplots(2, 2, figsize=(FIG_W, FIG_H), sharex=True,
                             sharey=True, dpi=150)
    fig.set_facecolor("white")
    axes = axes.ravel()

    for k, (ax, nm) in enumerate(zip(axes, NMS)):
        va = d["Nm%d" % nm]
        st = P.NM_STYLE[nm]
        ax.plot(np.arange(len(va)), va, "-", color=st["color"], lw=0.55,
                zorder=3)
        ax.set_xlim(0, meta["T"])
        ax.set_ylim(0.0, 1.05)
        P.style_axes(ax)
        ax.xaxis.set_major_locator(MultipleLocator(2500))
        ax.yaxis.set_major_locator(MultipleLocator(0.25))
        ax.tick_params(which="both", labelsize=7.6, pad=2.0)
        tag = "(a)" if nm == 0 else "(%s)" % chr(ord("a") + nm)
        ax.text(0.045, 0.95, tag, transform=ax.transAxes, ha="left",
                va="top", fontsize=8.8, fontweight="bold")
        ax.text(0.19, 0.95, r"$N_m=%d$" % nm, transform=ax.transAxes,
                ha="left", va="top", fontsize=8.2)

    for ax in axes[2:]:
        ax.set_xlabel(r"$T$", fontsize=9.0)
    for ax in (axes[0], axes[2]):
        ax.set_ylabel(r"$V_a$", fontsize=9.0)

    fig.tight_layout(pad=0.25, w_pad=0.35, h_pad=0.35)
    caption = (
        "FIG. 6. Time evolution of the order parameter $V_a$ for $N=%d$: "
        "(a) $N_m=0$, (b) $N_m=1$, (c) $N_m=2$, and (d) $N_m=3$ at "
        "$R_f=%.1f$ and $\\eta=%.1f$. Each curve is one independent run over "
        "$T=%d$ steps; all time steps are shown. Fixed parameters: $L=%.1f$, "
        "$V=%.1f$, $R=%.1f$."
        % (meta["N"], meta["Rf"], meta["eta"], meta["T"], meta["L"],
           meta["V"], meta["R"])
    )
    P.save_figure(fig, "fig6a_d_Va_t_Nm0123", caption=caption)
    plt.close(fig)


if __name__ == "__main__":
    main()
