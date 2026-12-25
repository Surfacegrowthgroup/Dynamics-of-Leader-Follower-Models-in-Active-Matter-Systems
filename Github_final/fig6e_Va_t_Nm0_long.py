# -*- coding: utf-8 -*-
"""Figure 6(e): long-time Va series for N_m = 0 at eta = 0.644."""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, ScalarFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import plot_style as P

FIG_W = 3.40
FIG_H = 2.55
COLOR = P.NM_STYLE[0]["color"]
LINEWIDTH = 0.35


def main():
    d = P.load_data("fig6e_Va_t_Nm0_long")
    meta = d["meta"]
    va = np.asarray(d["va"], dtype=float) / float(d["scale"])
    n = len(va)
    t = np.arange(n)

    P.use_style()
    fig, ax = P.make_fig(ncols=1, height=FIG_H, width=FIG_W)
    ax.plot(t, va, "-", color=COLOR, lw=LINEWIDTH, rasterized=True, zorder=3)
    ax.set_xlim(0, n)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel(r"$T$")
    ax.set_ylabel(r"$V_a$")
    P.style_axes(ax)
    ax.tick_params(which="both", labelsize=8.8, pad=2.5)

    ax.xaxis.set_major_locator(MultipleLocator(2_000_000))
    fmt = ScalarFormatter(useMathText=True)
    fmt.set_powerlimits((0, 0))
    ax.xaxis.set_major_formatter(fmt)
    ax.xaxis.get_offset_text().set_fontsize(8.8)

    ax.text(0.04, 0.96, "(e)", transform=ax.transAxes, ha="left", va="top",
            fontsize=10.0, fontweight="bold")

    fig.tight_layout(pad=0.25)
    caption = (
        "FIG. 6(e). Time evolution of the order parameter $V_a$ for $N_m=%d$ "
        "at its critical noise $\\eta=%.3f$ over $T=%s$ simulation steps. "
        "The trajectory switches between the ordered and disordered states. "
        "Parameters: $N=%d$, $L=%.1f$, $V=%.1f$, $R=%.1f$, $R_f=%.1f$. One "
        "independent run is shown; all time steps are plotted."
        % (meta["Nm"], meta["eta"], P.fmt_T(meta["T"]), meta["N"],
           meta["L"], meta["V"], meta["R"], meta["Rf"])
    )
    P.save_figure(fig, "fig6e_Va_t_Nm0_long", caption=caption)
    plt.close(fig)


if __name__ == "__main__":
    main()
