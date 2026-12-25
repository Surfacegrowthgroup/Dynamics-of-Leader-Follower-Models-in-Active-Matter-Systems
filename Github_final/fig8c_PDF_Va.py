# -*- coding: utf-8 -*-
"""Figure 8(c): P(Va) at the critical noise for four N_m values."""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import plot_style as P

FIGSIZE = (3.40, 2.55)
MARK_EVERY = 4


def main():
    d = P.load_data("fig8c_pdf_curves")
    P.use_style()
    nms = [int(n) for n in d["nms"]]
    centers = d["centers"]
    pdf = d["pdf"]

    fig, ax = P.make_fig(1, height=FIGSIZE[1], width=FIGSIZE[0])
    for i, nm in enumerate(nms):
        st = P.NM_STYLE[nm]
        label = r"$N_m=%d$ ($\eta_c=%.3f$)" % (nm, d["eta_c"][i])
        ax.plot(centers, pdf[i], "-", lw=1.0, color=st["color"], zorder=3,
                label=label)
        ax.plot(centers[::MARK_EVERY], pdf[i][::MARK_EVERY], st["marker"],
                ms=2.4, mew=0.0, color=st["color"], zorder=4)
        print("  Nm=%-4d eta_c=%.3f P_max=%.3f"
              % (nm, d["eta_c"][i], pdf[i].max()))

    ax.set_xlabel(r"$V_a$")
    ax.set_ylabel(r"$P(V_a)$")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, None)
    P.style_axes(ax)
    ax.text(0.04, 0.96, "(c)", transform=ax.transAxes, ha="left", va="top",
            fontsize=10.0, fontweight="bold")
    ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.88),
              handlelength=1.8, labelspacing=0.22,
              fontsize=7.4, borderaxespad=0.35)

    meta = d["meta"]
    P.param_note(ax, r"$N=100$" + "\n" + r"$T=$" + r"$2\times10^{6}$"
                 + "\n" + r"$\Delta V_a=%.2f$" % 0.01 + "\n"
                 + r"$t_0=%d$" % meta["T0"],
                 loc="center right", fontsize=7.2, bbox=True)

    fig.tight_layout(pad=0.25)
    caption = (
        "FIG. 8(c). Probability distribution $P(V_a)$ of the instantaneous "
        "order parameter at the corresponding critical noise $\\eta_c$ for "
        "$N_m=0$, $50$, $100$, and $300$. The critical noise is defined by "
        "$\\langle V_a\\rangle(\\eta_c)=0.5$. Data are pooled from three "
        "independent runs with $T=2\\times10^6$ steps each ($t_0=%d$ transient "
        "discarded); bin width $\\Delta V_a=0.01$. Fixed parameters: $N=100$, "
        "$L=3.3$, $V=0.1$, $R=1.0$, $R_f=0.1$."
        % meta["T0"]
    )
    P.save_figure(fig, "fig8c_PDF_Va", caption=caption)
    plt.close(fig)


if __name__ == "__main__":
    main()
