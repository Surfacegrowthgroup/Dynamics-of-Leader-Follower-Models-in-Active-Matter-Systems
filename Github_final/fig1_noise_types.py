# -*- coding: utf-8 -*-
"""Figure 1: order parameter versus noise for vector and angular noise."""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import plot_style as P

COL_VEC = "#D55E00"
COL_ANG = "#0072B2"


def main():
    d = P.load_data("fig1_noise_types")
    eta = d["eta"]
    vmean, vsem = d["vector_mean"], d["vector_sem"]
    amean, asem = d["angular_mean"], d["angular_sem"]
    meta = d["meta"]

    P.use_style()
    fig, ax = P.make_fig(1, height=2.65, width=P.COL_WIDTH)

    ax.fill_between(eta, vmean - vsem, vmean + vsem, color=COL_VEC,
                    alpha=0.18, lw=0, zorder=2)
    ax.fill_between(eta, amean - asem, amean + asem, color=COL_ANG,
                    alpha=0.18, lw=0, zorder=2)
    ax.plot(eta, vmean, "-", color=COL_VEC, lw=1.0, zorder=3)
    ax.plot(eta, amean, "-", color=COL_ANG, lw=1.0, zorder=3)
    ax.plot(eta, vmean, "o", color=COL_VEC, ms=3.4, mec="white", mew=0.4,
            zorder=4, label="Vector noise")
    ax.plot(eta, amean, "s", color=COL_ANG, ms=3.4, mec="white", mew=0.4,
            zorder=4, label="Angular noise")

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel(r"$\eta$")
    ax.set_ylabel(r"$V_a$")
    P.style_axes(ax)
    ax.legend(loc="upper right", handlelength=1.8, labelspacing=0.25,
              fontsize=8.2, borderaxespad=0.4)

    fig.tight_layout(pad=0.25)
    caption = (
        "FIG. 1. The order parameter $V_a$ as a function of the noise intensity "
        "$\\eta$ for angular (scalar) noise and vector noise in the standard "
        "Vicsek model. Squares correspond to angular noise and circles to vector "
        "noise. Data are averages over %d independent runs with $N=%d$, "
        "$L=%.1f$, $V=%.1f$, $R=%.1f$, $T=%d$ steps, and the noise grid "
        "$\\eta=0.01, 0.03, \\ldots, 0.99$; shaded bands are standard errors of "
        "the mean. Periodic boundary conditions are used."
        % (meta["reps"], meta["N"], meta["L"], meta["V"], meta["R"], meta["T"])
    )
    P.save_figure(fig, "fig1_noise_types", caption=caption)
    plt.close(fig)


if __name__ == "__main__":
    main()
