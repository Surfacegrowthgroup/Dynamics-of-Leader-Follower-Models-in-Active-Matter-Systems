# -*- coding: utf-8 -*-
"""Figures 3-5: convergence time of the modified Vicsek model.

The convergence time is the first time step at which Va reaches 0.9999. Runs
that do not converge within T_max are recorded at T_max - 1 and drawn with
open symbols. Figure 3 and Figure 4 use N_m = 25; Figure 5 scans N_m = 0..14.
"""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import plot_style as P

THRESHOLD = 0.9999

CONV_COLORS = {50: "#D62728", 100: "#FF7F0E", 150: "#17BECF"}
CONV_MARKERS = {50: "o", 100: "^", 150: "v"}
FIG_W = 3.40
FIG_H = 2.60


def stats(tc, T):
    """Return mean, standard error and fraction of converged runs."""
    hit = tc >= 0
    vals = np.where(hit, tc, T - 1).astype(float)
    mean = vals.mean(axis=-1)
    sem = vals.std(axis=-1, ddof=1) / np.sqrt(vals.shape[-1])
    hit_frac = hit.mean(axis=-1)
    return mean, sem, hit_frac


def plot_conv(xs, tc, T, xlabel, name, caption, show_censored=False):
    P.use_style()
    fig, ax = P.make_fig(ncols=1, height=FIG_H, width=FIG_W)
    any_censored = False
    for iN, N in enumerate([50, 100, 150]):
        mean, sem, hit_frac = stats(tc[iN], T)
        color = CONV_COLORS[N]
        marker = CONV_MARKERS[N]
        ax.errorbar(xs, mean, yerr=sem, fmt=marker + "-", color=color,
                    lw=1.0, ms=3.2, mfc=color, mec="white", mew=0.35,
                    capsize=1.2, elinewidth=0.4, label="N=%d" % N, zorder=3)
        if show_censored:
            censored = hit_frac < 1.0 - 1e-12
            if np.any(censored):
                any_censored = True
                ax.plot(xs[censored], mean[censored], marker, ms=3.6,
                        mfc="white", mec=color, mew=0.7, ls="none", zorder=4)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"$T_c$")
    P.style_axes(ax)
    ax.tick_params(which="both", labelsize=8.8, pad=2.5)
    if show_censored and any_censored:
        ax.plot([], [], "o", ms=3.4, mfc="white", mec="0.45", mew=0.7,
                ls="none", label=r"$T_c$ capped at $T_{\max}$")
    legend_loc = "upper left" if xlabel == r"$N_m$" else "upper right"
    ax.legend(loc=legend_loc, frameon=False, handlelength=1.8,
              labelspacing=0.25, fontsize=7.8, borderaxespad=0.4)
    fig.tight_layout(pad=0.25)
    P.save_figure(fig, name, caption=caption)
    plt.close(fig)


def main():
    d = P.load_data("fig3_5_convergence")
    meta = d["meta"]

    tc = d["Tc_R"]
    capt = (
        "FIG. 3. The convergence time $T_c$ as a function of the perception "
        "radius $R$ for $N_m=25$ at zero noise. Different symbols denote "
        "$N=50$, $100$, and $150$ leaders. Fixed parameters: $L=3.3$, "
        "$V=0.1$, $R_f=0.1$, $T=%d$. Each point is the mean of %d independent "
        "runs and error bars are standard errors of the mean. Runs that do not "
        "reach $V_a\\geq%.4f$ within $T$ steps are recorded at $T_c=T-1$ and "
        "shown with open symbols."
        % (meta["T_R"], meta["reps_R"], THRESHOLD)
    )
    plot_conv(d["R"], tc, meta["T_R"], r"$R$", "fig3_Tc_R", capt,
              show_censored=True)

    tc = d["Tc_Rf"]
    capt = (
        "FIG. 4. The convergence time $T_c$ as a function of the follower radius "
        "$R_f$ for $R=1$ and $N_m=25$ at zero noise. Different symbols denote "
        "$N=50$, $100$, and $150$ leaders. Fixed parameters: $L=3.3$, "
        "$V=0.1$, $T=%d$. Each point is the mean of %d independent runs and "
        "error bars are standard errors of the mean."
        % (meta["T_Rf"], meta["reps_Rf"])
    )
    plot_conv(d["Rf"], tc, meta["T_Rf"], r"$R_f$", "fig4_Tc_Rf", capt,
              show_censored=True)

    tc = d["Tc_Nm"]
    capt = (
        "FIG. 5. The convergence time $T_c$ as a function of the maximum number "
        "of followers per leader $N_m$ for $R=1$, $R_f=0.1$, and zero noise. "
        "Different symbols denote $N=50$, $100$, and $150$ leaders. Fixed "
        "parameters: $L=3.3$, $V=0.1$, $T=%d$. Each point is the mean of %d "
        "independent runs and error bars are standard errors of the mean."
        % (meta["T_Nm"], meta["reps_Nm"])
    )
    plot_conv(d["Nm"], tc, meta["T_Nm"], r"$N_m$", "fig5_Tc_Nm", capt,
              show_censored=False)


if __name__ == "__main__":
    main()
