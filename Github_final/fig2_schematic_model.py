# -*- coding: utf-8 -*-
"""Figure 2: schematic of the leader-follower family unit.

Generates the two-panel unit schematic and the family-structure schematic.
All elements are vector graphics; no simulation data are required.
"""

import os
import sys
from math import erf, sqrt

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import plot_style as P

C_LEADER = "#0072B2"
C_FOLLOWER = "#D55E00"
C_ORDINARY = "#7F7F7F"
C_SEARCH = "#009E73"
C_NOISE = "#CC79A7"
C_R = "0.45"
C_RF = "0.25"


def arrow(ax, x0, y0, x1, y1, color, lw=1.6, ms=11, ls="-", z=5, alpha=1.0):
    ax.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=ms,
        color=color, lw=lw, ls=ls, alpha=alpha, zorder=z,
        shrinkA=0, shrinkB=0, joinstyle="miter"))


def particle(ax, x, y, color, size=0.11, z=6):
    ax.add_patch(Circle((x, y), size, facecolor=color, edgecolor="white",
                        lw=0.5, zorder=z))


def panel_a(ax):
    ax.set_xlim(-1.5, 4.5)
    ax.set_ylim(-0.2, 4.05)
    ax.set_aspect("equal")
    ax.axis("off")

    lx, ly = 0.5, 1.55
    fx, fy = 3.35, 2.55
    R, Rf = 1.50, 0.42
    ang = np.arctan2(fy - ly, fx - lx)

    ax.add_patch(Circle((lx, ly), R, fill=False, ls=(0, (5, 2.5)),
                        lw=0.8, ec=C_R, zorder=1))
    ax.add_patch(Circle((lx, ly), Rf, fill=False, ls=(0, (1, 1.8)),
                        lw=0.9, ec=C_RF, zorder=2))
    ax.text(lx + R * np.cos(np.deg2rad(55)), ly + R * np.sin(np.deg2rad(55)),
            r"$R$", fontsize=9, color=C_R, ha="left", va="bottom")
    ax.text(lx + Rf * np.cos(np.deg2rad(-55)), ly + Rf * np.sin(np.deg2rad(-55)),
            r"$R_f$", fontsize=9, color=C_RF, ha="left", va="top")

    arrow(ax, lx, ly, fx, fy, "0.15", lw=0.9, ms=8, ls=(0, (3, 2)), z=3)
    ax.text(0.5 * (lx + fx) + 0.05, 0.5 * (ly + fy) + 0.18,
            r"$\vec r_{Ii}$", fontsize=10, ha="left", va="bottom")
    ax.text(0.5 * (lx + fx) + 0.05, 0.5 * (ly + fy) - 0.22,
            r"$|\vec r_{Ii}|>R$", fontsize=8, color="0.35", ha="left", va="top")

    particle(ax, lx, ly, C_LEADER, 0.13)
    particle(ax, fx, fy, C_FOLLOWER, 0.085)
    ax.text(lx - 0.55, ly - 0.10, r"Leader $I$", fontsize=9, color=C_LEADER,
            ha="center", va="top")
    ax.text(fx + 0.05, fy + 0.22, r"Follower $i$", fontsize=9, color=C_FOLLOWER,
            ha="left", va="bottom")

    arrow(ax, lx + 0.14 * np.cos(ang), ly + 0.14 * np.sin(ang),
          lx + 0.95 * np.cos(ang), ly + 0.95 * np.sin(ang),
          C_SEARCH, lw=1.8, ms=12, z=6)
    arrow(ax, fx - 0.10 * np.cos(ang), fy - 0.10 * np.sin(ang),
          fx - 0.95 * np.cos(ang), fy - 0.95 * np.sin(ang),
          C_SEARCH, lw=1.8, ms=12, z=6)

    nang = ang + np.deg2rad(70)
    arrow(ax, lx + 0.95 * np.cos(ang), ly + 0.95 * np.sin(ang),
          lx + 0.95 * np.cos(ang) + 0.38 * np.cos(nang),
          ly + 0.95 * np.sin(ang) + 0.38 * np.sin(nang),
          C_NOISE, lw=1.2, ms=9, ls=(0, (2, 1.5)), z=7)
    ax.text(lx + 0.95 * np.cos(ang) + 0.45 * np.cos(nang),
            ly + 0.95 * np.sin(ang) + 0.45 * np.sin(nang),
            r"$\eta e^{i\xi_I}$", fontsize=8, color=C_NOISE,
            ha="left", va="center")
    arrow(ax, fx - 0.95 * np.cos(ang), fy - 0.95 * np.sin(ang),
          fx - 0.95 * np.cos(ang) - 0.30 * np.cos(nang),
          fy - 0.95 * np.sin(ang) - 0.30 * np.sin(nang),
          C_NOISE, lw=1.2, ms=9, ls=(0, (2, 1.5)), z=7)

    ax.text(-1.35, 3.95, r"(a) Disconnected: $C_{Ii}=0$", fontsize=10.5,
            fontweight="bold", ha="left", va="top")
    ax.text(-1.35, 3.62, r"mutual search (bidirectional)", fontsize=8.5,
            color="0.30", ha="left", va="top")


def panel_b(ax):
    ax.set_xlim(-1.5, 4.5)
    ax.set_ylim(-0.2, 4.05)
    ax.set_aspect("equal")
    ax.axis("off")

    lx, ly = 1.0, 1.55
    fx, fy = 1.32, 1.72
    R, Rf = 1.55, 0.45

    ax.add_patch(Circle((lx, ly), R, fill=False, ls=(0, (5, 2.5)),
                        lw=0.8, ec=C_R, zorder=1))
    ax.add_patch(Circle((lx, ly), Rf, fill=False, ls=(0, (1, 1.8)),
                        lw=0.9, ec=C_RF, zorder=2))
    ax.text(lx + R * np.cos(np.deg2rad(60)), ly + R * np.sin(np.deg2rad(60)),
            r"$R$", fontsize=9, color=C_R, ha="left", va="bottom")
    ax.text(lx + Rf * np.cos(np.deg2rad(-60)), ly + Rf * np.sin(np.deg2rad(-60)),
            r"$R_f$", fontsize=9, color=C_RF, ha="left", va="top")

    neigh = [(0.15, 2.55, 70), (1.95, 2.65, 55), (2.55, 2.05, 40),
             (0.35, 0.55, 65), (1.55, 0.45, 50)]
    for x, y, deg in neigh:
        particle(ax, x, y, C_ORDINARY, 0.075, z=5)
        a = np.deg2rad(deg)
        arrow(ax, x, y, x + 0.45 * np.cos(a), y + 0.45 * np.sin(a),
              C_ORDINARY, lw=1.0, ms=8, z=5)

    particle(ax, 0.42, 0.95, C_FOLLOWER, 0.070, z=5)

    particle(ax, lx, ly, C_LEADER, 0.12)
    particle(ax, fx, fy, C_FOLLOWER, 0.080)
    ax.text(lx - 0.55, ly - 0.10, r"Leader $I$", fontsize=9, color=C_LEADER,
            ha="center", va="top")
    ax.annotate(r"Follower $i$", xy=(fx + 0.10, fy - 0.08), xytext=(1.80, 1.15),
                fontsize=9, color=C_FOLLOWER, ha="left", va="bottom",
                arrowprops=dict(arrowstyle="-", color=C_FOLLOWER, lw=0.55,
                                alpha=0.85, shrinkA=2, shrinkB=1))

    la = np.deg2rad(58)
    arrow(ax, lx + 0.13 * np.cos(la), ly + 0.13 * np.sin(la),
          lx + 0.95 * np.cos(la), ly + 0.95 * np.sin(la),
          C_LEADER, lw=1.8, ms=12, z=6)
    ax.text(lx + 0.98 * np.cos(la), ly + 0.98 * np.sin(la),
            r"$\theta_I^{t+1}$", fontsize=9, color=C_LEADER, ha="left", va="bottom")

    fa = np.deg2rad(10)
    arrow(ax, fx, fy, fx + 0.70 * np.cos(fa), fy + 0.70 * np.sin(fa),
          C_FOLLOWER, lw=1.3, ms=10, z=6)
    ax.text(fx + 0.80 * np.cos(fa), fy + 0.80 * np.sin(fa) - 0.10,
            r"$\theta_i^{t}$", fontsize=8.5, color=C_FOLLOWER, ha="left", va="top")
    arrow(ax, fx, fy, fx + 0.70 * np.cos(la), fy + 0.70 * np.sin(la),
          C_LEADER, lw=1.1, ms=9, ls=(0, (2, 1.5)), z=6)
    ra = np.deg2rad(42)
    arrow(ax, fx, fy, fx + 0.95 * np.cos(ra), fy + 0.95 * np.sin(ra),
          "#D62728", lw=1.8, ms=12, z=7)
    ax.text(fx + 0.98 * np.cos(ra), fy + 0.98 * np.sin(ra) + 0.06,
            r"$\theta_i^{t+1}$", fontsize=9, color="#D62728", ha="left", va="bottom")

    nang = ra + np.deg2rad(75)
    arrow(ax, fx + 0.95 * np.cos(ra), fy + 0.95 * np.sin(ra),
          fx + 0.95 * np.cos(ra) + 0.32 * np.cos(nang),
          fy + 0.95 * np.sin(ra) + 0.32 * np.sin(nang),
          C_NOISE, lw=1.2, ms=9, ls=(0, (2, 1.5)), z=7)
    ax.text(fx + 0.95 * np.cos(ra) + 0.38 * np.cos(nang),
            fy + 0.95 * np.sin(ra) + 0.38 * np.sin(nang),
            r"$\eta e^{i\xi_i}$", fontsize=8, color=C_NOISE, ha="left", va="center")

    ax.text(-1.35, 3.95, r"(b) Connected: $C_{Ii}=1$", fontsize=10.5,
            fontweight="bold", ha="left", va="top")
    ax.text(-1.35, 3.62, r"alignment within the family unit", fontsize=8.5,
            color="0.30", ha="left", va="top")


def make_unit_schematic():
    P.use_style()
    fig, axes = plt.subplots(2, 1, figsize=(3.40, 5.60), dpi=150)
    fig.set_facecolor("white")
    panel_a(axes[0])
    panel_b(axes[1])

    handles = [
        Line2D([0], [0], color=C_LEADER, lw=1.8, marker=r"$\rightarrow$",
               markersize=9, label="leader"),
        Line2D([0], [0], color=C_FOLLOWER, lw=0, marker="o", markersize=5,
               label="follower"),
        Line2D([0], [0], color=C_ORDINARY, lw=0, marker="o", markersize=4,
               label="ordinary particle"),
        Line2D([0], [0], color=C_SEARCH, lw=1.6, label="search direction"),
        Line2D([0], [0], color=C_R, lw=0.8, ls=(0, (5, 2.5)),
               label=r"perception radius $R$"),
        Line2D([0], [0], color=C_RF, lw=0.9, ls=(0, (1, 1.8)),
               label=r"follower radius $R_f$"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               fontsize=7.2, handlelength=2.0, columnspacing=1.0,
               labelspacing=0.35, bbox_to_anchor=(0.5, 0.005))
    fig.tight_layout(pad=0.25, rect=(0, 0.13, 1, 0.99))

    caption = (
        "FIG. 2. Schematic of a family unit and the bidirectional search "
        "mechanism. (a) A leader-follower pair in the disconnected state "
        "($C_{Ii}=0$); the leader and follower move toward each other. The "
        "dashed and dotted circles indicate the perception radius $R$ and the "
        "follower radius $R_f$, respectively. (b) A connected pair "
        "($C_{Ii}=1$): the follower aligns with its leader, while the leader "
        "follows the standard Vicsek alignment with all particles within $R$. "
        "Grey particles are ordinary (non-kin) particles from the perspective "
        "of the selected follower."
    )
    P.save_figure(fig, "fig2_schematic_family_unit", caption=caption)
    plt.close(fig)


def make_structure_schematic():
    P.use_style()
    fig, ax = plt.subplots(figsize=(3.40, 2.55), dpi=150)
    fig.set_facecolor("white")
    ax.set_xlim(0, 4.2)
    ax.set_ylim(0, 3.1)
    ax.set_aspect("equal")
    ax.axis("off")

    families = [
        (1.0, 1.9, 0, C_LEADER),
        (2.0, 2.15, 3, C_FOLLOWER),
        (1.25, 0.85, 2, C_SEARCH),
    ]
    rng = np.random.default_rng(3)
    for cx, cy, nc, col in families:
        particle(ax, cx, cy, C_LEADER, 0.085)
        for k in range(nc):
            ang = 2 * np.pi * k / max(nc, 1) + 0.5
            rad = 0.36 + 0.08 * rng.random()
            fx, fy = cx + rad * np.cos(ang), cy + rad * np.sin(ang)
            particle(ax, fx, fy, col, 0.048)
            ax.plot([cx, fx], [cy, fy], color="0.75", lw=0.5, zorder=1)
        ax.add_patch(Circle((cx, cy), 0.62, fill=False, ls=(0, (2, 2)),
                            lw=0.5, ec="0.75", zorder=0))

    ax.text(0.05, 3.02, r"$N_m=3$ families", fontsize=9, ha="left", va="top")
    ax.text(0.05, 2.78, r"$N_c\sim\mathcal{N}(N_m/2,\,N_m/3)$, truncated to $[0,N_m]$",
            fontsize=7.2, color="0.35", ha="left", va="top")
    ax.text(1.0, 1.9 - 0.62, r"$N_c=0$", fontsize=8, ha="center", va="top")
    ax.text(2.0, 2.15 - 0.62, r"$N_c=3$", fontsize=8, ha="center", va="top")
    ax.text(1.25, 0.85 - 0.62, r"$N_c=2$", fontsize=8, ha="center", va="top")

    nm = 3
    mu, sig = nm / 2.0, nm / 3.0
    k = np.arange(0, nm + 1)
    edges = np.arange(-0.5, nm + 1.5, 1.0)
    cdf = np.array([0.5 * (1 + erf((e - mu) / (sig * sqrt(2)))) for e in edges])
    pmf = np.diff(cdf)
    pmf = np.clip(pmf, 0, None)
    pmf = pmf / pmf.sum()
    ax_in = ax.inset_axes([0.60, 0.04, 0.38, 0.30])
    ax_in.bar(k, pmf, width=0.62, color=C_LEADER, alpha=0.75, edgecolor="white")
    ax_in.set_xticks(k)
    ax_in.set_xlabel(r"$N_c$", fontsize=7, labelpad=0.5)
    ax_in.set_ylabel(r"$P(N_c)$", fontsize=7, labelpad=0.5)
    ax_in.tick_params(labelsize=6.5, pad=1.0, direction="in", top=True, right=True)
    ax_in.set_ylim(0, 0.45)
    for s in ax_in.spines.values():
        s.set_linewidth(0.7)

    caption = (
        "FIG. 2(b). Schematic of the two-level leader-follower structure. Each "
        "family consists of one leader (large circle) and $N_c$ permanently "
        "assigned followers (small circles), where $N_c$ is drawn from a "
        "truncated normal distribution on $[0,N_m]$ with mean $N_m/2$ and "
        "standard deviation $N_m/3$. Different families coexist and interact "
        "only through the alignment rule within the perception radius $R$; a "
        "leader with $N_c=0$ reduces to an ordinary particle."
    )
    P.save_figure(fig, "fig2_schematic_family_structure", caption=caption)
    plt.close(fig)


if __name__ == "__main__":
    make_unit_schematic()
    make_structure_schematic()
