# -*- coding: utf-8 -*-
"""Simulation and analysis utilities for the modified Vicsek model.

Examples
--------
    demo_va_t(noise=0.6, N_lit_max=100, T=25000, T0=15000)
    demo_phase(noise_list=np.arange(0.30, 0.80, 0.02), N_lit_max=100)
    demo_binder(N_lit_max_list=(0, 50, 100, 300), repeats=3, T=2_000_000, T0=10_000)
    run_va_t_grid()
"""

import json
import os
import re
import shutil
import traceback
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np
import tqdm
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection
from matplotlib.colors import hsv_to_rgb

from vicsek_model import (
    VicsekModel, simulate_step, simulate_core, _init_state,
    scan_noise, binder_scan,
    pdf_of,
    save_va_t, save_va_eta, save_pdf, save_binder,
    results_dir, results_root,
)


def generate_colors(n):
    """Generate n distinct HSV colours."""
    hues = np.linspace(0, 1, n, endpoint=False)
    hsv = np.column_stack((hues, np.full(n, 0.8), np.full(n, 0.9)))
    return hsv_to_rgb(hsv)


def plot_va_t(t, va, fname=None):
    plt.figure(figsize=(8, 5))
    plt.plot(t, va, lw=0.8, color="#1f77b4")
    plt.xlabel(r"$t$", fontsize=14)
    plt.ylabel(r"$V_a$", fontsize=14)
    plt.tight_layout()
    if fname is not None:
        plt.savefig(fname, dpi=300, bbox_inches="tight")
        print(f"saved: {fname}")
    plt.show()


def plot_va_eta(eta, va, va_std=None, fname=None):
    plt.figure(figsize=(8, 6))
    if va_std is not None:
        plt.errorbar(eta, va, yerr=va_std, fmt="o-", capsize=3, lw=1.5, ms=6)
    else:
        plt.plot(eta, va, "o-", lw=1.5, ms=6)
    plt.xlabel(r"$\eta$", fontsize=14)
    plt.ylabel(r"$V_a$", fontsize=14)
    plt.tight_layout()
    if fname is not None:
        plt.savefig(fname, dpi=300, bbox_inches="tight")
        print(f"saved: {fname}")
    plt.show()


def plot_pdf(centers, pdfs, labels, fname=None):
    plt.figure(figsize=(8, 6))
    for p, lab in zip(pdfs, labels):
        plt.plot(centers, p, "o-", lw=1.5, ms=4, label=lab)
    plt.xlabel(r"$V_a$", fontsize=14)
    plt.ylabel("Probability Density", fontsize=14)
    plt.legend()
    plt.tight_layout()
    if fname is not None:
        plt.savefig(fname, dpi=300, bbox_inches="tight")
        print(f"saved: {fname}")
    plt.show()


def plot_binder(eta, binders, labels, fname=None):
    plt.figure(figsize=(8, 6))
    for b, lab in zip(binders, labels):
        plt.plot(eta, b, "o-", lw=2, ms=6, label=lab)
    plt.xlabel(r"$\eta$", fontsize=14)
    plt.ylabel("Binder Cumulant", fontsize=14)
    plt.legend()
    plt.tight_layout()
    if fname is not None:
        plt.savefig(fname, dpi=300, bbox_inches="tight")
        print(f"saved: {fname}")
    plt.show()


# ----------------------------------------------------------------------
# Example workflows: simulate, save, plot
# ----------------------------------------------------------------------
def demo_va_t(noise=0.5, N_lit_max=300, T=25000, T0=15000):
    """Single trajectory: Va(t), saved as npz, with Binder and variance."""
    m = VicsekModel(noise=noise, N_lit_max=N_lit_max, T=T, T0=T0)
    print(m)
    va = m.run()
    print(f"Binder = {m.binder(va, m.T0):.4f},  Variance = {m.variance(va, m.T0):.6f}")
    fname = save_va_t(va, m.params_dict())
    t = np.arange(len(va)) * m.dt
    plot_va_t(t, va, fname=fname[:-4] + ".png")
    return va


def demo_phase(noise_list=np.arange(0.30, 0.80, 0.02), repeats=5,
               N_lit_max=300, T=25000, T0=15000):
    """Noise scan of the mean order parameter."""
    eta, va, va_std = scan_noise(noise_list, repeats=repeats, T=T, T0=T0,
                                 N_lit_max=N_lit_max)
    params = {"N": 108, "L": 3.3, "V": 0.1, "R": 1.0, "Rs": 0.1,
              "Nm": N_lit_max, "T": T, "T0": T0, "rep": repeats}
    fname = save_va_eta(eta, va, va_std, params)
    plot_va_eta(eta, va, va_std, fname=fname[:-4] + ".png")
    return eta, va, va_std


def demo_pdf(param_list=((300, 0.49), (100, 0.52), (50, 0.59), (0, 0.624)),
             T=25000, T0=0):
    """Probability density of Va for a list of (N_m, eta) pairs."""
    pdfs, labels = [], []
    for Nm, eta in param_list:
        print(f"simulate N_m={Nm}, eta={eta}")
        m = VicsekModel(noise=eta, N_lit_max=Nm, T=T, T0=T0)
        centers, p = pdf_of(m.run(), T0)
        save_pdf(centers, p, m.params_dict())
        pdfs.append(p)
        labels.append(f"$N_m$={Nm}, $\\eta$={eta}")
    plot_pdf(centers, np.array(pdfs), labels, fname="PDF-Va_multi.png")
    return centers, pdfs


def demo_binder(N_lit_max_list=(1, 50, 100, 200, 300),
                noise_list=np.arange(0.4, 0.7, 0.01), repeats=10,
                T=25000, T0=15000):
    """Binder cumulant scan for several values of N_m."""
    binders, labels = [], []
    for Nm in N_lit_max_list:
        print(f"--- N_lit_max = {Nm} ---")
        eta, b = binder_scan(noise_list, repeats=repeats, T=T, T0=T0, N_lit_max=Nm)
        params = {"N": 108, "L": 3.3, "V": 0.1, "R": 1.0, "Rs": 0.1,
                  "Nm": Nm, "T": T, "T0": T0, "rep": repeats}
        save_binder(eta, b, params)
        binders.append(b)
        labels.append(f"$N_m$={Nm}")
    plot_binder(eta, np.array(binders), labels, fname="Binder-eta_multi.png")
    return eta, binders


# ----------------------------------------------------------------------
# Animation
# ----------------------------------------------------------------------
def animate(noise=0.0, N=30, L=3.3, V=0.1, R=0.5, R_search=0.1, dt=0.1,
            N_lit_max=3, frames=100, interval=50,
            arrow_scale_large=0.3, arrow_scale_small=0.1,
            with_links=True, save=None):
    """Animate particles and followers.

    with_links=True draws a solid line for a connected pair and a dashed line
    for a pair in the search state.
    """
    positions, angles, positions_lit, angles_lit, judge = _init_state(N, L, N_lit_max)
    colors = generate_colors(N)

    lit_counts = np.array([len(a) for a in angles_lit])
    n_lit = int(lit_counts.sum())
    lit_colors = np.repeat(colors, lit_counts, axis=0)

    fig, ax = plt.subplots(figsize=(8, 8), dpi=100)
    ax.set_xlim(0, L)
    ax.set_ylim(0, L)
    ax.set_aspect("equal")
    ax.set_xlabel("X", fontsize=12)
    ax.set_ylabel("Y", fontsize=12)

    qp = ax.quiver(positions[:, 0], positions[:, 1],
                   np.cos(angles) * arrow_scale_large,
                   np.sin(angles) * arrow_scale_large,
                   color=colors, alpha=0.9,
                   angles="xy", scale_units="xy", scale=1.0, width=0.06)

    qlit = None
    if n_lit > 0:
        lp = np.vstack(positions_lit)
        la = np.concatenate(angles_lit)
        qlit = ax.quiver(lp[:, 0], lp[:, 1],
                         np.cos(la) * arrow_scale_small,
                         np.sin(la) * arrow_scale_small,
                         color=lit_colors, alpha=0.8,
                         angles="xy", scale_units="xy", scale=1.0, width=0.025)

    lc = None
    if with_links and n_lit > 0:
        lc = LineCollection([], colors=lit_colors, linewidths=1.2)
        ax.add_collection(lc)

    def update(frame):
        nonlocal positions, positions_lit, angles, angles_lit
        angles, angles_lit, positions, positions_lit = simulate_step(
            positions, positions_lit, angles, angles_lit,
            R, R_search, V, noise, L, dt, judge)

        qp.set_offsets(positions)
        qp.set_UVC(np.cos(angles) * arrow_scale_large,
                   np.sin(angles) * arrow_scale_large)

        if qlit is not None:
            qlit.set_offsets(np.vstack(positions_lit))
            la = np.concatenate(angles_lit)
            qlit.set_UVC(np.cos(la) * arrow_scale_small,
                         np.sin(la) * arrow_scale_small)

        if lc is not None:
            segs, styles, alphas = [], [], []
            for i in range(N):
                for j in range(len(positions_lit[i])):
                    segs.append(((positions[i, 0], positions[i, 1]),
                                 (positions_lit[i][j, 0], positions_lit[i][j, 1])))
                    if judge[i][j] == 1:
                        styles.append("-")
                        alphas.append(0.6)
                    else:
                        styles.append("--")
                        alphas.append(0.3)
            lc.set_segments(segs)
            lc.set_linestyle(styles)
            lc.set_alpha(alphas)

        return qp, qlit, lc

    ani = FuncAnimation(fig, update, frames=frames, interval=interval, blit=False)
    plt.tight_layout()
    if save is not None:
        ani.save(save)
        print(f"saved: {save}")
    else:
        plt.show()
    return ani


# ----------------------------------------------------------------------
# Va-t grid scan
# ----------------------------------------------------------------------
N, L, V, R, R_SEARCH, DT = 100, 3.3, 0.1, 1.0, 0.1, 0.1
NOISE_LIST = np.arange(0.0, 1.0 + 5e-10, 0.002)
NMS = (0, 50, 100, 200, 300, 400, 500)
T_BY_NM = {0: 10_000_000,
           50: 2_000_000, 100: 2_000_000, 200: 2_000_000,
           300: 2_000_000, 400: 2_000_000, 500: 2_000_000}
REPS = 3
T0_STATS = 10_000

GRID_DIR = os.environ.get("VICSEK_GRID_DIR") or os.path.join(results_dir(L), "Va-t")


def _va_t_path(noise, nm, rep, T):
    return os.path.join(GRID_DIR, "Nm%d" % nm,
                        "Va-t_eta%.3f_Nm%d_rep%d_T%d_T0%d.npz"
                        % (noise, nm, rep, T, T0_STATS))


_VA_T_NAME = re.compile(r"^Va-t_eta[\d.]+_Nm\d+_rep\d+_T(\d+)_T0\d+\.npz$")


def _existing_T_of(nm):
    d = os.path.join(GRID_DIR, "Nm%d" % nm)
    if not os.path.isdir(d):
        return set()
    found = set()
    for name in os.listdir(d):
        m = _VA_T_NAME.match(name)
        if m:
            found.add(int(m.group(1)))
    return found


def _count_done(noise_list, nm, T, reps):
    return sum(1 for eta in noise_list for rep in range(reps)
               if os.path.exists(_va_t_path(round(float(eta), 6), nm, rep, T)))


def _run_va_t_one(task):
    """Run one trajectory and save it; skip if the file already exists."""
    noise, nm, rep, T, seed = task
    path = _va_t_path(noise, nm, rep, T)
    if os.path.exists(path):
        return False, path, None
    try:
        va = simulate_core(noise, T, N, L, R, R_SEARCH, V, DT, nm, seed)
        params = {"eta": noise, "N": N, "L": L, "V": V, "R": R, "Rs": R_SEARCH,
                  "Nm": nm, "T": T, "T0": T0_STATS, "dt": DT, "rep": rep, "seed": seed}
        np.savez(path, va=va, params=json.dumps(params))
        return True, path, None
    except BaseException:
        return False, path, traceback.format_exc()


def run_va_t_grid(noise_list=None, nms=None, t_by_nm=None, reps=None,
                  workers=None, limit=None, dry_run=False):
    """Run the (eta, N_m, repeat) grid and save each trajectory.

    Existing files are skipped, so the scan can be interrupted and resumed.
    """
    noise_list = NOISE_LIST if noise_list is None else np.asarray(noise_list, float)
    nms = NMS if nms is None else tuple(nms)
    t_by_nm = T_BY_NM if t_by_nm is None else dict(t_by_nm)
    reps = REPS if reps is None else int(reps)

    print("=" * 70)
    print("L = %s   ->   %s" % ("%.4g" % L, GRID_DIR))
    print("=" * 70)

    missing = [nm for nm in nms if nm not in t_by_nm]
    if missing:
        raise ValueError("T_BY_NM is missing entries for N_m = %s" % missing)

    per_nm = len(noise_list) * reps
    for nm in nms:
        T = int(t_by_nm[nm])
        have = _count_done(noise_list, nm, T, reps)
        print("  Nm=%-4d T=%-9d %4d / %d" % (nm, T, have, per_nm))

    os.environ.setdefault("NUMBA_NUM_THREADS", "1")

    tasks = []
    for nm in nms:
        T = int(t_by_nm[nm])
        for i, eta in enumerate(noise_list):
            for rep in range(reps):
                seed = 1000003 * i + 7919 * int(nm) + 104729 * rep
                tasks.append((round(float(eta), 6), int(nm), rep, T, seed))
    tasks.sort(key=lambda t: -t[3])
    if limit:
        tasks = tasks[:int(limit)]

    todo = [t for t in tasks
            if not os.path.exists(_va_t_path(t[0], t[1], t[2], t[3]))]
    for nm in nms:
        os.makedirs(os.path.join(GRID_DIR, "Nm%d" % nm), exist_ok=True)

    n_proc = mp.cpu_count() if workers is None else int(workers)
    print("tasks: %d total, %d to run" % (len(tasks), len(todo)))
    if dry_run:
        return 0
    if not todo:
        print("all trajectories already exist")
        return 0

    made, n_fail = 0, 0
    first_fail = []

    def _on_fail(task, path, tb):
        nonlocal n_fail
        n_fail += 1
        if len(first_fail) < 3:
            first_fail.append((task, path, tb))
            print("\n[failed] eta=%s Nm=%d rep=%d T=%d\n%s"
                  % (task[0], task[1], task[2], task[3], tb))

    if n_proc <= 1:
        for task in tqdm.tqdm(todo, total=len(todo), desc="Va-t grid"):
            created, path, tb = _run_va_t_one(task)
            if tb:
                _on_fail(task, path, tb)
            else:
                made += int(created)
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_proc, mp_context=ctx) as ex:
            for task, (created, path, tb) in zip(
                    todo, tqdm.tqdm(ex.map(_run_va_t_one, todo),
                                    total=len(todo), desc="Va-t grid")):
                if tb:
                    _on_fail(task, path, tb)
                else:
                    made += int(created)

    if n_fail:
        print("%d tasks failed, %d saved" % (n_fail, made))
    print("done: saved %d, skipped %d, failed %d"
          % (made, len(todo) - made - n_fail, n_fail))
    return made


if __name__ == "__main__":
    run_va_t_grid()
