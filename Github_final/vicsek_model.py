# -*- coding: utf-8 -*-
"""Modified two-level leader-follower Vicsek model (vector noise).

The model has N leaders. Each leader carries N_c followers, where N_c is drawn
from a truncated normal distribution on [0, N_m] with mean N_m/2 and standard
deviation N_m/3, rounded to the nearest integer. A leader-follower pair is
connected once their distance drops below R_f and disconnected once it exceeds
R. Disconnected pairs move toward each other; connected followers align with
their leader and connected leaders align with all neighbours within R.

Functions
---------
simulate_core : run one trajectory, return Va(t)
simulate_step : advance the state by one time step
binder_of, variance_of, pdf_of, va_mean_of : observables
scan_noise, binder_scan : multi-process parameter scans
save_va_t, save_va_eta, save_pdf, save_binder : data output
VicsekModel : parameter container
"""

import json
import os

import numpy as np
import tqdm
from math import pi
from numba import jit, prange
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp


HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_NAME = "results"


def fmt_L(L):
    """Format L for directory names."""
    return "%.4g" % float(L)


def results_root():
    """Root directory for simulation output."""
    return os.environ.get("VICSEK_RESULTS_ROOT") or os.path.join(HERE, RESULTS_NAME)


def results_dir(L=None, *parts):
    """results/L=<L>/<parts...>."""
    root = results_root()
    if L is not None:
        root = os.path.join(root, "L=%s" % fmt_L(L))
    return os.path.join(root, *parts) if parts else root


# ----------------------------------------------------------------------
# Numba kernels
# ----------------------------------------------------------------------
@jit(nopython=True, fastmath=True, cache=True)
def periodic_distance(dx, dy, L):
    dx = dx - L * np.round(dx / L)
    dy = dy - L * np.round(dy / L)
    return dx, dy, np.sqrt(dx ** 2 + dy ** 2)


@jit(nopython=True, fastmath=True, cache=True, parallel=True)
def calculate_sq_distances(positions, L):
    """Squared distance matrix under periodic boundaries."""
    N = len(positions)
    d2 = np.zeros((N, N))
    for i in prange(N):
        xi = positions[i, 0]
        yi = positions[i, 1]
        for j in range(N):
            dx = xi - positions[j, 0]
            dy = yi - positions[j, 1]
            dx = dx - L * np.round(dx / L)
            dy = dy - L * np.round(dy / L)
            d2[i, j] = dx * dx + dy * dy
    return d2


@jit(nopython=True, fastmath=True, cache=True)
def calculate_kin_distances(positions, positions_lit, L):
    """Distance from each particle to each of its followers."""
    distances_lar_lit = []
    for i in range(len(positions)):
        if len(positions_lit[i]) > 0:
            dists = np.zeros(len(positions_lit[i]))
            for j in range(len(positions_lit[i])):
                dx = positions_lit[i][j, 0] - positions[i, 0]
                dy = positions_lit[i][j, 1] - positions[i, 1]
                dx, dy, dist = periodic_distance(dx, dy, L)
                dists[j] = dist
            distances_lar_lit.append(dists)
        else:
            distances_lar_lit.append(np.empty(0))
    return distances_lar_lit


@jit(nopython=True, fastmath=True, cache=True, parallel=True)
def update_lit_angles(positions, positions_lit, angles, angles_lit,
                      R, R_search, V, noise, L, judge):
    """Update follower angles.

    Disconnected followers beyond R_search move toward their leader; connected
    followers average their own heading with that of the leader.
    """
    angles_lit_new = [a.copy() for a in angles_lit]
    amp = V * noise
    sin_a = np.sin(angles)
    cos_a = np.cos(angles)
    for i in prange(len(positions)):
        if len(positions_lit[i]) > 0:
            vs = V * sin_a[i]
            vc = V * cos_a[i]
            for j in range(len(positions_lit[i])):
                dx = positions_lit[i][j, 0] - positions[i, 0]
                dy = positions_lit[i][j, 1] - positions[i, 1]
                dx, dy, dist = periodic_distance(dx, dy, L)
                if dist > R:
                    judge[i][j] = 0
                if (dist > R_search and not judge[i][j]) or dist > R:
                    random1 = np.random.rand() - 0.5
                    angles_lit_new[i][j] = np.arctan2(
                        -dy / dist + noise * np.sin(2 * pi * random1),
                        -dx / dist + noise * np.cos(2 * pi * random1)
                    )
                else:
                    random1 = np.random.rand() - 0.5
                    angles_lit_new[i][j] = np.arctan2(
                        (vs + V * np.sin(angles_lit[i][j])) / 2
                        + amp * np.sin(2 * pi * random1),
                        (vc + V * np.cos(angles_lit[i][j])) / 2
                        + amp * np.cos(2 * pi * random1)
                    )
                    judge[i][j] = 1
    return angles_lit_new


@jit(nopython=True, fastmath=True, cache=True, parallel=True)
def update_particle_angles(positions, positions_lit, sq_distances, angles,
                           distances_lar_lit, R, R_search, V, noise, L, judge):
    """Update leader angles.

    A disconnected leader moves toward its selected follower; a connected
    leader aligns with all neighbours within R.
    """
    new_angles = angles.copy()
    R2 = R * R
    amp = V * noise
    sin_a = np.sin(angles)
    cos_a = np.cos(angles)
    for i in prange(len(positions)):
        nearby = np.where((sq_distances[i] < R2))[0]
        random1 = np.random.rand() - 0.5

        source_processed = False
        if len(distances_lar_lit[i]) > 0:
            for j in range(len(distances_lar_lit[i])):
                if distances_lar_lit[i][j] > R_search and not judge[i][j]:
                    dx = positions_lit[i][j, 0] - positions[i, 0]
                    dy = positions_lit[i][j, 1] - positions[i, 1]
                    dx, dy, dist = periodic_distance(dx, dy, L)
                    new_angles[i] = np.arctan2(
                        dy / dist + noise * np.sin(2 * pi * random1),
                        dx / dist + noise * np.cos(2 * pi * random1)
                    )
                    source_processed = True
                    break

        if not source_processed:
            if len(nearby) > 0:
                sin_mean = np.mean(V * sin_a[nearby])
                cos_mean = np.mean(V * cos_a[nearby])
                new_angles[i] = np.arctan2(
                    sin_mean + amp * np.sin(2 * pi * random1),
                    cos_mean + amp * np.cos(2 * pi * random1)
                )

    return new_angles


@jit(nopython=True, fastmath=True, cache=True)
def simulate_step(positions, positions_lit, angles, angles_lit,
                  R, R_search, V, noise, L, dt, judge):
    """Advance one time step; positions and judge are updated in place."""
    sq_dist = calculate_sq_distances(positions, L)
    distances_lar_lit = calculate_kin_distances(positions, positions_lit, L)
    angles_lit = update_lit_angles(positions, positions_lit, angles, angles_lit,
                                   R, R_search, V, noise, L, judge)
    angles = update_particle_angles(positions, positions_lit, sq_dist, angles,
                                    distances_lar_lit, R, R_search, V, noise, L, judge)

    positions[:, 0] += np.cos(angles) * V * dt
    positions[:, 1] += np.sin(angles) * V * dt
    positions[:, 0] %= L
    positions[:, 1] %= L
    for i in range(len(angles_lit)):
        if len(angles_lit[i]) > 0:
            positions_lit[i][:, 0] += np.cos(angles_lit[i]) * V * dt
            positions_lit[i][:, 1] += np.sin(angles_lit[i]) * V * dt
            positions_lit[i][:, 0] %= L
            positions_lit[i][:, 1] %= L

    return angles, angles_lit, positions, positions_lit


@jit(nopython=True, fastmath=True, cache=True)
def truncated_normal(mean, std, low, high):
    """Draw a truncated normal variate on [low, high]."""
    while True:
        value = np.random.normal(mean, std)
        if low <= value <= high:
            return value


@jit(nopython=True, fastmath=True, cache=True)
def _init_state(N, L, N_lit_max):
    """Initialise positions, headings and follower lists."""
    positions = np.random.rand(N, 2) * L
    angles = np.random.rand(N) * 2 * pi
    positions_lit = []
    angles_lit = []
    judge = []
    mean = N_lit_max / 2.0
    std = N_lit_max / 3.0

    for i in range(N):
        N1_float = truncated_normal(mean, std, 0.0, N_lit_max)
        N1 = int(np.round(N1_float))
        if N1 < 0 or N1 == 0:
            N1 = 0
        elif N1 > N_lit_max:
            N1 = N_lit_max
        if N1 > 0:
            judge.append(np.zeros(N1))
            positions_lit.append(np.random.rand(N1, 2) * L)
            angles_lit.append(np.random.rand(N1) * 2 * pi)
        else:
            positions_lit.append(np.empty((0, 2)))
            angles_lit.append(np.empty(0))
            judge.append(np.empty(0))

    return positions, angles, positions_lit, angles_lit, judge


@jit(nopython=True, fastmath=True, cache=True)
def simulate_core(noise, T, N, L, R, R_search, V, dt, N_lit_max, seed=-1):
    """Run T steps and return the Va time series of length T."""
    if seed >= 0:
        np.random.seed(seed)
    positions, angles, positions_lit, angles_lit, judge = _init_state(N, L, N_lit_max)
    va = np.zeros(T)

    for t in range(T):
        angles, angles_lit, positions, positions_lit = simulate_step(
            positions, positions_lit, angles, angles_lit,
            R, R_search, V, noise, L, dt, judge)
        vax = np.mean(np.cos(angles))
        vay = np.mean(np.sin(angles))
        va[t] = np.sqrt(vax ** 2 + vay ** 2)

    return va


# ----------------------------------------------------------------------
# Observables
# ----------------------------------------------------------------------
def binder_of(va, T0):
    """Binder cumulant G = 1 - <Va^4> / (3 <Va^2>^2) for t >= T0."""
    va1 = np.asarray(va, dtype=float)[T0:]
    n = len(va1)
    b = np.sum(va1 ** 2) / n
    a = np.sum(va1 ** 4) / n
    if b == 0.0:
        return np.nan
    return 1.0 - (a / (3.0 * b * b))


def variance_of(va, T0):
    """Variance of Va for t >= T0."""
    va1 = np.asarray(va, dtype=float)[T0:]
    return np.mean(va1 ** 2) - np.mean(va1) ** 2


def pdf_of(va, T0, bins=None):
    """Probability density of Va for t >= T0. Returns (centres, density)."""
    va1 = np.asarray(va, dtype=float)[T0:]
    if bins is None:
        bins = np.arange(0.0, 1.01, 0.01)
    hist, edges = np.histogram(va1, bins=bins, density=True)
    return 0.5 * (edges[:-1] + edges[1:]), hist


def va_mean_of(va, T0):
    """Mean of Va for t >= T0."""
    return float(np.mean(np.asarray(va, dtype=float)[T0:]))


# ----------------------------------------------------------------------
# Multiprocessing workers
# ----------------------------------------------------------------------
def run_simulation(task):
    args, _ = task
    return simulate_core(*args)


def run_simulation_mean(task):
    args, T0 = task
    return va_mean_of(simulate_core(*args), T0)


def run_simulation_binder(task):
    args, T0 = task
    return binder_of(simulate_core(*args), T0)


def run_simulation_variance(task):
    args, T0 = task
    return variance_of(simulate_core(*args), T0)


# ----------------------------------------------------------------------
# Parameter scans
# ----------------------------------------------------------------------
def _build_tasks(noise_list, repeats, N, L, R, R_search, V, dt, T, T0, N_lit_max):
    core = (T, N, L, R, R_search, V, dt, N_lit_max)
    return [((n,) + core, T0) for n in noise_list for _ in range(repeats)]


def scan_noise(noise_list, repeats=5, N=108, L=3.3, V=0.1, R=1.0, R_search=0.1,
               dt=0.1, T=25000, T0=15000, N_lit_max=0, workers=None):
    """Return (eta, mean Va, standard deviation over repeats)."""
    tasks = _build_tasks(noise_list, repeats, N, L, R, R_search, V, dt, T, T0, N_lit_max)
    with ProcessPoolExecutor(max_workers=workers or mp.cpu_count()) as ex:
        results = list(tqdm.tqdm(ex.map(run_simulation_mean, tasks),
                                 total=len(tasks), desc="scan_noise"))
    vals = np.array(results).reshape(len(noise_list), repeats)
    return np.asarray(noise_list, dtype=float), vals.mean(axis=1), vals.std(axis=1)


def binder_scan(noise_list, repeats=10, N=108, L=3.3, V=0.1, R=1.0, R_search=0.1,
                dt=0.1, T=25000, T0=1000, N_lit_max=0, workers=None):
    """Return (eta, mean Binder cumulant)."""
    tasks = _build_tasks(noise_list, repeats, N, L, R, R_search, V, dt, T, T0, N_lit_max)
    with ProcessPoolExecutor(max_workers=workers or mp.cpu_count()) as ex:
        results = list(tqdm.tqdm(ex.map(run_simulation_binder, tasks),
                                 total=len(tasks), desc="binder_scan"))
    vals = np.array(results).reshape(len(noise_list), repeats)
    return np.asarray(noise_list, dtype=float), vals.mean(axis=1)


def pdf_scan(noise_list, repeats=3, bins=None, N=108, L=3.3, V=0.1, R=1.0,
             R_search=0.1, dt=0.1, T=25000, T0=1000, N_lit_max=0, workers=None):
    """Return (eta, bin centres, PDF matrix)."""
    tasks = _build_tasks(noise_list, repeats, N, L, R, R_search, V, dt, T, T0, N_lit_max)
    with ProcessPoolExecutor(max_workers=workers or mp.cpu_count()) as ex:
        series = list(tqdm.tqdm(ex.map(run_simulation, tasks),
                                total=len(tasks), desc="pdf_scan"))
    centers, pdfs = None, []
    for k in range(len(noise_list)):
        va = np.concatenate([v[T0:] for v in series[k * repeats:(k + 1) * repeats]])
        centers, p = pdf_of(va, 0, bins)
        pdfs.append(p)
    return np.asarray(noise_list, dtype=float), centers, np.array(pdfs)


# ----------------------------------------------------------------------
# Data output
# ----------------------------------------------------------------------
def _fmt(v):
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def build_filename(kind, params):
    parts = [kind] + [f"{k}{_fmt(v)}" for k, v in params.items()]
    return "_".join(parts) + ".npz"


def save_data(kind, params, folder=None, **arrays):
    """Save arrays and a JSON parameter string to an npz file."""
    fname = build_filename(kind, params)
    if folder is None:
        folder = results_dir(params.get("L"))
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, fname)
    np.savez(path, **arrays,
             params=json.dumps({k: _fmt(v) for k, v in params.items()}))
    print(f"saved: {path}")
    return path


def load_data(fname):
    with np.load(fname) as d:
        return {k: d[k] for k in d.files if k != "params"}


def save_va_t(va, params):
    t = np.arange(len(va)) * params["dt"]
    return save_data("Va-t", params, t=t, Va=va)


def save_va_eta(eta, va, va_std, params):
    p = dict(params)
    p["eta"] = f"{min(eta):.4g}-{max(eta):.4g}"
    return save_data("Va-eta", p, eta=eta, Va=va, Va_std=va_std)


def save_pdf(centers, pdf, params):
    return save_data("PDF-Va", params, Va=centers, PDF=pdf)


def save_binder(eta, binder, params):
    p = dict(params)
    p["eta"] = f"{min(eta):.4g}-{max(eta):.4g}"
    return save_data("Binder-eta", p, eta=eta, Binder=binder)


# ----------------------------------------------------------------------
# Parameter container
# ----------------------------------------------------------------------
class VicsekModel:
    """Container for one simulation configuration."""

    def __init__(self, noise, N=108, L=3.3, V=0.1, R=1.0, R_search=0.1,
                 dt=0.1, T=25000, T0=0, N_lit_max=0):
        self.noise = noise
        self.N = N
        self.L = L
        self.V = V
        self.R = R
        self.R_search = R_search
        self.dt = dt
        self.T = T
        self.T0 = T0
        self.N_lit_max = N_lit_max

    def args_tuple(self):
        return (self.noise, self.T, self.N, self.L, self.R, self.R_search,
                self.V, self.dt, self.N_lit_max)

    def run(self):
        return simulate_core(*self.args_tuple())

    def params_dict(self):
        return {"eta": self.noise, "N": self.N, "L": self.L, "V": self.V,
                "R": self.R, "Rs": self.R_search, "Nm": self.N_lit_max,
                "T": self.T, "T0": self.T0, "dt": self.dt}

    @staticmethod
    def binder(va, T0):
        return binder_of(va, T0)

    @staticmethod
    def variance(va, T0):
        return variance_of(va, T0)

    @staticmethod
    def pdf(va, T0, bins=None):
        return pdf_of(va, T0, bins)

    def __repr__(self):
        return (f"VicsekModel(noise={self.noise}, N={self.N}, L={self.L}, "
                f"V={self.V}, R={self.R}, Rs={self.R_search}, "
                f"N_m={self.N_lit_max}, T={self.T}, T0={self.T0})")
