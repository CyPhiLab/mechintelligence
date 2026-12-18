"""Do the three records still sort the measures beyond the linear tier? (threads T12, T13)

On linear bodies the measures about an input fall into three groups by the record they
read: a window, one instant, one step (`compare_all`, note `2026-12-18-all-approaches`).
This module computes one measure of each group, each by a general reader (the
nearest-neighbour estimators `ksg_bits` and `ksg_cmi_bits`) and by a linear reader
(`lmmse_bits`), on two nonlinear bodies, at one input level inside the linear range and one
outside it:

- the bistable lattice of Nadkarni, Daraio and Kochmann (2014). Items: the nodes of the
  chain. Input W: the peak of the force pulse on node 1;
- the hopper of Haeufle et al. (2010) with the three leg models of `contact_study`.
  Items: two sensors (leg length, velocity of the mass) on each leg model. Input W: the
  height of the ground.

The six measures, for one item with reading x(t):

    ksg_window   I(W; x(t), x(t + lag), x(t + 2 lag))        nearest neighbour
    lin_window   the same record, best linear readout        LMMSE bits
    ksg_instant  I(W; x(t))                                  nearest neighbour
    r2           R^2 of the best linear readout of W from x(t) (linear memory capacity)
    ksg_step     I(W; x(t + step) | x(t))                    conditional nearest neighbour
    lin_step     LMMSE bits of (x(t), x(t + step)) minus LMMSE bits of x(t)

`lin_step` is the chain rule applied to the linear estimate; on a jointly Gaussian record it
equals the conditional information. `lattice_exact` gives all six for the lattice
linearized about its well, from the exact Gaussian covariance, with no sampling.

`lattice_table`, `hopper_table` and `rank_table` return dicts; the note
`2026-12-18-records-beyond-linear` and `tests/test_bench_records_study.py` both call them.
The lattice simulation is the registered simulator called as in
`estimators.lattice_records`, read at more times; the hopper uses `contact_study._hop`.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.linalg import expm
from scipy.stats import spearmanr

from . import make
from .contact_study import LEGS, _hop
from .estimators import ksg_bits, ksg_cmi_bits
from .sampling import lmmse_bits

MEASURES = ("ksg_window", "lin_window", "ksg_instant", "r2", "ksg_step", "lin_step")
SAME_RECORD = (("ksg_window", "lin_window"), ("ksg_instant", "r2"), ("ksg_step", "lin_step"))
ACROSS_GENERAL = (("ksg_window", "ksg_instant"), ("ksg_window", "ksg_step"),
                  ("ksg_instant", "ksg_step"))
ACROSS_LINEAR = (("lin_window", "r2"), ("lin_window", "lin_step"), ("r2", "lin_step"))
PAIRS = SAME_RECORD + ACROSS_GENERAL + ACROSS_LINEAR

T_PULSE, GAMMA, SIGMA_T2, KR = 4.0, 0.05, 1e-3, 10.0     # the registered lattice values
LATTICE_AMPLITUDES = (0.2, 3.0)
LATTICE_TIMES = (2.0, 6.0)                               # early and late reading times
HOPPER_SPREADS = (0.005, 0.04)                           # m
HOPPER_NOISE = (0.002, 0.02)                             # leg length (m), mass velocity (m/s)


def _six(W, x0, x1, x2, xs, k, r) -> list[float]:
    """The six measures for one item. x0, x1, x2: the readings of the window; xs: the
    reading one step after x0. All arrays (batch,)."""
    win = np.column_stack([x0, x1, x2])
    one = x0[:, None]
    two = np.column_stack([x0, xs])
    Wc = W[:, None]
    lin_inst = lmmse_bits(Wc, one)
    return [ksg_bits(W, win, k, seed=r), lmmse_bits(Wc, win),
            ksg_bits(W, one, k, seed=r), 1.0 - 4.0 ** (-lin_inst),
            ksg_cmi_bits(W, xs, x0, k, seed=r), lmmse_bits(Wc, two) - lin_inst]


def _summary(vals: np.ndarray) -> dict:
    """`vals` has shape (reps, items, 6). Returns per measure the batch values, their mean
    and the standard error of the mean."""
    reps = vals.shape[0]
    return dict(
        batches={m: vals[:, :, i] for i, m in enumerate(MEASURES)},
        mean={m: vals[:, :, i].mean(0) for i, m in enumerate(MEASURES)},
        se={m: vals[:, :, i].std(0, ddof=1) / np.sqrt(reps) for i, m in enumerate(MEASURES)})


# ---------------------------------------------------------------------------------------
# Lattice
# ---------------------------------------------------------------------------------------

def _lattice_run(amplitude: float, batch: int, rng, times, n: int = 8, dt: float = 0.02,
                 read_noise: float = 0.1):
    """One batch of the lattice experiment of `estimators.lattice_records` (same simulator,
    pulse, start and read noise), with the displacement of every node read at each of
    `times` (time units after the start of the pulse). Returns W (batch,), readings
    (len(times), batch, n) and the fraction of runs in which some node is beyond the
    barrier u = 1 at the last time."""
    sim = make("bistable_lattice", n=n)
    W = amplitude * rng.standard_normal(batch)
    n_p = int(round(T_PULSE / dt))
    shape = np.sin(np.pi * (np.arange(n_p) + 0.5) / n_p)
    idx = [int(round(t / dt)) for t in times]

    def u(kk, q, v):
        return (W * shape[kk])[:, None] if kk < n_p else np.zeros((batch, 1))

    out, _ = sim.simulate(max(idx) + 1, dt, batch, u=u, rng=rng, parts=("whole",))
    rec = out["whole"][idx][:, :, :n]
    crossed = float(np.mean(np.any(rec[-1] > 1.0, axis=1)))
    return W, rec + read_noise * rng.standard_normal(rec.shape), crossed


def lattice_exact(amplitude: float, t_read: float, n: int = 8, lag: float = 1.0,
                  step: float = 0.5, dt: float = 0.02, read_noise: float = 0.1) -> dict:
    """The six measures for every node of the lattice linearized about the well u = 0,
    exactly, from the Gaussian law of the readings.

    The linearized chain is u'' + gamma u' + K u = e_1 W s(t) + thermal force, with
    K = K_r (chain Laplacian, free ends) + omega_0^2 I, omega_0^2 = 2 / (1 + d^2) = 1, and
    thermal force of intensity 2 gamma sigma_T^2. It starts at u = 0 with velocities
    N(0, sigma_T^2). A reading of node j at time t is W m_j(t) + thermal part + read noise,
    so for readings at several times, with m the vector of responses and N the covariance
    of everything else, I = 1/2 log2(1 + A^2 m^T N^-1 m). The force is held constant over
    each step dt, as in the simulation. Returns {measure: array (n,)}."""
    lap = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    lap[0, 0] = lap[-1, -1] = 1.0
    K = KR * lap + np.eye(n)
    A = np.block([[np.zeros((n, n)), np.eye(n)], [-K, -GAMMA * np.eye(n)]])
    Qc = np.zeros((2 * n, 2 * n))
    Qc[n:, n:] = 2 * GAMMA * SIGMA_T2 * np.eye(n)
    V = expm(np.block([[-A, Qc], [np.zeros_like(A), A.T]]) * dt)        # Van Loan
    Ad = V[2 * n:, 2 * n:].T
    Qd = Ad @ V[:2 * n, 2 * n:]
    B = np.zeros(2 * n)
    B[n] = 1.0
    Bd = np.linalg.solve(A, (Ad - np.eye(2 * n)) @ B)
    n_p = int(round(T_PULSE / dt))
    shape = np.sin(np.pi * (np.arange(n_p) + 0.5) / n_p)
    times = (t_read, t_read + step, t_read + lag, t_read + 2 * lag)
    idx = [int(round(t / dt)) for t in times]
    m, P = np.zeros(2 * n), np.zeros((2 * n, 2 * n))
    P[n:, n:] = SIGMA_T2 * np.eye(n)
    ms, Ps = {}, {}
    for kk in range(max(idx) + 1):
        if kk in idx:
            ms[kk], Ps[kk] = m.copy(), P.copy()
        m = Ad @ m + Bd * (shape[kk] if kk < n_p else 0.0)
        P = Ad @ P @ Ad.T + Qd

    def bits(j, sel):
        ii = [idx[s] for s in sel]
        s = np.array([ms[i][j] for i in ii])
        N = np.empty((len(ii), len(ii)))
        for a, ia in enumerate(ii):
            for b, ib in enumerate(ii):
                hi, lo = max(ia, ib), min(ia, ib)
                N[a, b] = (np.linalg.matrix_power(Ad, hi - lo) @ Ps[lo])[j, j]
        N += read_noise ** 2 * np.eye(len(ii))
        return 0.5 * np.log2(1.0 + amplitude ** 2 * s @ np.linalg.solve(N, s))

    win = np.array([bits(j, (0, 2, 3)) for j in range(n)])
    inst = np.array([bits(j, (0,)) for j in range(n)])
    stp = np.array([bits(j, (0, 1)) for j in range(n)]) - inst
    r2 = 1.0 - 4.0 ** (-inst)
    return dict(ksg_window=win, lin_window=win, ksg_instant=inst, r2=r2, ksg_step=stp,
                lin_step=stp)


@lru_cache(maxsize=None)
def lattice_table(amplitude: float, t_read: float, batch: int = 2000, reps: int = 6,
                  k: int = 4, seed: int = 0, n: int = 8, lag: float = 1.0,
                  step: float = 0.5) -> dict:
    """The six measures for every node of the lattice, at peak-force level `amplitude`
    (W ~ N(0, amplitude^2)) and reading time `t_read`. The window is the node's
    displacement at t_read, t_read + lag and t_read + 2 lag (joint dimension 4); the
    instant is t_read; the step runs from t_read to t_read + step. Readings carry Gaussian
    noise of standard deviation 0.1.

    Returns `items` (node numbers from 1), `batches[measure]` of shape (reps, n),
    `mean[measure]` and `se[measure]` (standard error over `reps` batches) of shape (n,),
    `exact[measure]` from `lattice_exact` (the linearized chain; a prediction only inside
    the linear range), and `crossed`, the fraction of runs with some node beyond its
    barrier at the last reading."""
    rng = np.random.default_rng(seed)
    times = (t_read, t_read + step, t_read + lag, t_read + 2 * lag)
    vals, crossed = np.empty((reps, n, 6)), []
    for r in range(reps):
        W, rec, c = _lattice_run(amplitude, batch, rng, times, n=n)
        crossed.append(c)
        for j in range(n):
            vals[r, j] = _six(W, rec[0][:, j], rec[2][:, j], rec[3][:, j], rec[1][:, j], k, r)
    res = _summary(vals)
    res.update(items=[f"node {j + 1}" for j in range(n)], crossed=float(np.mean(crossed)),
               exact=lattice_exact(amplitude, t_read, n=n, lag=lag, step=step),
               amplitude=amplitude, t_read=t_read)
    return res


# ---------------------------------------------------------------------------------------
# Hopper
# ---------------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def hopper_table(spread: float, t_read: float = 0.20, batch: int = 2000, reps: int = 6,
                 k: int = 4, seed: int = 0, lag: float = 0.05, step: float = 0.01,
                 dt: float = 2e-4) -> dict:
    """The six measures on the hopper, with ground height W ~ N(0, spread^2) metres. The
    six items are two sensors on each of the three leg models of `contact_study`: the leg
    length (read noise 2 mm) and the velocity of the mass (read noise 0.02 m/s). Times are
    seconds after the apex: the window is t_read, t_read + lag, t_read + 2 lag; the instant
    is t_read; the step runs from t_read to t_read + step. On flat ground the leg touches
    down at 0.12 s. Every leg model sees the same ground heights within a batch.

    Returns `items`, `batches`, `mean`, `se` as in `lattice_table`, and `air`, the fraction
    of runs (per leg model) with the leg in the air at one of the window's readings."""
    rng = np.random.default_rng(seed)
    times = (t_read, t_read + step, t_read + lag, t_read + 2 * lag)
    grab = {f"t{i}": int(round(t / dt)) for i, t in enumerate(times)}
    items = [f"{leg} {s}" for leg in LEGS for s in ("length", "velocity")]
    vals, air = np.empty((reps, len(items), 6)), np.zeros(len(LEGS))
    for r in range(reps):
        W = spread * rng.standard_normal(batch)
        for a, leg in enumerate(LEGS):
            out = _hop(leg, W, max(times), dt, grab)
            air[a] += np.mean((out["t0"][2] == 0) | (out["t2"][2] == 0)
                              | (out["t3"][2] == 0)) / reps
            for b in range(2):
                x = [out[f"t{i}"][b] + HOPPER_NOISE[b] * rng.standard_normal(batch)
                     for i in range(4)]
                vals[r, 2 * a + b] = _six(W, x[0], x[2], x[3], x[1], k, r)
    res = _summary(vals)
    res.update(items=items, air={leg: float(air[a]) for a, leg in enumerate(LEGS)},
               spread=spread, t_read=t_read)
    return res


# ---------------------------------------------------------------------------------------
# Rank agreement
# ---------------------------------------------------------------------------------------

def _rho(a, b) -> float:
    r = spearmanr(a, b).correlation
    return float(r) if np.isfinite(r) else 0.0


def rank_table(table: dict) -> dict:
    """Spearman rank correlations across the items of a table from `lattice_table` or
    `hopper_table`.

    Returns {(measure_a, measure_b): dict(of_means, batch_mean, batch_sd, batch_se)} for
    every pair in `PAIRS`. `of_means` is the correlation between the two measures' means
    over batches. `batch_mean`, `batch_sd` and `batch_se` are the mean, standard deviation
    and standard error of the correlation recomputed inside each batch. Noise in the
    estimates pulls the per-batch correlation toward zero, so `batch_mean` is the more
    cautious number and `of_means` the less noisy one.

    If the table has an `exact` entry (the linearized lattice), the result also has, under
    the key (measure, "exact"), the correlation of each measure with its exact linear
    value, and under ("exact", a, b) the exact correlation between two records."""
    out = {}

    def entry(get_a, get_b, mean_a, mean_b):
        per = np.array([_rho(get_a(r), get_b(r)) for r in range(reps)])
        return dict(of_means=_rho(mean_a, mean_b), batch_mean=float(per.mean()),
                    batch_sd=float(per.std(ddof=1)),
                    batch_se=float(per.std(ddof=1) / np.sqrt(reps)))

    B, M = table["batches"], table["mean"]
    reps = B[MEASURES[0]].shape[0]
    for a, b in PAIRS:
        out[(a, b)] = entry(lambda r: B[a][r], lambda r: B[b][r], M[a], M[b])
    if "exact" in table:
        E = table["exact"]
        for m in MEASURES:
            out[(m, "exact")] = entry(lambda r: B[m][r], lambda r: E[m], M[m], E[m])
        for a, b in ACROSS_GENERAL:
            out[("exact", a, b)] = _rho(E[a], E[b])
    return out


def run() -> dict:
    """Every table of the note: the lattice at two amplitudes and two reading times, and
    the hopper at two spreads of ground height."""
    lat = {(A, t): lattice_table(A, t) for A in LATTICE_AMPLITUDES for t in LATTICE_TIMES}
    hop = {s: hopper_table(s) for s in HOPPER_SPREADS}
    return dict(lattice=lat, hopper=hop,
                lattice_ranks={key: rank_table(val) for key, val in lat.items()},
                hopper_ranks={key: rank_table(val) for key, val in hop.items()})
