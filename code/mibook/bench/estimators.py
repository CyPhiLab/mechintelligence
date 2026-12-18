"""Estimators that do not assume a linear body or Gaussian records (threads T12, T5).

`ksg_bits` is the k-nearest-neighbour estimator of mutual information of Kraskov,
Stoegbauer and Grassberger (2004), "Estimating mutual information", Phys. Rev. E 69:
066138, their algorithm 1. `ksg_cmi_bits` is the conditional version of Frenzel and Pompe
(2007), Phys. Rev. Lett. 99: 204101, used here for one-step transfer entropy. Both work on
samples and make no assumption about the law of the data. Both need low-dimensional
variables: the bias grows with the joint dimension and with the information itself, so a
simulated record is first reduced to a few features (one coordinate read at a few times).

`gaussian_feature_bits` gives the exact information a linear body's features hold about the
input coefficients, from the Gaussian covariance of those same features.

The studies (`gaussian_check`, `square_check`, `linear_body_check`, `transfer_entropy_check`,
`lattice_study`, `lattice_parts`, `wheel_study`) return dicts of arrays; the note
`2026-12-18-beyond-linear` and `tests/test_bench_estimators.py` both call them.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import digamma

from . import linear as L
from . import make
from .sampling import lmmse_bits

LOG2 = np.log(2.0)


# ---------------------------------------------------------------------------------------
# Estimators
# ---------------------------------------------------------------------------------------

def _prep(A: np.ndarray, rng) -> np.ndarray:
    """Columns to zero mean and unit variance, plus a jitter of 1e-10 to break ties."""
    A = np.asarray(A, float)
    A = A[:, None] if A.ndim == 1 else A
    A = (A - A.mean(0)) / np.where(A.std(0) > 0, A.std(0), 1.0)
    return A + 1e-10 * rng.standard_normal(A.shape)


def _count(A: np.ndarray, radius: np.ndarray) -> np.ndarray:
    """Number of other points strictly within `radius` (max norm) of each point."""
    r = np.nextafter(radius, 0.0)
    return cKDTree(A).query_ball_point(A, r, p=np.inf, return_length=True) - 1


def ksg_bits(X: np.ndarray, Y: np.ndarray, k: int = 4, seed: int = 0) -> float:
    """Mutual information I(X; Y) in bits from N paired samples (rows), KSG algorithm 1:

        I = psi(k) + psi(N) - mean[psi(n_x + 1) + psi(n_y + 1)],

    where eps_i is the max-norm distance from sample i to its k-th neighbour in the joint
    space and n_x, n_y count the samples strictly closer than eps_i in X alone and in Y
    alone. Columns are standardized first. The estimate can come out slightly negative
    when the true value is near zero.
    """
    rng = np.random.default_rng(seed)
    X, Y = _prep(X, rng), _prep(Y, rng)
    N = len(X)
    Z = np.hstack([X, Y])
    eps = cKDTree(Z).query(Z, k + 1, p=np.inf)[0][:, -1]
    nx, ny = _count(X, eps), _count(Y, eps)
    nats = digamma(k) + digamma(N) - np.mean(digamma(nx + 1) + digamma(ny + 1))
    return float(nats / LOG2)


def ksg_cmi_bits(X: np.ndarray, Y: np.ndarray, Z: np.ndarray, k: int = 4, seed: int = 0) -> float:
    """Conditional mutual information I(X; Y | Z) in bits (Frenzel and Pompe 2007):

        I = psi(k) - mean[psi(n_xz + 1) + psi(n_yz + 1) - psi(n_z + 1)],

    with eps_i the distance to the k-th neighbour in the joint (X, Y, Z) space and the
    counts taken strictly within eps_i in the (X, Z), (Y, Z) and Z spaces.
    """
    rng = np.random.default_rng(seed)
    X, Y, Z = _prep(X, rng), _prep(Y, rng), _prep(Z, rng)
    J = np.hstack([X, Y, Z])
    eps = cKDTree(J).query(J, k + 1, p=np.inf)[0][:, -1]
    nxz = _count(np.hstack([X, Z]), eps)
    nyz = _count(np.hstack([Y, Z]), eps)
    nz = _count(Z, eps)
    nats = digamma(k) - np.mean(digamma(nxz + 1) + digamma(nyz + 1) - digamma(nz + 1))
    return float(nats / LOG2)


def r2_linear(W: np.ndarray, X: np.ndarray) -> float:
    """Squared correlation between a scalar input W and its best linear estimate from the
    features X (the linear memory capacity of the record for this input), with the same
    small-sample correction as `lmmse_bits`."""
    return float(1.0 - 4.0 ** (-lmmse_bits(np.asarray(W).reshape(len(X), -1), X)))


def r2_from_bits(bits) -> np.ndarray:
    """The R^2 a jointly Gaussian pair would need to hold `bits`: I = -1/2 log2(1 - R^2)."""
    return 1.0 - 4.0 ** (-np.maximum(np.asarray(bits, float), 0.0))


def gaussian_feature_bits(body, part, idx, n_t: int, n_w: int, sigma_a: float, fs: float,
                          channel: str = "force") -> float:
    """Exact I(W; F) in bits for a linear body. W holds the first n_w DCT coefficients of
    the input over n_t samples, i.i.d. N(0, sigma_a^2). F is the readout `part` at the
    sample indices `idx`, with the body started from its stationary thermal law.

    F = S W + n is Gaussian. S comes from the deterministic responses. The noise n is the
    stationary thermal motion, with Cov(y_i, y_j) = C Ad^(i-j) P C^T for i >= j. Then
    I = 1/2 log2 det(I + sigma_a^2 S^T Cov(n)^-1 S).
    """
    C = body.part(part) if isinstance(part, str) else np.atleast_2d(part)
    s = body.discretize(1.0 / fs, channel)
    Phi = L.dct_basis(n_t, n_w)
    Y = L.responses(s, C, Phi[:, None, :])                 # (n_t, m, n_w)
    idx = np.asarray(idx, int)
    m = C.shape[0]
    S = Y[idx].reshape(len(idx) * m, n_w)
    Sn = np.empty((len(idx) * m, len(idx) * m))
    for a, i in enumerate(idx):
        for b, j in enumerate(idx):
            lag = abs(int(i - j))
            blk = C @ np.linalg.matrix_power(s.Ad, lag) @ s.P @ C.T
            Sn[a * m:(a + 1) * m, b * m:(b + 1) * m] = blk if i >= j else blk.T
    G = sigma_a ** 2 * S.T @ np.linalg.solve(Sn, S)
    return L.bits_from_gram(G)


def _mean_se(v) -> tuple[float, float]:
    v = np.asarray(v, float)
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))


# ---------------------------------------------------------------------------------------
# Part 1: checks of the estimator
# ---------------------------------------------------------------------------------------

def gaussian_check(dims=(1, 2, 3), rhos=(0.6, 0.9), sizes=(500, 2000, 8000), reps: int = 4,
                   k: int = 4, seed: int = 0) -> dict:
    """KSG on correlated Gaussians. X and Y each have d columns; column i of Y has
    correlation rho with column i of X and none with the rest, so the joint dimension is
    2 d and I = -(d/2) log2(1 - rho^2). Returns the exact value, the mean bias and the
    standard deviation over `reps` draws, each of shape (len(dims), len(rhos), len(sizes))."""
    rng = np.random.default_rng(seed)
    shape = (len(dims), len(rhos), len(sizes))
    exact, bias, sd = np.empty(shape), np.empty(shape), np.empty(shape)
    for a, d in enumerate(dims):
        for b, rho in enumerate(rhos):
            for c, N in enumerate(sizes):
                est = []
                for r in range(reps):
                    X = rng.standard_normal((N, d))
                    Y = rho * X + np.sqrt(1 - rho ** 2) * rng.standard_normal((N, d))
                    est.append(ksg_bits(X, Y, k, seed=r))
                exact[a, b, c] = -0.5 * d * np.log2(1 - rho ** 2)
                bias[a, b, c] = np.mean(est) - exact[a, b, c]
                sd[a, b, c] = np.std(est, ddof=1)
    return dict(dims=np.array(dims), rhos=np.array(rhos), sizes=np.array(sizes),
                exact=exact, bias=bias, sd=sd)


def square_check(noise: float = 0.3, N: int = 2000, reps: int = 8, k: int = 4, seed: int = 0) -> dict:
    """A record that a linear readout cannot use: Y = W^2 + noise * n with W and n standard
    normal. W and Y are uncorrelated, so the linear estimate is zero. The exact value is
    h(Y) - h(noise * n), with the density of Y integrated numerically."""
    w = np.linspace(-8, 8, 4001)
    y = np.linspace(-6 * noise, 64 + 6 * noise, 12001)[:, None]
    pw = np.exp(-0.5 * w ** 2) / np.sqrt(2 * np.pi)
    py = np.trapezoid(pw * np.exp(-0.5 * ((y - w ** 2) / noise) ** 2) / (noise * np.sqrt(2 * np.pi)), w, axis=1)
    hy = -np.trapezoid(py * np.log(np.maximum(py, 1e-300)), y[:, 0])
    exact = (hy - 0.5 * np.log(2 * np.pi * np.e * noise ** 2)) / LOG2
    rng = np.random.default_rng(seed)
    ksg, lm = [], []
    for r in range(reps):
        W = rng.standard_normal(N)
        Y = W ** 2 + noise * rng.standard_normal(N)
        a, b = _both(W, Y[:, None], k, r)
        ksg.append(a), lm.append(b)
    (km, ks), (lmm, ls) = _mean_se(ksg), _mean_se(lm)
    return dict(exact=float(exact), ksg=km, ksg_se=ks, lmmse=lmm, lmmse_se=ls)


# name: (factory arguments, part, fs, window in s, two input levels sigma_a)
LINEAR_CASES = {
    "rigid leg": (("rigid", {}), "rotor", 4000.0, 0.085, (100.0, 300.0)),
    "SEA leg, ks = 1000": (("sea", {"ks": 1e3}), "rotor", 4000.0, 0.085, (300.0, 1000.0)),
}


def linear_body_check(case: str, level: int = 0, n_w: int = 2, n_feat: int = 3,
                      batch: int = 4000, reps: int = 4, k: int = 4, seed: int = 0) -> dict:
    """Three values of I(W; F) for the same features of a linear body: exact (Gaussian
    covariance), LMMSE and KSG. W = first n_w DCT coefficients of the force, i.i.d.
    N(0, sigma_a^2), with sigma_a the entry `level` of the case; F = the part's coordinate
    at n_feat equally spaced samples (the last is the end of the window). The estimates are
    the mean and standard error over `reps` independent batches of `batch` trajectories
    from the exact sampled simulation."""
    (name, kw), part, fs, T, sas = LINEAR_CASES[case]
    sa = sas[level]
    body = make(name, **kw)
    n_t = int(round(T * fs)) + 1
    idx = np.linspace(0, n_t - 1, n_feat + 1).round().astype(int)[1:]
    Phi = L.dct_basis(n_t, n_w)
    rng = np.random.default_rng(seed)
    ksg, lm = [], []
    for r in range(reps):
        W = sa * rng.standard_normal((batch, n_w))
        u = (W @ Phi.T).T[:, :, None]
        out = L.simulate_linear(body, n_t, 1.0 / fs, batch, u=u, channel="force",
                                parts=(part,), rng=rng)
        F = out[part][idx, :, 0].T
        ksg.append(ksg_bits(W, F, k, seed=r))
        lm.append(lmmse_bits(W, F))
    exact = float(gaussian_feature_bits(body, part, idx, n_t, n_w, sa, fs))
    (km, ks), (lmm, ls) = _mean_se(ksg), _mean_se(lm)
    return dict(exact=exact, ksg=km, ksg_se=ks, lmmse=lmm, lmmse_se=ls, sigma_a=sa,
                dim=n_w + n_feat)


def transfer_entropy_check(q: float = 1e4, ks: float = 1e3, fs: float = 4000.0,
                           batch: int = 4000, reps: int = 4, n_t: int = 400, k: int = 4,
                           seed: int = 0) -> dict:
    """One-step transfer entropy I(u_{k-1}; y_k | y_{k-1}) in bits per sample from a white
    force of variance q to the foot velocity of the SEA leg (y, one number; joint
    dimension 3), by the conditional estimator, beside the exact `linear.one_step_te`."""
    body = make("sea", ks=ks)
    C = np.eye(2 * body.n)[[body.n]]
    exact = float(L.one_step_te(body, C, "force", q, fs=fs))
    rng = np.random.default_rng(seed)
    est = []
    for r in range(reps):
        u = np.sqrt(q) * rng.standard_normal((n_t, batch, 1))
        x = L.simulate_linear(body, n_t, 1.0 / fs, batch, u=u, channel="force",
                              parts=("whole",), rng=rng)["whole"]
        y = x @ C.T
        est.append(ksg_cmi_bits(u[-2], y[-1], y[-2], k, seed=r))
    m, se = _mean_se(est)
    return dict(exact=exact, ksg=m, ksg_se=se)


# ---------------------------------------------------------------------------------------
# Part 2a: the bistable lattice of Nadkarni, Daraio and Kochmann (2014)
# ---------------------------------------------------------------------------------------

LATTICE_LEVELS = (0.05, 0.1, 0.2, 0.35, 0.5, 1.0, 2.0, 4.0)


def lattice_records(level: float, batch: int, rng, n: int = 8, t_pulse: float = 4.0,
                    t_wait: float = 6.0, dt: float = 0.02, read_noise: float = 0.1):
    """One batch of the lattice experiment. A force on node 1 follows half a sine of
    length `t_pulse` with peak W ~ N(0, level^2). The chain (d = 1, K_r = 10, light damping
    0.05, thermal energy 1e-3, the registered values) starts at rest in the well u = 0 with
    thermal velocities. Returns W (batch,), the displacement of every node at the end of
    the pulse and after a further wait `t_wait`, shape (2, batch, n), each read with
    Gaussian noise of standard deviation `read_noise` (the wells are 2 apart), and the
    fraction of trajectories in which node 1 is beyond the barrier u = 1 at the last
    reading."""
    sim = make("bistable_lattice", n=n)
    W = level * rng.standard_normal(batch)
    n_p, n_w = int(round(t_pulse / dt)), int(round(t_wait / dt))
    shape = np.sin(np.pi * (np.arange(n_p) + 0.5) / n_p)

    def u(kk, q, v):
        return (W * shape[kk])[:, None] if kk < n_p else np.zeros((batch, 1))

    out, _ = sim.simulate(n_p + n_w + 1, dt, batch, u=u, rng=rng, parts=("whole",))
    rec = out["whole"][[n_p, n_p + n_w]][:, :, :n]
    sw = float(np.mean(rec[1][:, 0] > 1.0))
    return W, rec + read_noise * rng.standard_normal(rec.shape), sw


def _both(W, F, k, r):
    return ksg_bits(W, F, k, seed=r), lmmse_bits(W[:, None], F)


def lattice_study(levels=LATTICE_LEVELS, batch: int = 1500, reps: int = 3, k: int = 4,
                  seed: int = 0, n: int = 8, read_noise: float = 0.1) -> dict:
    """Information the lattice holds about the peak force, as the input level rises.
    Features: the displacement of node 1 at the end of the pulse and after the wait (two
    numbers; joint dimension 3). Returns mean and standard error over `reps` batches of the
    KSG and LMMSE bits, the linear R^2, and the fraction of runs that switch wells."""
    rng = np.random.default_rng(seed)
    cols = {key: [] for key in ("ksg", "ksg_se", "lmmse", "lmmse_se", "r2", "switched")}
    for lev in levels:
        ks_, lm_, sw_ = [], [], []
        for r in range(reps):
            W, rec, sw = lattice_records(lev, batch, rng, n=n, read_noise=read_noise)
            F = rec[:, :, 0].T
            a, b = _both(W, F, k, r)
            ks_.append(a), lm_.append(b), sw_.append(sw)
        for key, val in zip(("ksg", "ksg_se"), _mean_se(ks_)):
            cols[key].append(val)
        for key, val in zip(("lmmse", "lmmse_se"), _mean_se(lm_)):
            cols[key].append(val)
        cols["r2"].append(float(r2_from_bits(np.mean(lm_))))
        cols["switched"].append(float(np.mean(sw_)))
    res = {key: np.array(val) for key, val in cols.items()}
    res["levels"] = np.array(levels)
    res["gap"] = res["ksg"] - res["lmmse"]
    res["gap_se"] = np.hypot(res["ksg_se"], res["lmmse_se"])
    res["r2_ksg"] = r2_from_bits(res["ksg"])
    return res


def lattice_parts(levels=(0.2, 3.0), nodes=(0, 3, 7), batch: int = 1500, reps: int = 3,
                  k: int = 4, seed: int = 1, n: int = 8) -> dict:
    """Ranking of parts of the lattice by information held about the peak force, by each
    estimator. The record of a node is its displacement at the end of the wait (one
    number). Arrays have shape (len(levels), len(nodes))."""
    rng = np.random.default_rng(seed)
    shape = (len(levels), len(nodes))
    res = {key: np.empty(shape) for key in ("ksg", "ksg_se", "lmmse", "lmmse_se")}
    for a, lev in enumerate(levels):
        acc = {j: ([], []) for j in nodes}
        for r in range(reps):
            W, rec, _ = lattice_records(lev, batch, rng, n=n)
            for j in nodes:
                x, y = _both(W, rec[1][:, [j]], k, r)
                acc[j][0].append(x), acc[j][1].append(y)
        for b, j in enumerate(nodes):
            res["ksg"][a, b], res["ksg_se"][a, b] = _mean_se(acc[j][0])
            res["lmmse"][a, b], res["lmmse_se"][a, b] = _mean_se(acc[j][1])
    res["levels"], res["nodes"] = np.array(levels), np.array(nodes)
    return res


# ---------------------------------------------------------------------------------------
# Part 2b: McGeer's rimless wheel
# ---------------------------------------------------------------------------------------

WHEEL_LEVELS = (0.0002, 0.0005, 0.002, 0.005, 0.01, 0.02, 0.04)
WHEEL = dict(gamma0=0.02, alpha=0.3, sigma=0.75, l=0.5, g=9.81)     # McGeer's worked example


def wheel_records(level: float, batch: int, rng, t_end: float = 6.0, dt: float = 1e-3,
                  read_noise=(0.1, 0.02)):
    """One batch of the wheel experiment. The slope is W = gamma0 + level * z, z ~ N(0, 1),
    around McGeer's worked example (gamma0 = 0.02, alpha0 = 0.3, sigma = 0.75, l = 0.5 m).
    Each wheel starts at the steady speed for gamma0 and rolls for `t_end` seconds with the
    nonlinear stance equation. Record: the distance rolled in spoke steps (footfalls plus
    the fraction of the current step) and the angular speed at the end in units of
    sqrt(g/l), with Gaussian read noise of standard deviations `read_noise`. Returns
    W, the record (batch, 2), and the fraction of wheels that have stopped."""
    from .bodies.contact import mcgeer_steady
    p = WHEEL
    r_gyr = np.sqrt(1 / p["sigma"] ** 2 - 1)
    gol = p["g"] / p["l"]
    W = p["gamma0"] + level * rng.standard_normal(batch)
    sim = make("rimless_wheel", gamma=W[:, None], alpha=p["alpha"], r_gyr=r_gyr, l=p["l"],
               g_over_l=gol, sigma_T2=0.0)
    om0 = mcgeer_steady(p["gamma0"], p["alpha"], r_gyr)["Omega0"] * np.sqrt(gol)
    q = np.full((batch, 1), -p["alpha"])
    v = np.full((batch, 1), om0)
    cache = {"dt": dt, "steps": np.zeros(batch)}
    for _ in range(int(round(t_end / dt))):
        q, v, _a = sim.step(q, v, None, rng, dt, cache)
    dist = cache["steps"] + (q[:, 0] + p["alpha"]) / (2 * p["alpha"])
    X = np.stack([dist, v[:, 0] / np.sqrt(gol)], axis=1)
    X = X + np.array(read_noise) * rng.standard_normal(X.shape)
    return W, X, float(np.mean(cache["rest"]))


def wheel_study(levels=WHEEL_LEVELS, batch: int = 1500, reps: int = 3, k: int = 4,
                seed: int = 0) -> dict:
    """Information the rolling wheel holds about the slope as the spread of slopes rises.
    Three records: distance, final angular speed, and both. Arrays over levels; `*_se` are
    standard errors over `reps` batches. Keys: ksg_<part>, lmmse_<part> for part in
    ("dist", "rate", "both"), `dist_sd` (spread of the distance, in steps), and for the
    pair `gap`, `r2`, `r2_ksg`."""
    rng = np.random.default_rng(seed)
    parts = {"dist": [0], "rate": [1], "both": [0, 1]}
    res = {f"{e}_{p}{s}": [] for e in ("ksg", "lmmse") for p in parts for s in ("", "_se")}
    res["dist_sd"] = []
    for lev in levels:
        acc = {key: [] for key in res}
        for r in range(reps):
            W, X, st = wheel_records(lev, batch, rng)
            acc["dist_sd"].append(X[:, 0].std())
            for p, c in parts.items():
                a, b = _both(W, X[:, c], k, r)
                acc[f"ksg_{p}"].append(a), acc[f"lmmse_{p}"].append(b)
        res["dist_sd"].append(float(np.mean(acc["dist_sd"])))
        for e in ("ksg", "lmmse"):
            for p in parts:
                m, se = _mean_se(acc[f"{e}_{p}"])
                res[f"{e}_{p}"].append(m), res[f"{e}_{p}_se"].append(se)
    res = {key: np.array(val) for key, val in res.items()}
    res["levels"] = np.array(levels)
    res["gap"] = res["ksg_both"] - res["lmmse_both"]
    res["gap_se"] = np.hypot(res["ksg_both_se"], res["lmmse_both_se"])
    res["r2"] = r2_from_bits(res["lmmse_both"])
    res["r2_ksg"] = r2_from_bits(res["ksg_both"])
    return res
