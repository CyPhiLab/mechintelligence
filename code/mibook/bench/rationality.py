"""What the body saves a controller with limited capacity (thread T9).

The model is bounded rationality with two channels (Genewein, Leibfried, Grau-Moya and
Braun 2015). The world W is seen through a first channel that gives an internal variable X,
and a second channel turns X into an action A. The agent maximizes

    E[U(W, A)] - (1/beta1) I(W;X) - (1/beta2) I(X;A).

Here the first channel is the body. W is the force profile of `linear.profile_bits`, and
the part's whitened record is x = Z w + n with n ~ N(0, I), so I(W;X) is the information
the part holds and is fixed by the mechanics. The controller chooses only the second
channel, at a rate R = I(X;A).

Units. The coefficients are measured in units of their standard deviation sigma_a, so
w ~ N(0, I_k) and the Gram matrix G = sigma_a^2 Z^T Z has the mode signal-to-noise ratios
s_i of `relevance.mode_snr` as eigenvalues. Utilities and errors are in units of sigma_a^2.

Task. U(w, a) = -|a - M w|^2 for a matrix M with k columns. The best estimate of w from
the record is what = G (I + G)^-1 x-terms, with covariance S = G (I + G)^-1 and error
covariance (I + G)^-1. For any action A made from X,

    E|A - M w|^2 = tr(M (I + G)^-1 M^T) + E|A - M what|^2,

because the error w - what is independent of X. The first term is the *floor*: the error of
a controller with no rate limit. The second term is the error of describing M what, whose
covariance T = M S M^T has eigenvalues t_j (the *task modes*), in R bits. The best
description is reverse water-filling: D(R) = sum_j min(theta, t_j) with theta set by
R = sum_j 1/2 log2(t_j / theta) over the modes with t_j > theta.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp

from . import approaches as ap
from . import linear as L

LN2 = np.log(2.0)
_TOL = 1e-12


# ---------------------------------------------------------------------------------------
# Tasks and task modes
# ---------------------------------------------------------------------------------------

def gram(body, part="whole", channel: str = "force", t_window: float = 0.085,
         fs: float = 4000.0, band_hz: float = 100.0, sigma_a: float = 100.0,
         eps: float = 1e-9) -> np.ndarray:
    """The Gram matrix G = sigma_a^2 Z^T Z of a part's whitened record x = Z w + n. Its
    eigenvalues are `relevance.mode_snr` and 1/2 log2 det(I + G) is `linear.profile_bits`."""
    C, s, n_t, k, Y = ap._setup(body, part, channel, t_window, fs, band_hz)
    Z = L.Filter.build(s, C, n_t, eps).whiten(Y)
    G = sigma_a ** 2 * (Z.T @ Z)
    return 0.5 * (G + G.T)


def low_pass(k: int, m: int) -> np.ndarray:
    """The task matrix that keeps the first m of k profile coefficients (the slowest m
    cosine modes of the force) and ignores the rest: shape (m, k)."""
    return np.eye(k)[:m]


def modes_from_gram(G: np.ndarray, M: np.ndarray | None = None) -> dict:
    """Task modes from a Gram matrix G and a task matrix M (identity if None).

    t      eigenvalues of T = M G (I + G)^-1 M^T, largest first (zero ones dropped);
    floor  tr(M (I + G)^-1 M^T), the error with no rate limit;
    prior  tr(M M^T) = floor + sum(t), the error with no information;
    s      eigenvalues of G (the part's mode signal-to-noise ratios), largest first;
    bits   I(W;X) = 1/2 log2 det(I + G)."""
    G = np.atleast_2d(np.asarray(G, float))
    k = G.shape[0]
    M = np.eye(k) if M is None else np.atleast_2d(np.asarray(M, float))
    E = np.linalg.inv(np.eye(k) + G)                  # error covariance of w given x
    T = M @ (np.eye(k) - E) @ M.T
    t = np.clip(np.linalg.eigvalsh(0.5 * (T + T.T))[::-1], 0.0, None)
    prior = float(np.trace(M @ M.T))
    t = t[t > _TOL * max(prior, 1.0)]
    s = np.clip(np.linalg.eigvalsh(G)[::-1], 0.0, None)
    return dict(t=t, floor=float(np.trace(M @ E @ M.T)), prior=prior, s=s,
                bits=float(0.5 * np.sum(np.log1p(s)) / LN2))


def task_modes(body, part="whole", M: np.ndarray | None = None, **kw) -> dict:
    """Task modes of a body part for the task U = -|A - M w|^2: see `modes_from_gram`.
    Keyword arguments are those of `gram` (window, band, sigma_a, eps)."""
    return modes_from_gram(gram(body, part, **kw), M)


def free_modes(M: np.ndarray | None = None, k: int | None = None) -> dict:
    """The task seen through a free first channel: the source M w itself, with covariance
    M M^T (eigenvalues t), no floor. A first channel of C bits chosen for the task leaves
    the error `describe(t, C)`: this is the rate-distortion function of M w."""
    M = np.eye(k) if M is None else np.atleast_2d(np.asarray(M, float))
    t = np.clip(np.linalg.eigvalsh(M @ M.T)[::-1], 0.0, None)
    prior = float(t.sum())
    return dict(t=t[t > _TOL * max(prior, 1.0)], floor=0.0, prior=prior)


def _modes(body, part, M, kw) -> dict:
    return body if isinstance(body, dict) else task_modes(body, part, M, **kw)


# ---------------------------------------------------------------------------------------
# Reverse water-filling and its inverse
# ---------------------------------------------------------------------------------------

def _at_level(t: np.ndarray, theta: float) -> tuple[float, float]:
    """(rate in bits, error) of reverse water-filling at level theta."""
    on = t > theta
    return float(0.5 * np.sum(np.log(t[on] / theta)) / LN2), float(np.sum(np.minimum(t, theta)))


def describe(t, rate: float) -> float:
    """Reverse water-filling: the smallest mean squared error of describing independent
    Gaussian components with variances t in `rate` bits, sum_j min(theta, t_j) with
    rate = sum_j max(0, 1/2 log2(t_j / theta))."""
    t = np.asarray(t, float)
    if t.size == 0:
        return 0.0
    if rate <= 0:
        return float(t.sum())
    f = lambda u: _at_level(t, np.exp(u))[0] - rate
    hi = np.log(t.max())
    lo = hi - 1.0
    while f(lo) < 0:
        lo -= 2.0 * (hi - lo)
    return _at_level(t, np.exp(brentq(f, lo, hi, xtol=1e-14, rtol=1e-14)))[1]


def rate_utility(body, part="whole", M: np.ndarray | None = None, rates=(), **kw) -> np.ndarray:
    """The rate-utility curve: the largest expected utility E[-|A - M w|^2] (units of
    sigma_a^2) of a controller that receives R bits about the part, for each R in `rates`:

        U(R) = -floor - sum_j min(theta, t_j),   R = sum_j max(0, 1/2 log2(t_j / theta)).

    `body` may also be a dict from `task_modes`, `modes_from_gram` or `free_modes`."""
    m = _modes(body, part, M, kw)
    return np.array([-(m["floor"] + describe(m["t"], R)) for R in np.atleast_1d(rates)])


def rate_for_error(body, error: float, part="whole", M: np.ndarray | None = None, **kw) -> float:
    """The smallest controller rate (bits) at which the expected error E|A - M w|^2 is
    `error` (units of sigma_a^2). Infinite if the error is at or below the part's floor,
    zero if it is at or above the error with no information."""
    m = _modes(body, part, M, kw)
    t, excess = m["t"], error - m["floor"]
    if excess <= 0:
        return np.inf
    if excess >= t.sum():
        return 0.0
    f = lambda u: _at_level(t, np.exp(u))[1] - excess
    hi = np.log(t.max())
    lo = hi - 1.0
    while f(lo) > 0:
        lo -= 2.0 * (hi - lo)
    return _at_level(t, np.exp(brentq(f, lo, hi, xtol=1e-14, rtol=1e-14)))[0]


# ---------------------------------------------------------------------------------------
# The free-energy form
# ---------------------------------------------------------------------------------------

def mode_thresholds(body, part="whole", M: np.ndarray | None = None, **kw) -> np.ndarray:
    """The values of beta2 at which the task modes switch on, smallest first:
    beta_j = 1 / (2 t_j), with the rate counted in nats and utility in units of sigma_a^2.
    Task mode j is described only when beta2 > beta_j."""
    return 1.0 / (2.0 * _modes(body, part, M, kw)["t"])


def aligned_thresholds(s, weights) -> np.ndarray:
    """Thresholds when the task weights the part's own modes: M = diag(m_i) in the basis of
    the modes, so t_i = m_i^2 s_i / (1 + s_i) and beta_i = (1 + s_i) / (2 m_i^2 s_i)."""
    s, w = np.asarray(s, float), np.asarray(weights, float)
    return (1.0 + s) / (2.0 * w ** 2 * s)


def free_energy_curve(body, betas, part="whole", M: np.ndarray | None = None, **kw) -> dict:
    """For each beta2 in `betas`, the optimum of E[U] - (1/beta2) I(X;A) (rate in nats).

    The optimum is reverse water-filling at the level theta = 1 / (2 beta2): task mode j
    gets 1/2 ln(2 beta2 t_j) nats if t_j > theta and nothing otherwise. Returns arrays
    `rate_bits`, `utility`, `free_energy` and `active` (the number of modes switched on)."""
    m = _modes(body, part, M, kw)
    t = m["t"]
    out = dict(rate_bits=[], utility=[], free_energy=[], active=[])
    for b in np.atleast_1d(betas):
        R, D = _at_level(t, 1.0 / (2.0 * b))
        out["rate_bits"].append(R)
        out["utility"].append(-(m["floor"] + D))
        out["free_energy"].append(-(m["floor"] + D) - R * LN2 / b)
        out["active"].append(int(np.sum(t > 1.0 / (2.0 * b))))
    return {k: np.array(v) for k, v in out.items()}


# ---------------------------------------------------------------------------------------
# What the body saves, and what its fixed channel costs
# ---------------------------------------------------------------------------------------

def bits_saved(read, instead, error: float) -> float:
    """Bits saved by the body: the reduction in the controller rate needed to reach the
    expected error `error` when the part `read` is read in place of the part `instead`,

        R_instead(error) - R_read(error).

    Both arguments are dicts from `task_modes`. Infinite when `instead` cannot reach the
    error at any rate (the error is below its floor) and `read` can."""
    return rate_for_error(instead, error) - rate_for_error(read, error)


def body_price(modes: dict, M: np.ndarray | None = None, k: int | None = None) -> dict:
    """The price of the body's fixed first channel, against a first channel of the same
    information budget C = I(W;X) that is free to be chosen for the task.

    free_error    the error of the free channel at C bits (rate-distortion of M w);
    gap           floor - free_error >= 0, the extra error of the body (no rate limit);
    matched_bits  the budget C' at which the free channel has the body's floor;
    wasted_bits   C - C' >= 0, the bits the body holds that the task cannot use.

    For M = I the gap is (arithmetic mean - geometric mean) of 1 / (1 + s_i), times k."""
    free = free_modes(M, k if k is not None else modes["s"].size)
    C = modes["bits"]
    free_error = describe(free["t"], C)
    matched = rate_for_error(free, modes["floor"])
    return dict(bits=C, floor=modes["floor"], free_error=free_error,
                gap=modes["floor"] - free_error, matched_bits=matched,
                wasted_bits=C - matched)


# ---------------------------------------------------------------------------------------
# The Fisher side: an environmental property in place of a force
# ---------------------------------------------------------------------------------------

def _leg(ks, part):
    from mibook import parameters as pm
    from . import t11
    b = t11.leg(ks)
    return b, t11.positions(b, pm.part_rows(ks, part)), t11.EPS


def _shift(body, delta: float):
    return body.with_params(k_c=body.params["k_c"] * np.exp(delta))


def kl_vs_fisher(ks=1e3, part="rotor", steps=(0.4, 0.2, 0.1, 0.05, 0.025),
                 t_window: float = 0.085, fs: float = 4000.0) -> dict:
    """The Kullback-Leibler divergence between the laws of a leg part's thermal record on
    two grounds, against the Fisher information F about theta = log k_c:

        KL(theta || theta + h) = 1/2 F h^2 + O(h^3).

    Returns F (`linear.window_fisher`), and for each step h the one-sided divergences, the
    relative error of each against 1/2 F h^2 (`rel_up`, `rel_dn`, first order in h) and of
    their mean (`rel_sym`, second order in h)."""
    b, C, eps = _leg(ks, part)
    n_t = int(round(t_window * fs)) + 1
    F = L.window_fisher(b, "k_c", C, n_t, fs, eps)
    up = np.array([L.window_kl(b, _shift(b, h), C, n_t, fs, eps) for h in steps])
    dn = np.array([L.window_kl(b, _shift(b, -h), C, n_t, fs, eps) for h in steps])
    q = 0.5 * F * np.asarray(steps) ** 2
    return dict(F=F, steps=np.asarray(steps), kl_up=up, kl_dn=dn, rel_up=up / q - 1.0,
                rel_dn=dn / q - 1.0, rel_sym=0.5 * (up + dn) / q - 1.0)


def fisher_information_bound(ks=1e3, part="rotor", sigma: float = 0.1, n_quad: int = 9,
                             n_mc: int = 400, seed: int = 0, t_window: float = 0.085,
                             fs: float = 4000.0) -> dict:
    """Mutual information (nats) between theta = log k_c ~ N(0, sigma^2) and a leg part's
    thermal record, against two expressions in the Fisher information F(theta):

        local   1/2 ln(1 + sigma^2 F(0))         (exact when the record is linear in theta
                                                  with Gaussian noise);
        bound   1/2 ln(1 + sigma^2 E[F(theta)])  (an upper bound: Efroimovich 1980).

    The prior is replaced by its Gauss-Hermite nodes theta_j with weights p_j. The mutual
    information of that discrete prior, sum_i p_i E_i[ln p_i(x) - ln sum_j p_j p_j(x)], is
    estimated from `n_mc` sampled records per node (fixed seed); `se` is its standard
    error. Log-likelihoods come from each ground's Kalman filter. Also returned:
    `kl_bound` = sum_ij p_i p_j KL(i || j) >= I, computed exactly."""
    b, C, eps = _leg(ks, part)
    n_t = int(round(t_window * fs)) + 1
    x, p = np.polynomial.hermite_e.hermegauss(n_quad)
    p = p / p.sum()
    bodies = [_shift(b, sigma * xi) for xi in x]
    filters = [L.Filter.build(bj.discretize(1.0 / fs), C, n_t, eps) for bj in bodies]
    F = np.array([L.window_fisher(bj, "k_c", C, n_t, fs, eps) for bj in bodies])
    rng = np.random.default_rng(seed)
    mi, var = 0.0, 0.0
    for i, bi in enumerate(bodies):
        Y = L.simulate_linear(bi, n_t, 1.0 / fs, n_mc, rng=rng)["whole"] @ C.T
        Y = Y + eps * rng.standard_normal(Y.shape)
        Y = np.transpose(Y, (0, 2, 1))                               # (n_t, m, batch)
        ll = np.array([-0.5 * np.sum(f.whiten(Y) ** 2, axis=0) - 0.5 * f.logdet.sum()
                       for f in filters])                           # (n_quad, batch)
        g = ll[i] - logsumexp(ll + np.log(p)[:, None], axis=0)
        mi += p[i] * g.mean()
        var += p[i] ** 2 * g.var(ddof=1) / n_mc
    kl = sum(p[i] * p[j] * L.window_kl(bodies[i], bodies[j], C, n_t, fs, eps)
             for i in range(n_quad) for j in range(n_quad) if i != j)
    return dict(mi=float(mi), se=float(np.sqrt(var)), F0=float(F[n_quad // 2]),
                local=float(0.5 * np.log1p(sigma ** 2 * F[n_quad // 2])),
                bound=float(0.5 * np.log1p(sigma ** 2 * np.sum(p * F))),
                kl_bound=float(kl), sigma=sigma)


# ---------------------------------------------------------------------------------------
# The two-channel optimum and the table of the note
# ---------------------------------------------------------------------------------------

def two_channel_error(M: np.ndarray | None, k: int, first_bits: float, second_bits: float) -> float:
    """The smallest error E|A - M w|^2 when both channels are free, with I(W;X) <= first_bits
    and I(X;A) <= second_bits: the rate-distortion function of M w at min(first, second)
    bits. (I(W;A) is at most the smaller budget, and the choice A = X attains it.)"""
    return describe(free_modes(M, k)["t"], min(first_bits, second_bits))


def leg_table(task: str = "estimate", fractions=(0.9, 0.5), rates=(10.0, 20.0),
              n_low: int = 4) -> dict:
    """The numbers of the note for the leg designs of `compare.families()`.

    `task` is "estimate" (M = I) or "slow" (M = `low_pass(k, n_low)`). Errors are fractions
    of the error with no information. For each design, reading the rotor: bits held, floor,
    error at each rate in `rates`, the free channel's error at the same bits, the wasted
    bits, the first and last threshold of beta2, and for each target in `fractions` the
    controller rate needed from the rotor, the link and the whole body (`need`). The entry
    "free" holds the rate a free first channel needs for each target."""
    from . import compare
    fam = compare.families()[0]
    kw = dict(channel=fam.channel, t_window=fam.t_window, fs=fam.fs, band_hz=fam.band_hz,
              sigma_a=fam.sigma_a, eps=fam.eps)
    k = max(1, int(round(2.0 * fam.band_hz * fam.t_window)))
    M = None if task == "estimate" else low_pass(k, n_low)
    free = free_modes(M, k)
    out = {"free": {f: rate_for_error(free, f * free["prior"]) for f in fractions}}
    for label, body, part in fam.items:
        m = task_modes(body, part, M, **kw)
        price = body_price(m, M, k)
        th = mode_thresholds(m)
        need = {part: {f: rate_for_error(m, f * m["prior"]) for f in fractions}}
        for other in ("link", "whole"):
            if other == "whole" or other in body.parts:
                mo = task_modes(body, other, M, **kw)
                need[other] = {f: rate_for_error(mo, f * mo["prior"]) for f in fractions}
        out[label] = dict(
            bits=m["bits"], floor=m["floor"] / m["prior"],
            error={R: -rate_utility(m, rates=[R])[0] / m["prior"] for R in rates},
            free_error=price["free_error"] / m["prior"], wasted_bits=price["wasted_bits"],
            matched_bits=price["matched_bits"], first_threshold=float(th[0]),
            last_threshold=float(th[-1]), need=need)
    return out
