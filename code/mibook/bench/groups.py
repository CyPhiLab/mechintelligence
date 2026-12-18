"""Finding the dimensionless groups that govern what a part holds (threads T15, T14).

The sequel to `design.py`. That module showed that the Fisher metric of a part's thermal
record ranks groups by how well the record identifies them, and that this ranking differs
from the ranking by effect on the bits the part holds about the contact force. This module
compares four ways of finding the governing groups, all on the leg of `design.leg`:

(a) `gradient_metric`: the outer product of the gradient of the bits at one design;
(b) `active_subspace`: the average of that outer product over a box of designs;
(c) `response_fisher`: the Fisher information that the record carries about the design
    through its response to the input;
(d) `posterior_metric`: the Fisher metric of the law of the error left about the input;

and a sample-based search in the manner of dimensionless learning, `itpi_groups`.

The design is theta, the logarithms of ten quantities: the seven leg parameters, the noise
temperature sigma_T2, the sampling time dt and the size sigma_a of the force coefficients.
The record has a fixed number of samples (341) and the force a fixed number of cosine
modes (17), so the window is 340 dt long and nothing with units is held fixed outside
theta. With the nominal values the bits equal `design.leg_information` exactly.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import numpy as np
from scipy.optimize import minimize

from . import linear as L
from .design import (ALL, DIMENSIONS, KNOWN_GROUPS, LEG_SETTINGS, dimensionless_basis, leg,
                     log_gradient, nominal, projected_groups)
from .estimators import ksg_bits

#: The ten quantities the bits depend on.
EXT = ALL + ("sigma_a",)
#: Exponents of (mass, length, time); sigma_a is a force.
DIMS = {**DIMENSIONS, "sigma_a": (1, 1, -2)}
N_T = int(round(LEG_SETTINGS["t_window"] * LEG_SETTINGS["fs"])) + 1          # 341 samples
N_K = int(round(2.0 * LEG_SETTINGS["band_hz"] * LEG_SETTINGS["t_window"]))   # 17 modes
EPS = LEG_SETTINGS["eps"]
PHI = L.dct_basis(N_T, N_K)
PARTS = ("rotor", "link", "spring", "whole")

#: Seven textbook groups that span the dimensionless products of `EXT`.
KNOWN = {**KNOWN_GROUPS, "force group sigma_a r/sqrt(ks sigma_T2)":
         dict(sigma_a=1, r=1, ks=-0.5, sigma_T2=-0.5)}
SHORT = ("stiffness", "inertia", "contact damping", "series damping", "thermal", "sampling",
         "force")

#: Exact invariances of the bits, as exponent vectors over `EXT`.
LEVER = dict(r=1, i_rot=2, ks=2, b_s=2)          # (r, I, ks, bs) -> (c r, c^2 I, c^2 ks, c^2 bs)
FORCE_NOISE = dict(sigma_a=1, sigma_T2=2)        # (sigma_a, sigma_T2) -> (c sigma_a, c^2 sigma_T2)
#: Conservative elements on each part's own coordinate (null in continuous time).
OWN = {"rotor": ("i_rot",), "link": ("m_l", "k_i"), "spring": ("ks",),
       "whole": ("m_l", "r", "i_rot", "ks", "k_i", "b_s")}


def vec(exponents: dict, unit: bool = True) -> np.ndarray:
    """Exponent vector over `EXT` of a product of powers (unit length by default)."""
    v = np.array([float(exponents.get(n, 0.0)) for n in EXT])
    return v / np.linalg.norm(v) if unit else v


def dimension_matrix() -> np.ndarray:
    """D[a, i] = exponent of base unit a (mass, length, time) in quantity i of `EXT`."""
    return np.array([DIMS[n] for n in EXT], float).T


def known_matrix() -> np.ndarray:
    """Columns: unit exponent vectors of the seven groups in `KNOWN`."""
    return np.array([vec(e) for e in KNOWN.values()]).T


def nominal_ext(ks: float = 1e3) -> dict:
    """`design.nominal(ks)` with sigma_a = 100 N added."""
    return {**nominal(ks), "sigma_a": LEG_SETTINGS["sigma_a"]}


def theta0(ks: float = 1e3) -> np.ndarray:
    """theta = ln of the ten nominal values."""
    v = nominal_ext(ks)
    return np.log([v[n] for n in EXT])


# ---------------------------------------------------------------------------------------
# The record and the bits
# ---------------------------------------------------------------------------------------

def _pieces(theta: np.ndarray, part: str):
    p = {n: float(np.exp(t)) for n, t in zip(EXT, theta)}
    dt, sa = p.pop("dt"), p.pop("sigma_a")
    body = leg(**p)
    C = body.part(part)
    s = body.discretize(dt, "force")
    return s, C, sa


def whitened(theta: np.ndarray, part: str, filt: L.Filter | None = None):
    """Z = sigma_a W Y: the response to each force mode, whitened by the thermal noise.

    Y (341 x 17) holds the part's response to each cosine mode of unit size, and W is the
    Kalman whitening filter of the part's thermal record, W S W^T = I. Pass `filt` to
    whiten with the filter of another design. Returns (Z, filter)."""
    s, C, sa = _pieces(theta, part)
    Y = L.responses(s, C, PHI[:, None, :])
    if filt is None:
        filt = L.Filter.build(s, C, N_T, EPS)
    return sa * filt.whiten(Y), filt


def precision_ratio(theta: np.ndarray, part: str) -> np.ndarray:
    """M = I + Z^T Z, the prior covariance of the force coefficients over the posterior
    covariance (both in units of sigma_a^2): cov(w | record) = sigma_a^2 M^-1."""
    Z, _ = whitened(theta, part)
    return np.eye(N_K) + Z.T @ Z


def bits(theta: np.ndarray, part: str = "rotor") -> float:
    """f(theta) = 1/2 log2 det M(theta), the bits the part holds about the force profile."""
    return 0.5 * np.linalg.slogdet(precision_ratio(theta, part))[1] / np.log(2.0)


def gradient(theta: np.ndarray, part: str, h: float = 1e-3) -> np.ndarray:
    """g_i = d bits / d theta_i by central differences, in bits per e-fold."""
    return log_gradient(lambda t: bits(t, part), theta, h)


# ---------------------------------------------------------------------------------------
# Four metrics on designs
# ---------------------------------------------------------------------------------------

def _report(F: np.ndarray, rank_tol: float = 1e-6) -> dict:
    """Projection on the dimensionless products, eigenvectors, and cosines with `KNOWN`."""
    D = dimension_matrix()
    out = projected_groups(F, D)
    w = out["eigvals"]
    Q = np.linalg.qr(D.T)[0]
    out.update(F=F, share=w / w.sum(), rank=int(np.sum(w > rank_tol * w[0])),
               cos=out["eigvecs"].T @ known_matrix(),
               unit_leak=float(np.linalg.eigvalsh(Q.T @ F @ Q).max() / np.trace(F)))
    return out


def gradient_metric(part: str = "rotor", theta: np.ndarray | None = None, ks: float = 1e3) -> dict:
    """Metric (a): G = g g^T with g the gradient of the bits at one design. Rank one.

    Its single direction is g / |g|. Blind to every direction the bits do not change along,
    to first order, at this design."""
    theta = theta0(ks) if theta is None else theta
    g = gradient(theta, part)
    out = _report(np.outer(g, g))
    out.update(grad=g, direction=g / np.linalg.norm(g))
    return out


def sample_designs(center: np.ndarray, spread: float, n: int, seed: int) -> np.ndarray:
    """n designs uniform in the box center +- spread (e-folds) in each of the ten logs."""
    rng = np.random.default_rng(seed)
    return center + rng.uniform(-spread, spread, size=(n, center.size))


def active_subspace(part: str = "rotor", center: np.ndarray | None = None, spread: float = 0.5,
                    n: int = 24, seed: int = 0) -> dict:
    """Metric (b), the active-subspace matrix of Constantine (2015):

        C = (1/n) sum_s g(theta_s) g(theta_s)^T,

    with theta_s uniform in the box center +- spread. Its eigenvectors with non-zero
    eigenvalue span every direction along which the bits change somewhere in the box."""
    center = theta0() if center is None else center
    X = sample_designs(center, spread, n, seed)
    G = np.array([gradient(x, part) for x in X])
    out = _report(G.T @ G / n)
    out.update(grads=G, X=X)
    return out


def response_fisher(part: str = "rotor", theta: np.ndarray | None = None, ks: float = 1e3,
                    h: float = 1e-4) -> dict:
    """Metric (c): Fisher information about theta carried by the response to the input.

    Given the force coefficients w, the record is y ~ N(Y(theta) w, S(theta)). Its Fisher
    matrix about theta is w^T dY_i^T S^-1 dY_j w plus the thermal term
    1/2 tr(S^-1 dS_i S^-1 dS_j) of `design.fisher_metric`. The average of the first term
    over w ~ N(0, sigma_a^2 I) is

        F_ij = sigma_a^2 tr(dY_i^T S^-1 dY_j) = tr(dZ_i^T dZ_j),   dZ_i = sigma_a W dY_i,

    with the whitening filter W held at theta and dY_i a central difference. sigma_T2 and
    sigma_a do not enter Y, so their rows are zero. In nats per squared e-fold."""
    theta = theta0(ks) if theta is None else theta
    Z0, filt = whitened(theta, part)
    dZ = []
    for i, name in enumerate(EXT):
        if name in ("sigma_T2", "sigma_a"):
            dZ.append(np.zeros_like(Z0))
            continue
        e = np.zeros(theta.size)
        e[i] = h
        dZ.append((whitened(theta + e, part, filt)[0] - whitened(theta - e, part, filt)[0]) / (2 * h))
    F = np.array([[np.sum(a * b) for b in dZ] for a in dZ])
    return _report(0.5 * (F + F.T))


def posterior_metric(part: str = "rotor", theta: np.ndarray | None = None, ks: float = 1e3,
                     h: float = 1e-4) -> dict:
    """Metric (d): Fisher metric of the law of the error left about the input.

    After the record is read, the error in the force coefficients is N(0, sigma_a^2 M^-1)
    with M = I + Z^T Z. The Fisher metric of this family of Gaussians over theta is

        Q_ij = 1/2 tr(M^-1 dM_i M^-1 dM_j),

    with dM_i a central difference. Since bits = 1/2 log2 det M, the gradient of the bits
    is g_i = tr(M^-1 dM_i) / (2 ln 2), and the Cauchy-Schwarz inequality gives
    (g.u)^2 <= (N_K / (2 ln^2 2)) u^T Q u for every direction u."""
    theta = theta0(ks) if theta is None else theta
    Mi = np.linalg.inv(precision_ratio(theta, part))
    W = []
    for i in range(theta.size):
        e = np.zeros(theta.size)
        e[i] = h
        W.append(Mi @ (precision_ratio(theta + e, part) - precision_ratio(theta - e, part)) / (2 * h))
    Q = np.array([[0.5 * np.sum(a * b.T) for b in W] for a in W])
    out = _report(0.5 * (Q + Q.T))
    out.update(grad_from_M=np.array([np.trace(a) for a in W]) / (2.0 * np.log(2.0)))
    return out


# ---------------------------------------------------------------------------------------
# Counting the governing groups
# ---------------------------------------------------------------------------------------

def null_directions(part: str) -> np.ndarray:
    """Rows: the three changes of units (rows of D), the lever-arm scaling, the scaling of
    force against noise, and the conservative elements on the part's own coordinate."""
    rows = list(dimension_matrix()) + [vec(LEVER, False), vec(FORCE_NOISE, False)]
    rows += [vec({n: 1}, False) for n in OWN[part]]
    return np.array(rows)


def governing_count(part: str = "rotor") -> dict:
    """Predicted number of governing groups.

    Buckingham: the bits depend on at most dim null(D) = 10 - rank(D) = 7 groups. Each
    invariance that is independent of the changes of units removes one more, so

        count = 10 - rank[rows of D; lever arm; force-noise scaling; own elements].

    Returns the count, the Buckingham bound, and an orthonormal basis `null` (columns) of
    the predicted invariant directions inside the dimensionless products."""
    D = dimension_matrix()
    R = null_directions(part)
    N = dimensionless_basis(D)
    inside = N @ N.T @ R.T                      # each direction with its unit change removed
    U, s, _ = np.linalg.svd(inside, full_matrices=False)
    k = int(np.sum(s > 1e-9 * s[0]))
    return dict(count=int(EXT.__len__() - np.linalg.matrix_rank(R)), buckingham=N.shape[1],
                removed=k, null=U[:, :k])


def null_test(part: str = "rotor", ks: float = 1e3, spread: float = float(np.log(10.0)),
              n: int = 12, step: float = 1.0, seed: int = 0) -> dict:
    """Is f constant along each predicted invariant direction, over a wide box of designs?

    Draws n designs within a decade each way of the nominal one and moves each by `step`
    e-folds along every row of `null_directions`. Returns the largest |change of bits| for
    the exact directions (units, lever arm, force-noise) and for the own-element ones,
    with the spread of the bits over the box for scale."""
    X = sample_designs(theta0(ks), spread, n, seed)
    R = null_directions(part)
    f0 = np.array([bits(x, part) for x in X])
    change = np.array([[bits(x + step * r, part) - f for r in R] for x, f in zip(X, f0)])
    return dict(exact=float(np.abs(change[:, :5]).max()), own=float(np.abs(change[:, 5:]).max()),
                bits_range=float(np.ptp(f0)), bits_mean=float(f0.mean()))


# ---------------------------------------------------------------------------------------
# Dimensionless learning from samples
# ---------------------------------------------------------------------------------------

def poly_r2(P: np.ndarray, y: np.ndarray, degree: int = 3) -> float:
    """Share of the variance of y explained by a polynomial of the given degree in the
    columns of P (all monomials up to that total degree), by least squares."""
    P = np.atleast_2d(P.T).T
    P = (P - P.mean(0)) / P.std(0)
    cols = [np.ones(len(y))]
    d = P.shape[1]
    for total in range(1, degree + 1):
        for idx in np.ndindex(*([total + 1] * d)):
            if sum(idx) == total:
                cols.append(np.prod(P ** np.array(idx), axis=1))
    A = np.array(cols).T
    r = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    return float(1.0 - r @ r / np.sum((y - y.mean()) ** 2))


@lru_cache(maxsize=None)
def design_samples(part: str, ks: float, spread: float, n: int, seed: int):
    """(X, y): n sampled designs around the nominal one and the bits the part holds."""
    X = sample_designs(theta0(ks), spread, n, seed)
    return X, np.array([bits(x, part) for x in X])


def itpi_groups(part: str = "rotor", n_groups: int = 1, n_samples: int = 300, seed: int = 0,
                ks: float = 1e3, spread: float = 0.5, n_start: int = 300) -> dict:
    """Dimensionless learning by mutual information, after Yuan and Lozano-Duran (2025).

    Candidate inputs are Pi_j = exp(a_j . theta) with a_j = N c_j in null(D). The groups
    are chosen to maximise the mutual information with the output y = bits held,

        a* = argmax_a I(Pi_1, ..., Pi_m ; y),

    estimated with `ksg_bits` (k = 4) on n_samples designs. The search is greedy: each new
    group is found with the earlier ones fixed, from n_start random unit vectors c and the
    coordinate axes, the best three polished with Nelder-Mead. Returns the unit exponent
    vectors (columns of `groups`), the estimated bits of mutual information after each
    group, and the variance explained by a cubic polynomial in the groups (`r2`)."""
    X, y = design_samples(part, float(ks), float(spread), int(n_samples), int(seed))
    N = dimensionless_basis(dimension_matrix())
    T = (X - X.mean(0)) @ N
    rng = np.random.default_rng(1000 + seed)
    found, mi, r2 = [], [], []

    def score(c):
        c = c / np.linalg.norm(c)
        return -ksg_bits(np.column_stack(found + [T @ c]), y[:, None], k=4)

    for _ in range(n_groups):
        cands = np.vstack([np.eye(N.shape[1]), rng.standard_normal((n_start, N.shape[1]))])
        vals = np.array([score(c) for c in cands])
        best = None
        for c in cands[np.argsort(vals)[:3]]:
            res = minimize(score, c / np.linalg.norm(c), method="Nelder-Mead",
                           options=dict(maxiter=400, xatol=1e-3, fatol=1e-4))
            if best is None or res.fun < best.fun:
                best = res
        c = best.x / np.linalg.norm(best.x)
        found.append(T @ c)
        mi.append(-best.fun)
        r2.append(poly_r2(np.column_stack(found), y))
    A = np.linalg.lstsq(T @ N.T, np.column_stack(found), rcond=None)[0]
    A /= np.linalg.norm(A, axis=0)
    A *= np.sign(A[np.argmax(np.abs(A), axis=0), np.arange(A.shape[1])])
    return dict(groups=A, mi=np.array(mi), r2=np.array(r2), cos_known=A.T @ known_matrix())


# ---------------------------------------------------------------------------------------
# The comparison
# ---------------------------------------------------------------------------------------

def subspace_cos(v: np.ndarray, B: np.ndarray) -> float:
    """Cosine between the vector v and the span of the columns of B."""
    Q = np.linalg.qr(np.atleast_2d(B.T).T)[0]
    return float(np.linalg.norm(Q.T @ v) / np.linalg.norm(v))


@lru_cache(maxsize=None)
def compare_methods(part: str = "rotor", ks: float = 1e3, spread: float = 0.5, n_as: int = 24,
                    n_samples: int = 300, seeds: Sequence[int] = (0,), n_groups: int = 1) -> dict:
    """All methods for one part at one series stiffness.

    Returns the reports of metrics (a) to (d), the thermal-record metric of `design.py`
    extended to `EXT` for reference, the dimensionless-learning groups for each seed, and
    for each method: the cosine of its leading group with the gradient direction (a), with
    the leading active direction (b), and the variance of the sampled bits explained by a
    cubic in its leading group (`r2`, on the designs of seed 0)."""
    th = theta0(ks)
    a = gradient_metric(part, th)
    b = active_subspace(part, th, spread, n_as, 0)
    c = response_fisher(part, th)
    d = posterior_metric(part, th)
    X, y = design_samples(part, float(ks), float(spread), int(n_samples), 0)
    lead = {"a": a["direction"], "b": b["eigvecs"][:, 0], "c": c["eigvecs"][:, 0],
            "d": d["eigvecs"][:, 0]}
    it = [itpi_groups(part, n_groups, n_samples, s, ks, spread) for s in seeds]
    lead["itpi"] = it[0]["groups"][:, 0]
    r2 = {k: poly_r2((X - X.mean(0)) @ v, y) for k, v in lead.items()}
    r2_two = {k: poly_r2((X - X.mean(0)) @ m["eigvecs"][:, :2], y)
              for k, m in (("b", b), ("c", c), ("d", d))}
    cos_a = {k: float(abs(v @ lead["a"])) for k, v in lead.items()}
    cos_b = {k: float(abs(v @ lead["b"])) for k, v in lead.items()}
    in_b = {k: subspace_cos(v, b["eigvecs"][:, :b["n99"]]) for k, v in lead.items()}
    itpi_cos_b = np.array([abs(r["groups"][:, 0] @ lead["b"]) for r in it])
    itpi_r2 = np.array([r["r2"] for r in it])
    return dict(bits=bits(th, part), a=a, b=b, c=c, d=d, itpi=it, lead=lead, r2=r2,
                r2_two=r2_two, cos_a=cos_a, cos_b=cos_b, in_b=in_b, itpi_cos_b=itpi_cos_b,
                itpi_r2=itpi_r2, itpi_mi=np.array([r["mi"] for r in it]))
