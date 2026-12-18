"""Design directions and dimensionless groups of the series elastic leg (threads T14, T15).

Part 1 asks which changes of the design change what the body holds. The design is the
vector theta of the logarithms of the physical parameters, so one unit of theta is one
e-fold (a factor e = 2.718) of a parameter. The gradient and the Hessian of the bits held,
with respect to theta, come from central finite differences.

Part 2 asks whether the Fisher information about the parameters finds the dimensionless
groups of the leg. The record is the sampled thermal motion of a part, with no input. Its
Fisher matrix in theta is compared with the null space of the dimension matrix.

The leg here is the clamped series elastic leg of `bodies.legs.sea`, with every physical
parameter free and the two dampers given as damper constants (the bench's leg sets them
through damping ratios). `leg()` with its defaults reproduces `bench.make("sea", ks=1e3)`.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import scipy.linalg as sla

from passive_info.information import SIGMA_ENERGY
from passive_info.systems import I_ROT, K_I, M_L, R, ZETA_CONTACT, ZETA_SERIES, reference_m_e

from . import linear as L
from .linear import LinearBody

#: The design parameters of Part 1, in SI units.
MECH = ("m_l", "r", "i_rot", "ks", "k_i", "b_c", "b_s")
#: Part 2 adds the two scales the record's law also depends on.
ALL = MECH + ("sigma_T2", "dt")
#: Exponents of (mass, length, time) for each parameter. Angles are dimensionless.
DIMENSIONS = {
    "m_l": (1, 0, 0),         # link mass, kg
    "r": (0, 1, 0),           # lever arm from joint to foot, m
    "i_rot": (1, 2, 0),       # rotor inertia, kg m^2
    "ks": (1, 2, -2),         # series stiffness, N m / rad
    "k_i": (1, 0, -2),        # ground stiffness, N / m
    "b_c": (1, 0, -1),        # contact damper, N s / m
    "b_s": (1, 2, -1),        # series damper, N m s / rad
    "sigma_T2": (1, 2, -2),   # noise temperature (an energy), J
    "dt": (0, 0, 1),          # sampling time, s
}
#: The textbook groups of the leg as exponent vectors over `ALL`.
KNOWN_GROUPS = {
    "stiffness ratio ks/(k_i r^2)": dict(ks=1, k_i=-1, r=-2),
    "inertia ratio i_rot/(m_l r^2)": dict(i_rot=1, m_l=-1, r=-2),
    "contact damping ratio b_c/sqrt(k_i m_l)": dict(b_c=1, k_i=-0.5, m_l=-0.5),
    "series damping ratio b_s/sqrt(ks i_rot)": dict(b_s=1, ks=-0.5, i_rot=-0.5),
    "thermal angle sigma_T2/ks": dict(sigma_T2=1, ks=-1),
    "sampling dt sqrt(ks/i_rot)": dict(dt=1, ks=0.5, i_rot=-0.5),
}
#: Settings of the legs in `compare.families()`.
LEG_SETTINGS = dict(channel="force", fs=4000.0, t_window=0.085, band_hz=100.0, sigma_a=100.0,
                    eps=1e-9)


# ---------------------------------------------------------------------------------------
# The leg with every parameter free
# ---------------------------------------------------------------------------------------

def nominal(ks: float = 1e3) -> dict:
    """Parameter values of the bench's SEA leg at series stiffness `ks`.

    b_c = 2 zeta_c sqrt(k_i m_e) with m_e = (m_l r^2 + i_rot)/r^2, and
    b_s = 2 zeta_s sqrt(ks i_rot), the two rules the bench uses."""
    return dict(m_l=M_L, r=R, i_rot=I_ROT, ks=float(ks), k_i=K_I,
                b_c=2.0 * ZETA_CONTACT * np.sqrt(K_I * reference_m_e()),
                b_s=2.0 * ZETA_SERIES * np.sqrt(ks * I_ROT),
                sigma_T2=SIGMA_ENERGY ** 2, dt=1.0 / 4000.0)


def leg(m_l: float = M_L, r: float = R, i_rot: float = I_ROT, ks: float = 1e3,
        k_i: float = K_I, b_c: float | None = None, b_s: float | None = None,
        sigma_T2: float = SIGMA_ENERGY ** 2) -> LinearBody:
    """The clamped SEA leg, q = (link angle, rotor angle).

    H = diag(m_l r^2, i_rot), K = ks [[1,-1],[-1,1]] + k_i r^2 e1 e1^T,
    D = b_s [[1,-1],[-1,1]] + b_c r^2 e1 e1^T, and the contact force enters as
    J^T f with J = (-r, 0). Parts: "rotor" and "link" (the two angles) and "spring" (their
    difference, the deflection of the series spring)."""
    nom = nominal(ks)
    b_c = nom["b_c"] if b_c is None else b_c
    b_s = nom["b_s"] if b_s is None else b_s
    couple = np.array([[1.0, -1.0], [-1.0, 1.0]])
    e1 = np.array([[1.0, 0.0], [0.0, 0.0]])
    parts = {"link": np.array([[1.0, 0, 0, 0]]), "rotor": np.array([[0, 1.0, 0, 0]]),
             "spring": np.array([[1.0, -1.0, 0, 0]])}
    params = dict(m_l=m_l, r=r, i_rot=i_rot, ks=ks, k_i=k_i, b_c=b_c, b_s=b_s,
                  sigma_T2=sigma_T2)
    return LinearBody(H=np.diag([m_l * r ** 2, i_rot]), D=b_s * couple + b_c * r ** 2 * e1,
                      K=ks * couple + k_i * r ** 2 * e1,
                      inputs={"force": np.array([[-r, 0.0]]), "motor": np.array([[0.0, 1.0]])},
                      parts=parts, sigma_T2=sigma_T2, name=f"SEA leg {ks:g}", params=params,
                      build=leg)


def theta_of(values: dict, names: Sequence[str] = MECH) -> np.ndarray:
    """theta_i = ln(value of parameter i)."""
    return np.log([values[n] for n in names])


# ---------------------------------------------------------------------------------------
# Finite differences in the logarithms of the parameters
# ---------------------------------------------------------------------------------------

def log_gradient(f: Callable[[np.ndarray], float], theta: np.ndarray, h: float = 1e-3) -> np.ndarray:
    """Central-difference gradient, g_i = [f(theta + h e_i) - f(theta - h e_i)] / (2h).

    With theta the logarithms of the parameters, g_i is the change of f per e-fold of
    parameter i. The error is of order h^2."""
    theta = np.asarray(theta, float)
    g = np.zeros(theta.size)
    for i in range(theta.size):
        e = np.zeros(theta.size)
        e[i] = h
        g[i] = (f(theta + e) - f(theta - e)) / (2.0 * h)
    return g


def log_hessian(f: Callable[[np.ndarray], float], theta: np.ndarray, h: float = 2e-2) -> np.ndarray:
    """Central-difference Hessian.

    H_ii = [f(theta + h e_i) - 2 f(theta) + f(theta - h e_i)] / h^2 and, for i != j,
    H_ij = [f(++) - f(+-) - f(-+) + f(--)] / (4 h^2), the signs being those of the steps
    h e_i and h e_j. The error is of order h^2."""
    theta = np.asarray(theta, float)
    n = theta.size
    f0 = f(theta)
    E = h * np.eye(n)
    H = np.zeros((n, n))
    for i in range(n):
        H[i, i] = (f(theta + E[i]) - 2.0 * f0 + f(theta - E[i])) / h ** 2
        for j in range(i):
            H[i, j] = H[j, i] = (f(theta + E[i] + E[j]) - f(theta + E[i] - E[j])
                                 - f(theta - E[i] + E[j]) + f(theta - E[i] - E[j])) / (4 * h ** 2)
    return H


def leg_information(theta: np.ndarray, part: str = "rotor", names: Sequence[str] = MECH,
                    base: dict | None = None) -> float:
    """Bits the part holds about the contact force profile, at the design exp(theta).

    This is `linear.profile_bits`, 1/2 log2 det(I + sigma_a^2 Z^T Z), with the settings of
    the legs in `compare.families()`. `names` says which parameters theta lists; the others
    keep their values in `base` (default `nominal()`). part is "whole", "rotor", "link" or
    "spring"."""
    p = dict(nominal() if base is None else base)
    p.update({n: float(np.exp(t)) for n, t in zip(names, theta)})
    p.pop("dt", None)
    return L.profile_bits(leg(**p), part, **LEG_SETTINGS)


def directions(ks: float, part: str, h_grad: float = 1e-3, h_hess: float = 2e-2) -> dict:
    """Gradient, Hessian and the Hessian's eigen-decomposition for one part at one design."""
    base = nominal(ks)
    th = theta_of(base)
    f = lambda t: leg_information(t, part, base=base)
    g = log_gradient(f, th, h_grad)
    H = log_hessian(f, th, h_hess)
    w, V = np.linalg.eigh(H)
    order = np.argsort(-np.abs(w))
    return dict(bits=f(th), grad=g, hess=H, eigvals=w[order], eigvecs=V[:, order])


# ---------------------------------------------------------------------------------------
# Dimensional analysis
# ---------------------------------------------------------------------------------------

def dimension_matrix(names: Sequence[str] = ALL) -> np.ndarray:
    """D[a, i] = exponent of base unit a (mass, length, time) in parameter i.

    If the units of mass, length and time are divided by e^{a_M}, e^{a_L}, e^{a_T}, the
    numerical values of the parameters change by theta -> theta + D^T a."""
    return np.array([DIMENSIONS[n] for n in names], float).T


def dimensionless_basis(D: np.ndarray) -> np.ndarray:
    """Orthonormal basis N (columns) of the null space of D, from its SVD.

    A product prod_i p_i^{v_i} is dimensionless exactly when D v = 0, so the columns of N
    span the exponent vectors of all dimensionless products."""
    return sla.null_space(np.asarray(D, float))


def projected_groups(F: np.ndarray, D: np.ndarray) -> dict:
    """Eigen-decomposition of the Fisher metric projected onto the dimensionless products.

    With P = N N^T the orthogonal projector onto null(D), F_P = P F P. Returns its
    eigenvalues (descending), eigenvectors (columns, exponent vectors of candidate
    groups), the share of trace(F) kept by the projection, tr(F_P)/tr(F), and the number
    of eigenvectors needed for 99% of tr(F_P)."""
    N = dimensionless_basis(D)
    P = N @ N.T
    FP = P @ F @ P
    w, V = np.linalg.eigh(0.5 * (FP + FP.T))
    order = np.argsort(-w)
    w, V = w[order], V[:, order]
    for k in range(V.shape[1]):                       # fix signs: largest entry positive
        V[:, k] *= np.sign(V[np.argmax(np.abs(V[:, k])), k])
    share = np.cumsum(w) / np.sum(w)
    return dict(eigvals=w, eigvecs=V, kept=float(np.trace(FP) / np.trace(F)),
                n99=int(np.searchsorted(share, 0.99) + 1), basis=N)


def group_vector(exponents: dict, names: Sequence[str] = ALL) -> np.ndarray:
    """Unit exponent vector of a named product of parameters."""
    v = np.array([float(exponents.get(n, 0.0)) for n in names])
    return v / np.linalg.norm(v)


def known_group_matrix(names: Sequence[str] = ALL) -> np.ndarray:
    """Columns: the unit exponent vectors of `KNOWN_GROUPS` that use only `names`."""
    cols = [group_vector(e, names) for e in KNOWN_GROUPS.values() if set(e) <= set(names)]
    return np.array(cols).T


# ---------------------------------------------------------------------------------------
# Fisher metric of the thermal record
# ---------------------------------------------------------------------------------------

def record_cov(values: dict, part: str = "rotor", n_t: int = 48, eps: float = 1e-5) -> np.ndarray:
    """Covariance of the part's sampled thermal record y_k = C x(k dt) + eps n_k, k < n_t.

    S[k, l] = C exp(A |k-l| dt) P C^T + eps^2 delta_kl, with P the stationary covariance.
    The parts are angles, so eps (the reading noise, in radians) has no units."""
    p = dict(values)
    dt = p.pop("dt")
    body = leg(**p)
    C = body.part(part)
    m = C.shape[0]
    P = body.stationary_cov()
    Ad = sla.expm(body.A * dt)
    blocks, X = [], P @ C.T
    for _ in range(n_t):
        blocks.append(C @ X)
        X = Ad @ X
    S = np.zeros((n_t * m, n_t * m))
    for k in range(n_t):
        for l in range(k + 1):
            S[k * m:(k + 1) * m, l * m:(l + 1) * m] = blocks[k - l]
            S[l * m:(l + 1) * m, k * m:(k + 1) * m] = blocks[k - l].T
    return S + eps ** 2 * np.eye(n_t * m)


def fisher_metric(body: LinearBody | dict, names: Sequence[str] = ALL, part: str = "rotor",
                  n_t: int = 48, dt: float = 1e-3, eps: float = 1e-5, h: float = 1e-4) -> np.ndarray:
    """Fisher information matrix of the part's thermal record about theta = ln(parameters).

    For a zero-mean Gaussian record with covariance S(theta),
    F_ij = 1/2 tr(S^-1 dS_i S^-1 dS_j), with dS_i = [S(theta + h e_i) - S(theta - h e_i)]/(2h).
    `body` is a leg made by `leg()` (or a dict of parameter values); `names` may include
    "sigma_T2" and "dt". In nats per squared e-fold."""
    values = dict(body.params) if isinstance(body, LinearBody) else dict(body)
    values.setdefault("dt", dt)
    S = record_cov(values, part, n_t, eps)
    cho = sla.cho_factor(S)
    W = []
    for n in names:
        up, dn = dict(values), dict(values)
        up[n] *= np.exp(h)
        dn[n] *= np.exp(-h)
        dS = (record_cov(up, part, n_t, eps) - record_cov(dn, part, n_t, eps)) / (2.0 * h)
        W.append(sla.cho_solve(cho, dS))
    F = np.array([[0.5 * np.sum(Wi * Wj.T) for Wj in W] for Wi in W])
    return 0.5 * (F + F.T)


def unit_change_leak(F: np.ndarray, D: np.ndarray) -> float:
    """Largest of a^T D F D^T a / tr(F) over unit vectors a: the share of the metric that
    lies along changes of units. Zero when the record cannot see any change of units."""
    Q = sla.orth(D.T)
    return float(np.linalg.eigvalsh(Q.T @ F @ Q).max() / np.trace(F))


def group_report(ks: float = 1e3, part: str = "rotor", names: Sequence[str] = ALL, **kw) -> dict:
    """Fisher metric, its projection, and the overlap with the known groups.

    `cos[k, j]` is the cosine between projected eigenvector k and known group j.
    `in_known[k]` holds the coefficients of eigenvector k in the (non-orthogonal) basis of
    known groups, by least squares, and `residual[k]` what that basis misses."""
    values = nominal(ks)
    if "dt" in kw:
        values["dt"] = kw.pop("dt")
    F = fisher_metric(values, names, part, **kw)
    D = dimension_matrix(names)
    out = projected_groups(F, D)
    G = known_group_matrix(names)
    coef, *_ = np.linalg.lstsq(G, out["eigvecs"], rcond=None)
    out.update(F=F, D=D, leak=unit_change_leak(F, D), cos=out["eigvecs"].T @ G,
               in_known=coef.T, residual=np.linalg.norm(G @ coef - out["eigvecs"], axis=0),
               rank=int(np.sum(np.linalg.eigvalsh(F) > 1e-8 * np.linalg.eigvalsh(F).max())))
    return out


# ---------------------------------------------------------------------------------------
# A simple stand-in for dimensionless learning (Yuan and Lozano-Duran 2025)
# ---------------------------------------------------------------------------------------

def output_direction(ks: float = 1e3, part: str = "rotor", n: int = 60, width: float = 0.3,
                     seed: int = 0) -> dict:
    """The direction in log-parameter space that best predicts a chosen output.

    Samples n designs uniformly in a box of half-width `width` (in e-folds) around the
    nominal design, computes the output y = bits held by the part, and fits y = a + w.theta
    by least squares. Returns the unit direction w (free), its R^2, and the same for the
    fit restricted to dimensionless products of the mechanical parameters,
    y = a + c.(N^T theta) with N = dimensionless_basis(dimension_matrix(MECH))."""
    rng = np.random.default_rng(seed)
    base = nominal(ks)
    th0 = theta_of(base)
    X = rng.uniform(-width, width, size=(n, th0.size))
    y = np.array([leg_information(th0 + x, part, base=base) for x in X])

    def fit(Z):
        A = np.hstack([np.ones((n, 1)), Z])
        c, *_ = np.linalg.lstsq(A, y, rcond=None)
        r = y - A @ c
        return c[1:], 1.0 - r @ r / np.sum((y - y.mean()) ** 2)

    w, r2 = fit(X)
    N = dimensionless_basis(dimension_matrix(MECH))
    c, r2_dimless = fit(X @ N)
    wd = N @ c
    return dict(w=w / np.linalg.norm(w), r2=float(r2), slope=float(np.linalg.norm(w)),
                w_dimless=wd / np.linalg.norm(wd), r2_dimless=float(r2_dimless),
                dimless_share=float(np.sum((N.T @ w) ** 2) / (w @ w)), X=X, y=y)
