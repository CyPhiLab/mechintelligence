"""Redundant, unique and synergistic information in a body (thread T13).

A *partial information decomposition* splits the information that two sources A1, A2 hold
about a target T into four parts that add up as

    I(T; A1)     = R + U1,
    I(T; A2)     = R + U2,
    I(T; A1, A2) = R + U1 + U2 + Syn,

with R the redundant part (available from either source), U_i the part unique to source i
and Syn the synergistic part (available only from both together). The three equations leave
one free choice, the redundancy R. This module computes, for Gaussian variables:

- Williams and Beer's (2010) redundancy I_min, the average over target values of the
  smaller *specific information*;
- the minimum-mutual-information redundancy ("MMI", Barrett 2015), R = min(I1, I2);
- SURD's terms (Martinez-Sanchez, Arranz and Lozano-Duran 2024), through the assignment
  step already in `approaches`;
- the redundancy lattice of Williams and Beer for two or three sources.

It then applies them to pairs of parts of the benchmark bodies and to the pair
(body state, action) of a leg under feedback.
"""
from __future__ import annotations

import itertools

import numpy as np

from .. import bridges
from . import approaches as ap
from . import make

LOG2 = np.log(2.0)


def _mi_bits(S: np.ndarray, a, b) -> float:
    """I(a; b) in bits for a zero-mean Gaussian with covariance S."""
    return bridges._gauss_cond_mi(S, a, b) / LOG2


def mmi_split(i1: float, i2: float, i12: float) -> dict:
    """The minimum-mutual-information decomposition from the three mutual informations:

        R = min(I1, I2),  U1 = I1 - R,  U2 = I2 - R,  Syn = I12 - max(I1, I2).

    Also returns the pair term I12 - I1 - I2 = Syn - R (positive: net synergy)."""
    r = min(i1, i2)
    return dict(I1=i1, I2=i2, I12=i12, R=r, U1=i1 - r, U2=i2 - r, Syn=i12 - max(i1, i2),
                pair=i12 - i1 - i2)


def mmi_pid(S: np.ndarray, groups) -> dict:
    """Minimum-mutual-information decomposition of a joint Gaussian, in bits.

    `S` is the joint covariance and `groups = (target, source1, source2)` three lists of
    indices. With I1 = I(T; A1), I2 = I(T; A2), I12 = I(T; A1, A2):

        R = min(I1, I2),  U1 = I1 - R,  U2 = I2 - R,  Syn = I12 - max(I1, I2).

    For a scalar target this is also the decomposition of Williams and Beer (I_min) and of
    SURD with two sources (see `imin_gaussian_quadrature`)."""
    t, a1, a2 = (list(g) for g in groups)
    return mmi_split(_mi_bits(S, t, a1), _mi_bits(S, t, a2), _mi_bits(S, t, a1 + a2))


def gaussian_specific_information(S: np.ndarray, target, source, tvals: np.ndarray) -> np.ndarray:
    """Specific information of a Gaussian source about the target values `tvals`
    (one row per value), in bits: the divergence of p(a | t) from p(a),

        i(t) = 1/2 [tr(Sa^-1 Sa|t) - d + m(t)^T Sa^-1 m(t) + ln det Sa / det Sa|t] / ln 2,

    with Sa the covariance of the source, Sa|t its covariance given the target, d its
    dimension and m(t) = S_at S_tt^-1 t its mean given T = t. Its average over t is I(T; A).
    The same quantity is E_{a|t} log p(t | a) / p(t), the form used by Williams and Beer."""
    t, a = list(target), list(source)
    Sa = S[np.ix_(a, a)]
    Sat = S[np.ix_(a, t)]
    G = Sat @ np.linalg.inv(S[np.ix_(t, t)])
    Sc = ap._cond_cov(S, a, t)
    M = np.atleast_2d(tvals) @ G.T                              # means given t
    quad = np.einsum("ni,ij,nj->n", M, np.linalg.inv(Sa), M)
    const = (np.trace(np.linalg.solve(Sa, Sc)) - len(a)
             + np.linalg.slogdet(Sa)[1] - np.linalg.slogdet(Sc)[1])
    return 0.5 * (const + quad) / LOG2


def imin_gaussian_quadrature(S: np.ndarray, groups, n_q: int = 60) -> dict:
    """Williams and Beer's I_min for a Gaussian target of dimension 1 or 2 and two Gaussian
    sources, by Gauss-Hermite quadrature over the target value:

        I_min = E_t min(i_1(t), i_2(t)),

    with i_k(t) the specific information of source k (`gaussian_specific_information`).
    Returns the Williams-Beer terms R = I_min, U_k = I_k - R, Syn = I12 - I1 - I2 + R, and
    SURD's terms for the same two sources, computed by `approaches._surd_assign` on the
    same specific informations (keys with the prefix `surd_`)."""
    t, a1, a2 = (list(g) for g in groups)
    if len(t) > 2:
        raise NotImplementedError("target of dimension 1 or 2 only")
    x, w = np.polynomial.hermite_e.hermegauss(n_q)
    w = w / w.sum()
    if len(t) == 1:
        U, W = x[:, None], w
    else:
        U = np.array([(p, q) for p in x for q in x])
        W = np.array([p * q for p in w for q in w])
    tv = U @ np.linalg.cholesky(S[np.ix_(t, t)]).T
    spec = {(0,): gaussian_specific_information(S, t, a1, tv),
            (1,): gaussian_specific_information(S, t, a2, tv),
            (0, 1): gaussian_specific_information(S, t, a1 + a2, tv)}
    i1, i2, i12 = (float(W @ spec[c]) for c in ((0,), (1,), (0, 1)))
    r = float(W @ np.minimum(spec[(0,)], spec[(1,)]))
    Rs, Ss = ap._surd_assign(spec, W, 2)
    return dict(I1=i1, I2=i2, I12=i12, R=r, U1=i1 - r, U2=i2 - r, Syn=i12 - i1 - i2 + r,
                surd_R=Rs[(0, 1)], surd_U1=Rs[(0,)], surd_U2=Rs[(1,)], surd_Syn=Ss[(0, 1)])


# -- Two scalar parts: closed form --------------------------------------------------------

def two_part_closed_form(s1: float, s2: float, rho: float) -> dict:
    """Two scalar readings Y_k = g_k T + n_k of a scalar Gaussian target, in bits.

    s_k = g_k^2 var(T) / var(n_k) is the signal-to-noise ratio of reading k, and `rho` is
    the correlation of the two noises, counted positive when the noises move the two
    readings the same way as the target does (rho = corr(n1, n2) * sign(g1 g2)). Then

        s12 = (s1 + s2 - 2 rho sqrt(s1 s2)) / (1 - rho^2)

    is the signal-to-noise ratio of the pair, I_k = 1/2 log2(1 + s_k), and with reading b
    the better one (s_b >= s_w):

        R   = 1/2 log2(1 + s_w),
        U_b = 1/2 log2[(1 + s_b) / (1 + s_w)],   U_w = 0,
        Syn = 1/2 log2[1 + (sqrt(s_w) - rho sqrt(s_b))^2 / ((1 - rho^2)(1 + s_b))].

    Syn is zero only at rho = sqrt(s_w / s_b). The pair term Syn - R = I12 - I1 - I2 is
    positive exactly when rho > rho_plus or rho < rho_minus, with

        rho_plus = sqrt(s1 s2) / (q - 1),  rho_minus = -sqrt(s1 s2) / (q + 1),
        q = sqrt((1 + s1)(1 + s2)).
    """
    s12 = (s1 + s2 - 2 * rho * np.sqrt(s1 * s2)) / (1 - rho ** 2)
    sw, sb = min(s1, s2), max(s1, s2)
    h = lambda s: 0.5 * np.log2(1 + s)
    syn = h((np.sqrt(sw) - rho * np.sqrt(sb)) ** 2 / ((1 - rho ** 2) * (1 + sb)))
    q = np.sqrt((1 + s1) * (1 + s2))
    out = mmi_split(h(s1), h(s2), h(s12))
    out.update(s12=s12, Syn_formula=syn, rho_zero=np.sqrt(sw / sb),
               rho_plus=np.sqrt(s1 * s2) / (q - 1), rho_minus=-np.sqrt(s1 * s2) / (q + 1))
    return out


def two_reading_cov(g1: float, g2: float, v1: float, v2: float, c: float) -> np.ndarray:
    """Joint covariance of (T, Y1, Y2) for Y_k = g_k T + n_k, var(T) = 1, noise variances
    v1, v2 and noise correlation c."""
    g = np.array([g1, g2])
    N = np.array([[v1, c * np.sqrt(v1 * v2)], [c * np.sqrt(v1 * v2), v2]])
    return np.block([[np.ones((1, 1)), g[None]], [g[:, None], np.outer(g, g) + N]])


def static_snapshot_cov(K: np.ndarray, J: np.ndarray, sigma_f: float, sigma_T2: float) -> np.ndarray:
    """Joint covariance of (f, x) for a body held by the stiffness matrix K under a constant
    force f ~ N(0, sigma_f^2) entering as J^T f, read at one instant in thermal equilibrium:
    x = K^-1 J^T f + n with n ~ N(0, sigma_T2 K^-1). Index 0 is the force."""
    Ki = np.linalg.inv(K)
    g = Ki @ np.ravel(J)
    return np.block([[np.array([[sigma_f ** 2]]), sigma_f ** 2 * g[None]],
                     [sigma_f ** 2 * g[:, None], sigma_f ** 2 * np.outer(g, g) + sigma_T2 * Ki]])


# -- Williams and Beer's lattice for two or three sources ----------------------------------

def _antichains(n: int) -> list:
    subs = [frozenset(c) for r in range(1, n + 1) for c in itertools.combinations(range(n), r)]
    out = []
    for r in range(1, len(subs) + 1):
        for col in itertools.combinations(subs, r):
            if all(not (a < b or b < a) for a, b in itertools.combinations(col, 2)):
                out.append(frozenset(col))
    return out


def williams_beer_lattice(mi: dict, n: int) -> dict:
    """Atoms of Williams and Beer's redundancy lattice for n = 2 or 3 sources and a scalar
    Gaussian target, from the mutual information `mi[S]` of each subset S (sorted tuples).

    A node is a collection of subsets none of which contains another (4 nodes for n = 2,
    18 for n = 3). Its redundancy is I_min(alpha) = min over the subsets in alpha of mi,
    which is exact for a scalar Gaussian target. Node alpha is below beta when every subset
    in beta contains some subset in alpha. The atoms Pi solve
    I_min(alpha) = sum of Pi(beta) over beta at or below alpha. Keys are tuples of tuples."""
    nodes = _antichains(n)
    below = lambda a, b: all(any(A <= B for A in a) for B in b)
    red = {a: min(mi[tuple(sorted(A))] for A in a) for a in nodes}
    order = sorted(nodes, key=lambda a: sum(below(b, a) for b in nodes))
    Pi = {}
    for a in order:
        Pi[a] = red[a] - sum(Pi[b] for b in Pi if below(b, a))
    return {tuple(sorted(tuple(sorted(A)) for A in a)): v for a, v in Pi.items()}


# -- The three benchmark families ---------------------------------------------------------

def _family_pairs(fam) -> list:
    """(label, body, selector 1, selector 2, name 1, name 2) for the pairs studied in each
    family: rotor angle and link angle of each series elastic leg; pairs of five nodes of
    the network; pairs of the seven vibrissa coordinates."""
    out = []
    if fam.name == "legs":
        for label, body, _ in fam.items:
            if "link" in body.parts:
                out.append((label, body, body.part("rotor"), body.part("link"), "rotor", "link"))
    elif fam.name == "network":
        body = fam.items[0][1]
        names = [f"node{i}" for i in (1, 2, 11, 23, 26)]
        names = [nm for nm in names if nm in body.parts] or [it[0] for it in fam.items[:5]]
        for a, b in itertools.combinations(names, 2):
            out.append((f"{a}+{b}", body, body.part(a), body.part(b), a, b))
    else:
        for (la, body, Ca), (lb, _, Cb) in itertools.combinations(fam.items, 2):
            out.append((f"{la}+{lb}", body, Ca, Cb, la, lb))
    return out


def family_pid(fam) -> list:
    """Decomposition of the bits about the mean force over the family's window, for pairs of
    parts of a benchmark family (`compare.families()`), in bits.

    The target is scalar: the single coefficient of a force profile that is constant over
    the window, with standard deviation `fam.sigma_a`. Each source is the record of one part
    over the window with the body's thermal noise. I1, I2 and I12 come from
    `approaches.coordinate_game`; the split is `mmi_split`, which for this scalar Gaussian
    target is also Williams and Beer's and SURD's:

        R = min(I1, I2),  U_k = I_k - R,  Syn = I12 - max(I1, I2).

    Returns one dict per pair with those terms, the names of the two parts and `pair`,
    the pair term I12 - I1 - I2."""
    kw = dict(channel=fam.channel, t_window=fam.t_window, fs=fam.fs,
              band_hz=1 / (2 * fam.t_window), sigma_a=fam.sigma_a, eps=fam.eps)
    rows, games = [], {}
    for label, body, C1, C2, n1, n2 in _family_pairs(fam):
        nu = ap.coordinate_game(body, [C1, C2], **kw)
        cache = games.setdefault(id(body), {})
        i1 = cache.setdefault(n1, nu((0,)))
        i2 = cache.setdefault(n2, nu((1,)))
        r = mmi_split(i1, i2, nu((0, 1)))
        r.update(label=label, first=n1, second=n2)
        rows.append(r)
    return rows


def leg_lattice(ks: float = 1e3) -> dict:
    """Three sources on the series elastic leg (link angle, rotor angle, link rate) about the
    mean force over the window: the mutual information of every subset, SURD's terms and
    the 18 atoms of Williams and Beer's lattice."""
    from . import compare
    fam = compare.families()[0]
    kw = dict(channel=fam.channel, t_window=fam.t_window, fs=fam.fs,
              band_hz=1 / (2 * fam.t_window), sigma_a=fam.sigma_a, eps=fam.eps)
    nu = ap.coordinate_game(make("sea", ks=ks), [np.eye(4)[i:i + 1] for i in range(3)], **kw)
    mi = {c: nu(c) for r in range(1, 4) for c in itertools.combinations(range(3), r)}
    R, Syn = ap.surd_gaussian(mi, 3)
    return dict(mi=mi, surd_R=R, surd_S=Syn, wb=williams_beer_lattice(mi, 3))


# -- Body against controller ---------------------------------------------------------------

def body_controller_pid(body, gain: float, sigma_a: float, sensor: str = "rotor",
                        fs: float = 4000.0, eps: float = 1e-6) -> dict:
    """Decomposition of what the present body state W and the action A hold about the next
    state W', for the feedback law A = -gain * (sensor + sensor noise) + exploration noise
    of standard deviation `sigma_a`, in bits. Built on `bridges.zahedi_ay_linear`.

    With I_W = I(W'; W), I_A = I(W'; A) and I_WA = I(W'; W, A):

        body_beyond_action = I(W'; W | A)   (Zahedi and Ay's MC_W),
        action_beyond_body = I(W'; A | W)   (their MC_A),
        R = min(I_W, I_A),  U_body = I_W - R,  U_action = I_A - R,
        Syn = I_WA - max(I_W, I_A).

    When the body is the better source (I_W >= I_A), U_body = I(W'; W) - I(W'; A) is their
    MI_CA and Syn = I(W'; A | W) is their MC_A. The target W' is a vector, so this is the
    minimum-mutual-information decomposition by definition; Williams and Beer's I_min can
    be smaller for a vector target. `share_body` = U_body / I_WA."""
    z = bridges.zahedi_ay_linear(body, gain, sigma_a, sensor=sensor, fs=fs, eps=eps)
    i_w = z["I_WW"] / LOG2
    i_a = (z["I_WW"] - z["MI_CA"]) / LOG2
    i_wa = (z["I_WW"] + z["MC_A"]) / LOG2
    r = mmi_split(i_w, i_a, i_wa)
    return dict(I_W=i_w, I_A=i_a, I_WA=i_wa, body_beyond_action=z["MC_W"] / LOG2,
                action_beyond_body=z["MC_A"] / LOG2, R=r["R"], U_body=r["U1"],
                U_action=r["U2"], Syn=r["Syn"], share_body=r["U1"] / i_wa,
                share_R=r["R"] / i_wa, share_Syn=r["Syn"] / i_wa)


def action_synergy_formula(body, gain: float, sigma_a: float, fs: float = 4000.0,
                           eps: float = 1e-6) -> float:
    """I(W'; A | W) in bits in closed form: given W, the action varies only through the
    exploration noise and the sensor noise, so

        I(W'; A | W) = 1/2 log2[1 + (sigma_a^2 + gain^2 eps^2) B_d^T Q_d^-1 B_d],

    with B_d the sampled input column and Q_d the thermal noise added in one step. It does
    not depend on the feedback gain except through the sensor noise."""
    s = body.discretize(1 / fs, "force")
    x = float((s.Bd.T @ np.linalg.solve(s.Qd, s.Bd)).item())
    return 0.5 * np.log2(1 + (sigma_a ** 2 + gain ** 2 * eps ** 2) * x)
