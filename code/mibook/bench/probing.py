"""Moving to learn: how should the motor move the leg to learn the ground (thread T17).

The leg stands on a ground whose stiffness k_c (and, in the last part, damping b_c) is
unknown. Write theta = log k_c. Thermal noise moves the body as usual. Over a window of
N samples the motor applies a known torque sequence u (held constant over each sample)
with the budget sum_k u_k^2 <= E. The record y of a part is then Gaussian,

    y ~ N(G(theta) u, Sigma(theta)),

where G(theta) is the forced response from rest and Sigma(theta) the covariance of the
thermal motion plus a small reading noise eps^2 I. The Fisher information of a Gaussian
with a moving mean and a moving covariance is

    F(u) = 1/2 tr[(Sigma^-1 dSigma)^2] + (dG u)^T Sigma^-1 (dG u) = F_0 + u^T M u,
    M = dG^T Sigma^-1 dG,

with d the derivative in theta. F_0 is what the body learns by standing; u^T M u is what
the motor adds. M is symmetric and positive semidefinite, so under the budget the best
input is sqrt(E) times the leading eigenvector of M and it adds E lambda_max(M).

Reading noise. Everything here uses eps = 1e-6, which is 1% of the foot's thermal
standard deviation (1e-4); `fisher_dense` recomputes F(u) from the stacked covariance as an
independent check. `passive_fisher` differences divergences with a step of 1e-2, which keeps
round-off small at this eps: on the rotor of the softest SEA it is within 0.2% of
`linear.window_fisher`.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import scipy.linalg as sla

from mibook import checks
from mibook import parameters as pm
from mibook import propagation as pg
from mibook import robustness as rb
from passive_info.systems import K_I

from . import linear as L
from . import t11

EPS = 1e-6
FS = 4000.0
T_SHORT = 0.085
T_LONG = 0.34
DESIGNS = (None, 70.0, 200.0, 1e3, 3e3, 1e4, 1e5)
PARTS = ("rotor", "link", "whole")


def label(ks) -> str:
    return "rigid" if ks is None else f"SEA {ks:g}"


def n_samples(T: float, fs: float = FS) -> int:
    return int(round(T * fs)) + 1


def leg_builder(ks, b_scale: float = 1.0):
    """theta -> LinearBody for the rigid leg (ks=None) or an SEA, with a 'motor' channel.

    theta is log(k_c / K_I), or a pair (log(k_c / K_I), log(b_c / b_nominal)). The motor
    torque acts on the rotor (coordinate 1 of an SEA, the only coordinate of the rigid
    leg), as in `robustness.leg_lq`. `b_scale` multiplies the nominal ground damping."""
    def build(theta=0.0):
        th = np.atleast_1d(np.asarray(theta, float))
        tb = th[1] if th.size > 1 else 0.0
        b = t11.leg(ks, k_c=K_I * np.exp(th[0]), b_c=pg.B_CONTACT * b_scale * np.exp(tb))
        e = np.zeros((1, b.n))
        e[0, 0 if ks is None else 1] = 1.0
        return dataclasses.replace(b, inputs={"motor": e})
    build.ks = ks
    return build


def selector(body_builder, part) -> np.ndarray:
    """Position selector of a part: 'rotor', 'link', 'whole' (all positions), 'foot'
    (coordinate 0, the one the ground spring holds), or an explicit matrix."""
    if not isinstance(part, str):
        return np.atleast_2d(part)
    b = body_builder(0.0)
    if part == "foot":
        return t11.positions(b, [0])
    return t11.positions(b, pm.part_rows(body_builder.ks, part))


def forced_response(body, C, n_t: int, fs: float = FS) -> np.ndarray:
    """G of shape (n_t * m, n_t): column j is the part's record after a unit torque held
    over sample j, from rest (`linear.responses` with the identity as the input set)."""
    s = body.discretize(1.0 / fs, "motor")
    Y = L.responses(s, C, np.eye(n_t)[:, None, :])
    return Y.reshape(n_t * np.atleast_2d(C).shape[0], n_t)


def _direction(theta, d, h):
    th = np.atleast_1d(np.asarray(theta, float))
    return th + h * np.asarray(d, float)


def whitened_sensitivity(body_builder, theta, part, T, fs=FS, eps=EPS, h=1e-4,
                         direction=(1.0,)) -> np.ndarray:
    """W = Sigma^{-1/2} dG, with dG the central difference of the forced response along
    `direction` in theta and the whitening done by the Kalman filter of the thermal
    motion at theta (`linear.Filter`). Then M = W^T W."""
    n_t = n_samples(T, fs)
    C = selector(body_builder, part)
    m = C.shape[0]
    Gp = forced_response(body_builder(_direction(theta, direction, h)), C, n_t, fs)
    Gm = forced_response(body_builder(_direction(theta, direction, -h)), C, n_t, fs)
    dG = (Gp - Gm) / (2 * h)
    f = L.Filter.build(body_builder(theta).discretize(1.0 / fs), C, n_t, eps)
    return f.whiten(dG.reshape(n_t, m, n_t))


def probe_matrix(body_builder, theta=0.0, part="whole", T: float = T_SHORT, fs: float = FS,
                 eps: float = EPS, h: float = 1e-4) -> np.ndarray:
    """M = dG^T Sigma^-1 dG, so that F(u) = F_0 + u^T M u for theta = log k_c.

    dG is the derivative in theta of the forced response of the part (finite differences),
    Sigma the covariance of the part's thermal record plus eps^2 I."""
    W = whitened_sensitivity(body_builder, theta, part, T, fs, eps, h)
    M = W.T @ W
    return 0.5 * (M + M.T)


def best_probe(M: np.ndarray, E: float = 1.0):
    """The input that maximizes u^T M u under sum u^2 <= E: u = sqrt(E) v_1, with v_1 the
    leading eigenvector of M. Returns (u, gain) with gain = E lambda_max(M)."""
    lam, V = np.linalg.eigh(M)
    v = V[:, -1]
    v = v * np.sign(v[np.argmax(np.abs(v))])
    return np.sqrt(E) * v, float(E * lam[-1])


def passive_fisher(body_builder, theta=0.0, part="whole", T: float = T_SHORT, fs: float = FS,
                   eps: float = EPS, h: float = 1e-2, direction=(1.0,)) -> float:
    """F_0 = 1/2 tr[(Sigma^-1 dSigma)^2] along `direction` in theta, with no motor input.

    Computed as [KL(theta || theta + h d) + KL(theta || theta - h d)] / h^2 with
    `linear.window_kl`, which is exact to second order in h."""
    C = selector(body_builder, part)
    n_t = n_samples(T, fs)
    b0 = body_builder(theta)
    up = body_builder(_direction(theta, direction, h))
    dn = body_builder(_direction(theta, direction, -h))
    return float((L.window_kl(b0, up, C, n_t, fs, eps)
                  + L.window_kl(b0, dn, C, n_t, fs, eps)) / h ** 2)


def fisher_dense(ks, part, u, T: float = T_SHORT, fs: float = FS, eps: float = EPS,
                 h: float = 1e-3) -> float:
    """Brute force F(u) = 1/2 tr[(S^-1 dS)^2] + dmu^T S^-1 dmu from the stacked covariance
    S of the record (`checks.langevin_noise_cov`) and the mean mu = G u, both differenced
    in theta. It does not use M or the Kalman filter."""
    bld = leg_builder(ks)
    C = selector(bld, part)
    n_t = n_samples(T, fs)
    rows = pm.part_rows(ks, part)

    def cov(th):
        s = pm.leg_at(ks, th)
        return checks.langevin_noise_cov(s, pm.positions(s, rows), n_t, eps, fs=fs)

    def mean(th):
        s = bld(th).discretize(1.0 / fs, "motor")
        return L.responses(s, C, np.asarray(u)[:, None, None]).ravel()

    S = cov(0.0)
    dS = (cov(h) - cov(-h)) / (2 * h)
    dmu = (mean(h) - mean(-h)) / (2 * h)
    X = np.linalg.solve(S, dS)
    return float(0.5 * np.trace(X @ X) + dmu @ np.linalg.solve(S, dmu))


# ---------------------------------------------------------------------------------------
# What the best probe looks like
# ---------------------------------------------------------------------------------------

def modes(body_builder, theta=0.0, h: float = 1e-4) -> list[dict]:
    """Undamped modes of the leg on its ground: frequency in Hz and the fraction of the
    mode's strain energy held in the ground spring, phi^T (dK/dtheta) phi / omega^2 for a
    mass-normalized mode shape phi (dK/dtheta is the ground spring's part of K, because
    K is linear in k_c). Also the damped frequency and damping ratio of each mode."""
    b = body_builder(theta)
    dK = (body_builder(_direction(theta, (1.0,), h)).K
          - body_builder(_direction(theta, (1.0,), -h)).K) / (2 * h)
    w2, Phi = sla.eigh(b.K, b.H)
    ev = np.linalg.eigvals(b.A)
    ev = ev[ev.imag >= 0]
    out = []
    for i in range(b.n):
        j = int(np.argmin(np.abs(np.abs(ev) - np.sqrt(w2[i]))))
        out.append(dict(f_hz=float(np.sqrt(w2[i]) / (2 * np.pi)),
                        ground_share=float(Phi[:, i] @ dK @ Phi[:, i] / w2[i]),
                        f_damped_hz=float(ev[j].imag / (2 * np.pi)),
                        zeta=float(-ev[j].real / abs(ev[j]))))
    return out


def dominant_frequency(u, fs: float = FS, pad: int = 16) -> float:
    """Frequency in Hz of the largest peak of |FFT(u)|, zero-padded for a fine grid."""
    n = len(u) * pad
    S = np.abs(np.fft.rfft(u, n))
    return float(np.fft.rfftfreq(n, 1.0 / fs)[int(np.argmax(S))])


def spectral_gain(body_builder, part, f_hz, theta=0.0, eps: float = EPS, fs: float = FS,
                  h: float = 1e-4) -> np.ndarray:
    """Information gain per unit input power at each frequency, for a long window:

        g(w) = dG(w)^H S(w)^-1 dG(w),   G(w) = C (i w - A)^-1 B,
        S(w) = C (i w - A)^-1 GG (i w - A)^-H C^T + eps^2 / fs,

    with dG the derivative of the transfer function in theta. For the rigid leg (one
    coordinate, G = 1 / (k - m w^2 + i w b), thermal S = 2 sigma_T^2 b |G|^2, dG = -k_c G^2)
    this is g = k_c^2 |G|^2 / (2 sigma_T^2 b): the probe's gain follows the leg's own
    resonance curve, which peaks at w_0 sqrt(1 - 2 zeta^2) and has no peak above zero
    frequency when zeta > 1/sqrt(2)."""
    C = selector(body_builder, part)

    def G(b, w):
        return C @ np.linalg.solve(1j * w * np.eye(2 * b.n) - b.A, b.B("motor"))

    b0 = body_builder(theta)
    bp = body_builder(_direction(theta, (1.0,), h))
    bm = body_builder(_direction(theta, (1.0,), -h))
    out = []
    for f in np.atleast_1d(f_hz):
        w = 2 * np.pi * f
        R = C @ np.linalg.inv(1j * w * np.eye(2 * b0.n) - b0.A)
        S = R @ b0.GG @ R.conj().T + eps ** 2 / fs * np.eye(C.shape[0])
        dG = (G(bp, w) - G(bm, w)) / (2 * h)
        out.append(float((dG.conj().T @ np.linalg.solve(S, dG)).real[0, 0]))
    return np.array(out)


def spectral_peak(body_builder, part="whole", f_max: float = 300.0, n: int = 3000) -> float:
    """Frequency in Hz at which `spectral_gain` is largest on (0, f_max]."""
    f = np.linspace(f_max / n, f_max, n)
    return float(f[int(np.argmax(spectral_gain(body_builder, part, f)))])


def probe_shape(body_builder, part="whole", T: float = T_SHORT, fs: float = FS,
                eps: float = EPS) -> dict:
    """The best probe's dominant frequency against the mode that holds most of its strain
    energy in the ground spring; lam is lambda_max(M) and top_share = lambda_max / tr M."""
    M = probe_matrix(body_builder, 0.0, part, T, fs, eps)
    u, lam = best_probe(M)
    md = modes(body_builder)
    g = max(md, key=lambda r: r["ground_share"])
    return dict(f_probe=dominant_frequency(u, fs), f_ground=g["f_hz"],
                f_ground_damped=g["f_damped_hz"], zeta=g["zeta"],
                ground_share=g["ground_share"], f_modes=[r["f_hz"] for r in md],
                periods=T * g["f_hz"], lam=lam, top_share=lam / float(np.trace(M)), u=u)


# ---------------------------------------------------------------------------------------
# Passive against active
# ---------------------------------------------------------------------------------------

def stored_energy(body, u, fs: float = FS) -> float:
    """Peak of 1/2 x^T diag(K, H) x along the forced response to u from rest, in joules."""
    s = body.discretize(1.0 / fs, "motor")
    Em = body.energy_metric()
    x = np.zeros(2 * body.n)
    peak = 0.0
    for uk in u:
        x = s.Ad @ x + s.Bd[:, 0] * uk
        peak = max(peak, 0.5 * float(x @ Em @ x))
    return peak


def crossover_energy(body_builder, part="whole", T: float = T_SHORT, fs: float = FS,
                     eps: float = EPS) -> dict:
    """E* = F_0 / lambda_max(M): the budget sum u^2 at which the best probe adds as much
    Fisher information as standing does. `thermal_units` is the peak mechanical energy the
    probe of budget E* stores in the body, divided by sigma_T^2 (the mean thermal energy
    per coordinate, since the stationary law gives E[1/2 x^T diag(K, H) x] = n sigma_T^2)."""
    F0 = passive_fisher(body_builder, 0.0, part, T, fs, eps)
    u, lam = best_probe(probe_matrix(body_builder, 0.0, part, T, fs, eps))
    b = body_builder(0.0)
    E = F0 / lam
    joules = stored_energy(b, np.sqrt(E) * u, fs)
    return dict(F0=F0, lam=lam, E_star=E, joules=joules, thermal_units=joules / b.sigma_T2)


# ---------------------------------------------------------------------------------------
# Learning against doing
# ---------------------------------------------------------------------------------------

def task_matrix(body_builder, T: float = T_SHORT, fs: float = FS,
                foot_weight: float = rb.FOOT_WEIGHT) -> np.ndarray:
    """Q_f = w G_f^T G_f, with G_f the forced response of the foot. For a known input u
    added to the thermal motion, the expected hold-still cost sum_k (w q_foot^2 + u^2)
    rises by exactly u^T (I + Q_f) u, because the thermal motion has zero mean."""
    b = body_builder(0.0)
    Gf = forced_response(b, selector(body_builder, "foot"), n_samples(T, fs), fs)
    return foot_weight * Gf.T @ Gf


def pareto(M: np.ndarray, Qf: np.ndarray, E: float = 1.0, weights=None) -> dict:
    """The trade between foot motion and information at a fixed budget sum u^2 = E.

    For each weight lam >= 0 the input that minimizes u^T Q_f u - lam u^T M u on the
    sphere is sqrt(E) times the leading eigenvector of lam M - Q_f. Returns the weights,
    the task cost u^T Q_f u and the information gain u^T M u along the curve, and the two
    ends: the pure probe (leading eigenvector of M) and the quietest input (smallest
    eigenvector of Q_f). `chord_gap` is the largest height of a curve point above the
    straight chord between the two ends, as a fraction of the probe's gain. Weighted sums
    reach every point of the frontier's upper concave hull, and mixtures of the two ends
    reach the chord, so a gap of zero means the hull of the frontier is the chord."""
    scale = np.linalg.eigvalsh(Qf)[-1] / np.linalg.eigvalsh(M)[-1]
    weights = scale * np.logspace(-6, 4, 41) if weights is None else np.asarray(weights)
    cost, gain = [], []
    for lam in weights:
        v = np.linalg.eigh(lam * M - Qf)[1][:, -1]
        cost.append(E * float(v @ Qf @ v))
        gain.append(E * float(v @ M @ v))
    vp = np.linalg.eigh(M)[1][:, -1]
    vq = np.linalg.eigh(Qf)[1][:, 0]
    cost, gain = np.array(cost), np.array(gain)
    probe = (E * float(vp @ Qf @ vp), E * float(vp @ M @ vp))
    quiet = (E * float(vq @ Qf @ vq), E * float(vq @ M @ vq))
    chord = quiet[1] + (probe[1] - quiet[1]) * (cost - quiet[0]) / (probe[0] - quiet[0])
    return dict(weights=weights, cost=cost, gain=gain, probe=probe, quiet=quiet,
                price=probe[1] / probe[0], chord_gap=float(np.max(gain - chord) / probe[1]))


def information_per_cost(M: np.ndarray, Qf: np.ndarray) -> float:
    """mu = max_u u^T M u / u^T (I + Q_f) u, the leading generalized eigenvalue. With no
    separate energy budget the Pareto curve between task cost c and information gain is
    the straight line gain = mu c."""
    return float(sla.eigh(M, np.eye(len(M)) + Qf, eigvals_only=True)[-1])


def curvature(ks, h: float = 1e-2) -> float:
    """H of the hold-still task: second derivative of the LQR regret in theta at the truth
    (`robustness.regret_fn`), in units of cost per second."""
    _, regret = rb.regret_fn(ks)
    return float((regret(h) + regret(-h)) / h ** 2)


def break_even(ks, T: float = T_SHORT, fs: float = FS, eps: float = EPS,
               horizon: float = 10.0) -> dict:
    """Does probing pay for itself on the hold-still task?

    A probe of task cost c (sum over samples; c / fs in the units of the integrated cost)
    raises the information from F_0 to F_0 + mu c. A controller that then runs for a time
    T_use saves 1/2 H T_use [1/F_0 - 1/(F_0 + mu c)] of expected regret. The net saving is
    concave in c with slope 1/2 H T_use mu / F_0^2 - 1/fs at c = 0, so probing pays if and
    only if T_use > T_min = 2 F_0^2 / (fs H mu). The best probe has
    F_0 + mu c = sqrt(fs H T_use mu / 2). Returned for T_use = `horizon`: the best cost c,
    the information it reaches, and the net saving as a fraction of the regret without
    probing."""
    bld = leg_builder(ks)
    F0 = passive_fisher(bld, 0.0, "whole", T, fs, eps)
    mu = information_per_cost(probe_matrix(bld, 0.0, "whole", T, fs, eps),
                              task_matrix(bld, T, fs))
    H = curvature(ks)
    t_min = 2 * F0 ** 2 / (fs * H * mu)
    F_best = max(F0, np.sqrt(fs * H * horizon * mu / 2))
    c = (F_best - F0) / mu
    regret0 = 0.5 * H * horizon / F0
    net = 0.5 * H * horizon * (1 / F0 - 1 / F_best) - c / fs
    return dict(F0=F0, mu=mu, H=H, t_min=t_min, c_best=c, F_best=F_best,
                net_fraction=net / regret0)


# ---------------------------------------------------------------------------------------
# The proportional rule, and two unknowns
# ---------------------------------------------------------------------------------------

def proportional_probe(M: np.ndarray, E: float = 1.0) -> np.ndarray:
    """u = sum_i sqrt(E lambda_i / tr M) v_i: the budget spread over the eigenvectors of M
    in proportion to their eigenvalues (all signs positive). It adds
    E sum_i lambda_i^2 / sum_i lambda_i, a fraction sum lambda_i^2 / (lambda_1 sum lambda_i)
    of what the best probe adds."""
    lam, V = np.linalg.eigh(M)
    lam = np.clip(lam, 0.0, None)
    V = V * np.sign(V[np.argmax(np.abs(V), axis=0), np.arange(len(lam))])
    return V @ np.sqrt(E * lam / lam.sum())


def proportional_fraction(M: np.ndarray) -> float:
    """sum lambda_i^2 / (lambda_1 sum lambda_i): the proportional rule's share of the best
    probe's information gain. It equals 1 only when M has rank one."""
    lam = np.clip(np.linalg.eigvalsh(M), 0.0, None)
    return float((lam ** 2).sum() / (lam[-1] * lam.sum()))


def two_parameter_fisher(body_builder, u=None, part="whole", T: float = T_SHORT,
                         fs: float = FS, eps: float = EPS, return_parts: bool = False):
    """The 2 by 2 Fisher matrix about (log k_c, log b_c):

        F(u) = F_0 + [W_k u, W_b u]^T [W_k u, W_b u],   W_j = Sigma^{-1/2} dG/dtheta_j.

    F_0 (standing only) comes from `passive_fisher` along (1,0), (0,1) and (1,1). The part
    added by a single input u has rank at most two, and rank one when the two whitened
    sensitivities W_k u and W_b u are parallel. With return_parts, returns (F_0, W_k, W_b)."""
    th = np.zeros(2)
    f = {d: passive_fisher(body_builder, th, part, T, fs, eps, direction=d)
         for d in ((1.0, 0.0), (0.0, 1.0), (1.0, 1.0))}
    off = 0.5 * (f[(1.0, 1.0)] - f[(1.0, 0.0)] - f[(0.0, 1.0)])
    F0 = np.array([[f[(1.0, 0.0)], off], [off, f[(0.0, 1.0)]]])
    Wk = whitened_sensitivity(body_builder, th, part, T, fs, eps, direction=(1.0, 0.0))
    Wb = whitened_sensitivity(body_builder, th, part, T, fs, eps, direction=(0.0, 1.0))
    if return_parts:
        return F0, Wk, Wb
    if u is None:
        return F0
    J = np.column_stack([Wk @ u, Wb @ u])
    return F0 + J.T @ J


def two_parameter_study(ks, part="whole", T: float = T_SHORT, E: float | None = None,
                        fs: float = FS, eps: float = EPS) -> dict:
    """Three inputs of the same budget compared on the 2 by 2 Fisher matrix: the best
    probe for stiffness alone, the proportional rule on M_k + M_b, and the same rule on
    M_k alone. E defaults to 10 times the stiffness crossover F_0[0,0] / lambda_max(M_k),
    so that the motor's part dominates. Reports, for each, the gain about stiffness, the
    smallest eigenvalue and the log determinant of F(u), and the cosine between the two
    whitened sensitivities (1 means the input cannot tell stiffness from damping)."""
    bld = leg_builder(ks)
    F0, Wk, Wb = two_parameter_fisher(bld, None, part, T, fs, eps, return_parts=True)
    Mk, Mb = Wk.T @ Wk, Wb.T @ Wb
    lam = np.linalg.eigvalsh(Mk)[-1]
    E = 10 * F0[0, 0] / lam if E is None else E
    inputs = {"top": best_probe(Mk, E)[0], "proportional": proportional_probe(Mk + Mb, E),
              "proportional_k": proportional_probe(Mk, E)}
    out = dict(F0=F0, E=E, min_eig0=float(np.linalg.eigvalsh(F0)[0]),
               logdet0=float(np.linalg.slogdet(F0)[1]))
    for name, u in inputs.items():
        a, b = Wk @ u, Wb @ u
        F = F0 + np.array([[a @ a, a @ b], [a @ b, b @ b]])
        out[name] = dict(gain_k=float(a @ a), gain_b=float(b @ b), min_eig=float(np.linalg.eigvalsh(F)[0]),
                         logdet=float(np.linalg.slogdet(F)[1]),
                         cosine=float(abs(a @ b) / np.sqrt((a @ a) * (b @ b))))
    return out


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True, linewidth=150)
    for T in (T_SHORT, T_LONG):
        print(f"\n== window {T * 1e3:.0f} ms")
        for ks in DESIGNS:
            bld = leg_builder(ks)
            sh = probe_shape(bld, "whole", T)
            print(label(ks).ljust(10), f"probe {sh['f_probe']:.1f} Hz  ground mode {sh['f_ground']:.1f} Hz"
                  f" (damped {sh['f_ground_damped']:.1f}, zeta {sh['zeta']:.2f}, share {sh['ground_share']:.2f})"
                  f"  modes {np.round(sh['f_modes'], 1)}  top share {sh['top_share']:.2f}"
                  f"  prop frac {proportional_fraction(probe_matrix(bld, 0.0, 'whole', T)):.2f}")
            for part in (PARTS if ks is not None else ("whole",)):
                c = crossover_energy(bld, part, T)
                print("   ", part.ljust(6), f"F0 {c['F0']:.4g}  lam {c['lam']:.4g}  E* {c['E_star']:.4g}"
                      f"  = {c['thermal_units']:.3g} sigma_T^2")
    print("\n== break even")
    for ks in DESIGNS:
        r = break_even(ks)
        print(label(ks).ljust(10), {k: float(f"{v:.4g}") for k, v in r.items()})
    print("\n== two parameters")
    for ks in (None, 1e3):
        r = two_parameter_study(ks)
        print(label(ks), r)
