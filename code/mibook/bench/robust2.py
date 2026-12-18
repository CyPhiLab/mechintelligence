"""Two unknowns and a task that feels the ground (research note, thread T16).

Sequel to `mibook.robustness`. The ground under the leg has two unknown properties,
theta = (log k_c / K_I, log b_c / b_nominal): its stiffness and its damping. A linear
quadratic regulator (LQR) is tuned for an estimate theta_hat and run on the true ground
theta = 0. The regret is

    Delta J(d) = J(K(theta + d); theta) - J(K(theta); theta) ~ 1/2 d^T H d,

with H the 2 by 2 Hessian in the tuning error d. An unbiased estimate from a window of the
body's motion has error covariance at least F^-1 (F the 2 by 2 Fisher matrix, the
Cramer-Rao bound), so to second order the expected regret is at least

    1/2 tr(H F^-1) = 1/2 sum_i mu_i,     mu_i the eigenvalues of F^-1/2 H F^-1/2.

Two tasks are compared. "hold": the cost w q_0^2 + u^2 of `robustness` (q_0 the leg's
first coordinate, the one the ground spring holds). "force": the cost w_f f_c^2 + u^2 on
the contact force f_c = k_c J q + b_c J v, whose weight matrix itself depends on the
ground, so a misjudged ground also misjudges what is being penalized.

The module also holds a disturbance form (`disturbance_identity`, `reading_gain`) and an
open-loop limit (`open_loop_curvature`).
"""
from __future__ import annotations

import functools

import numpy as np
import scipy.linalg as sla

from mibook import parameters as pm
from mibook import propagation as pg
from mibook import robustness as rb
from passive_info.information import SIGMA_ENERGY
from passive_info.systems import K_I

from . import approaches as ap
from . import linear as L
from . import make
from . import probing as pb
from . import relevance as rv

DESIGNS = pb.DESIGNS
TASKS = ("hold", "force")
T_SHORT = pb.T_SHORT
T_LONG = pb.T_LONG
#: Weight on the squared contact force. With k_c = K_I and J = -0.1 the stiffness part of
#: w_f f_c^2 equals the hold task's w q_0^2 (w = 1e8), so the two tasks differ only by the
#: damping part of the force and by the weight's dependence on the ground.
FORCE_WEIGHT = 1e-2
label = pb.label


# ---------------------------------------------------------------------------------------
# The leg with two ground parameters, and the two tasks
# ---------------------------------------------------------------------------------------

def leg_system(ks, theta=(0.0, 0.0)):
    """The leg on ground of stiffness K_I e^theta_0 and damping b_nominal e^theta_1."""
    th = np.asarray(theta, float)
    return pm.leg_at(ks, th[0], pg.B_CONTACT * np.exp(th[1]))


def leg_lq2(ks, theta=(0.0, 0.0)):
    """(A, B, W) as in `robustness.leg_lq`, for the pair theta. With theta_1 = 0 it equals
    `robustness.leg_lq(ks, theta_0)`."""
    s = leg_system(ks, theta)
    n = s.n
    Hi = np.linalg.inv(s.H)
    W = np.zeros((2 * n, 2 * n))
    W[n:, n:] = 2.0 * SIGMA_ENERGY ** 2 * Hi @ pg.damping_matrix(s) @ Hi
    e = np.zeros(n)
    e[0 if ks is None else 1] = 1.0
    B = np.zeros((2 * n, 1))
    B[n:, 0] = Hi @ e
    return s.A, B, W


def force_row(ks, theta=(0.0, 0.0)) -> np.ndarray:
    """Row c with f_c = c x: the contact force k_c J q + b_c J v on the state x = (q, v)."""
    th = np.asarray(theta, float)
    s = leg_system(ks, th)
    J = np.atleast_2d(s.J)[0]
    return np.concatenate([K_I * np.exp(th[0]) * J, pg.B_CONTACT * np.exp(th[1]) * J])


def task_weights(ks, task: str, theta=(0.0, 0.0)):
    """(Q, R). hold: Q = w e_0 e_0^T (does not depend on theta). force: Q = w_f c^T c with
    c = `force_row(ks, theta)`."""
    if task == "hold":
        n = leg_system(ks).n
        return rb.weights(n)
    if task == "force":
        c = force_row(ks, theta)
        return FORCE_WEIGHT * np.outer(c, c), np.eye(1)
    raise ValueError(task)


def regret_fn2(ks, task: str = "hold"):
    """(J0, passive, regret): the cost with the true ground, the cost with no control, and
    d -> J(K(theta + d); theta) - J0 for a two-vector d. The gain K(theta + d) solves the
    Riccati equation of the model at theta + d (dynamics and, for the force task, weights);
    the cost is the exact stationary cost on the true ground (`robustness.lq_cost`)."""
    A, B, W = leg_lq2(ks)
    Q, R = task_weights(ks, task)
    J0 = rb.lq_cost(A, B, W, rb.lqr_gain(A, B, Q, R), Q, R)
    passive = rb.lq_cost(A, B, W, np.zeros((1, A.shape[0])), Q, R)

    def regret(d) -> float:
        Ah, Bh, _ = leg_lq2(ks, d)
        Qh, Rh = task_weights(ks, task, d)
        return rb.lq_cost(A, B, W, rb.lqr_gain(Ah, Bh, Qh, Rh), Q, R) - J0

    return J0, passive, regret


def cost_hessian(design, task: str = "hold", h: float = 1e-2) -> np.ndarray:
    """H_ij = d^2 Delta J / d d_i d d_j at d = 0, by central differences of the exact
    regret: H_ii = [R(h e_i) + R(-h e_i)] / h^2 and
    H_01 = [R(h, h) + R(-h, -h) - R(h, -h) - R(-h, h)] / (4 h^2). R(0) = 0 exactly."""
    _, _, R = regret_fn2(design, task)
    e0, e1 = np.array([h, 0.0]), np.array([0.0, h])
    H = np.zeros((2, 2))
    H[0, 0] = (R(e0) + R(-e0)) / h ** 2
    H[1, 1] = (R(e1) + R(-e1)) / h ** 2
    H[0, 1] = H[1, 0] = (R(e0 + e1) + R(-e0 - e1) - R(e0 - e1) - R(e1 - e0)) / (4 * h ** 2)
    return H


# ---------------------------------------------------------------------------------------
# Fisher matrix, the quadratic formula and the exact expected regret
# ---------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def _fisher_cached(design, part, n_t, fs, eps):
    T = (n_t - 1) / fs
    F = pb.two_parameter_fisher(pb.leg_builder(design), None, part, T, fs, eps)
    F.setflags(write=False)
    return F


def fisher_2x2(design, part: str = "whole", n_t: int | None = None, fs: float = pb.FS,
               eps: float = pb.EPS) -> np.ndarray:
    """The 2 by 2 Fisher matrix about (log k_c, log b_c) in n_t samples of a part's thermal
    motion with reading noise eps: F_ij = 1/2 tr(S^-1 d_i S S^-1 d_j S), S the covariance of
    the record. Computed by `probing.two_parameter_fisher` (KL differences with step 1e-2).
    n_t defaults to the 85 ms window (341 samples at 4 kHz)."""
    n_t = pb.n_samples(T_SHORT, fs) if n_t is None else int(n_t)
    return np.array(_fisher_cached(design, part, n_t, float(fs), float(eps)))


def quadratic_regret(H: np.ndarray, F: np.ndarray) -> float:
    """1/2 tr(H F^-1)."""
    return float(0.5 * np.trace(np.linalg.solve(F, H)))


def expected_regret_exact(design, task: str, F: np.ndarray, n_quad: int = 12) -> float:
    """E[Delta J(d)] for d ~ N(0, F^-1), by a tensor Gauss-Hermite rule: d = C z with
    C C^T = F^-1 and z standard normal, E ~ sum_ab w_a w_b Delta J(C (x_a, x_b)).
    Returns inf if a node destabilizes the loop, and nan if the tuning errors are so wide
    that the Riccati solver fails at a node (the estimate is then useless for tuning)."""
    _, _, R = regret_fn2(design, task)
    C = np.linalg.cholesky(np.linalg.inv(F))
    x, w = np.polynomial.hermite_e.hermegauss(n_quad)
    w = w / w.sum()
    try:
        return float(sum(wa * wb * R(C @ np.array([xa, xb]))
                         for xa, wa in zip(x, w) for xb, wb in zip(x, w)))
    except (ValueError, np.linalg.LinAlgError):
        return float("nan")


def worst_direction(H: np.ndarray, F: np.ndarray) -> dict:
    """Eigen-decomposition of N = F^-1/2 H F^-1/2 (eigenvalues mu_1 >= mu_2, vectors v_i).
    The expected regret is 1/2 (mu_1 + mu_2). The worst direction in theta space is
    d_1 = F^-1/2 v_1 (normalized): the error direction, among those of equal likelihood,
    that costs most. Returns mu, the share mu_1 / (mu_1 + mu_2), d_1, and the absolute
    cosines of d_1 with the least-resolved direction (eigenvector of F with the smallest
    eigenvalue) and with the most cost-sensitive direction (eigenvector of H with the
    largest eigenvalue), plus the eigenvalues of F and H."""
    lf, Vf = np.linalg.eigh(F)
    Fmh = Vf @ np.diag(lf ** -0.5) @ Vf.T
    mu, V = np.linalg.eigh(Fmh @ H @ Fmh)
    d = Fmh @ V[:, -1]
    d = d / np.linalg.norm(d)
    d = d * np.sign(d[np.argmax(np.abs(d))])
    lh, Vh = np.linalg.eigh(H)
    return dict(mu=mu[::-1].copy(), share=float(mu[-1] / mu.sum()), direction=d,
                cos_least_resolved=float(abs(d @ Vf[:, 0])),
                cos_most_sensitive=float(abs(d @ Vh[:, -1])),
                eig_F=lf, eig_H=lh, anisotropy_F=float(lf[-1] / lf[0]),
                anisotropy_H=float(lh[-1] / max(lh[0], 1e-300)))


def study(design, task: str = "hold", part: str = "whole", T: float = T_SHORT,
          exact: bool = True) -> dict:
    """One row: J0 and H in units of the cost with no control, F, the formula
    1/2 tr(H F^-1), the exact expected regret and their ratio, and `worst_direction`."""
    J0, passive, _ = regret_fn2(design, task)
    H = cost_hessian(design, task)
    F = fisher_2x2(design, part, pb.n_samples(T))
    out = dict(design=label(design), J0=J0 / passive, passive=passive, H=H / passive, F=F,
               formula=quadratic_regret(H, F) / passive, **worst_direction(H / passive, F))
    if exact:
        out["exact"] = expected_regret_exact(design, task, F) / passive
        out["ratio"] = out["exact"] / out["formula"]
    return out


def rank_designs(task: str = "hold", part: str = "whole", T: float = T_SHORT,
                 designs=DESIGNS) -> list[tuple[str, float]]:
    """Designs sorted from smallest to largest 1/2 tr(H F^-1), in units of each design's
    cost with no control: [(label, regret), ...]."""
    rows = [(label(ks), study(ks, task, part, T, exact=False)["formula"]) for ks in designs]
    return sorted(rows, key=lambda r: r[1])


# ---------------------------------------------------------------------------------------
# Disturbance form
# ---------------------------------------------------------------------------------------

def contact_input(ks) -> np.ndarray:
    """B_c: a unit force at the contact enters the state as (0, H^-1 J^T)."""
    s = leg_system(ks)
    n = s.n
    Bc = np.zeros((2 * n, 1))
    Bc[n:, 0] = np.linalg.solve(s.H, np.atleast_2d(s.J)[0])
    return Bc


def disturbance_identity(ks, task: str = "hold", sigma_d2: float = 1e-4) -> dict:
    """A white random force of intensity sigma_d2 at the contact is added to the thermal
    noise. Under the LQR gain the stationary cost is tr(P W) with P the Riccati solution,
    so the increase is exactly

        Delta J = tr(P B_c sigma_d2 B_c^T) = sigma_d2 B_c^T P B_c.

    Returns that value ("riccati") and the difference of two Lyapunov costs ("lyapunov")."""
    A, B, W = leg_lq2(ks)
    Q, R = task_weights(ks, task)
    P = sla.solve_continuous_are(A, B, Q, R)
    K = np.linalg.solve(R, B.T @ P)
    Bc = contact_input(ks)
    Wd = sigma_d2 * Bc @ Bc.T
    lyap = rb.lq_cost(A, B, W + Wd, K, Q, R) - rb.lq_cost(A, B, W, K, Q, R)
    return dict(riccati=float(sigma_d2 * (Bc.T @ P @ Bc)[0, 0]), lyapunov=lyap,
                thermal=float(np.trace(P @ W)), direct=rb.lq_cost(A, B, W, K, Q, R))


def profile_cost_matrix(ks, task: str = "hold", t_window: float = T_SHORT, fs: float = pb.FS,
                        band_hz: float = 100.0) -> np.ndarray:
    """M (k by k, symmetric, positive semidefinite): a contact-force profile with
    coefficients a on the first k cosine (DCT) shapes of the window, acting on the closed
    loop from rest, adds a^T M a to the cost. M = sum_t X_t^T (Q + K^T R K) X_t dt +
    X_T^T P X_T, with X_t the closed-loop response to the k shapes (sampled at fs, force
    held over each sample) and the last term the optimal cost to go after the window. The
    thermal noise adds its own cost independently, because the loop is linear."""
    A, B, _ = leg_lq2(ks)
    Q, R = task_weights(ks, task)
    P = sla.solve_continuous_are(A, B, Q, R)
    K = np.linalg.solve(R, B.T @ P)
    n_t = pb.n_samples(t_window, fs)
    k = max(1, int(round(2.0 * band_hz * t_window)))
    Phi = L.dct_basis(n_t, k)
    Ad, Bd = L.zoh(A - B @ K, contact_input(ks), 1.0 / fs)
    Qc = Q + K.T @ R @ K
    X = np.zeros((A.shape[0], k))
    M = np.zeros((k, k))
    for t in range(n_t):
        M += X.T @ Qc @ X / fs
        X = Ad @ X + Bd @ Phi[t][None, :]
    M += X.T @ P @ X
    return 0.5 * (M + M.T)


def reading_gain(ks, part: str = "whole", task: str = "hold", sigma_a: float = 100.0,
                 t_window: float = T_SHORT, fs: float = pb.FS, band_hz: float = 100.0,
                 eps: float = 1e-9, n_mc: int = 0, seed: int = 0) -> dict:
    """How much of a repeating disturbance a reader of the body's record could cancel.

    The contact-force profile a ~ N(0, sigma_a^2 I_k) acts over one window; the part's
    whitened record is z = Z a + n with n ~ N(0, I). The profile then repeats over the next
    window, where it costs a^T M a (`profile_cost_matrix`). A controller that knows nothing
    pays sigma_a^2 tr(M). One that subtracts the posterior mean a_hat = E[a | z] at the
    contact pays tr(M Sigma_post) with Sigma_post = (I / sigma_a^2 + Z^T Z)^-1. In the
    eigenbasis v_i of sigma_a^2 Z^T Z, whose eigenvalues s_i are `relevance.mode_snr`,

        blind = sigma_a^2 sum_i m_i,   read = sigma_a^2 sum_i m_i / (1 + s_i),
        m_i = v_i^T M v_i,   so   1 / (1 + s_max) <= read / blind <= 1 / (1 + s_min).

    With n_mc > 0 the "read" cost is also estimated by sampling a and n."""
    body = make("rigid") if ks is None else make("sea", ks=ks)
    C, s, n_t, k, Y = ap._setup(body, part, "force", t_window, fs, band_hz)
    Z = L.Filter.build(s, C, n_t, eps).whiten(Y).reshape(-1, k)
    G = sigma_a ** 2 * (Z.T @ Z)
    snr, V = np.linalg.eigh(0.5 * (G + G.T))
    snr, V = np.clip(snr[::-1], 0.0, None), V[:, ::-1]
    M = profile_cost_matrix(ks, task, t_window, fs, band_hz)
    m = np.einsum("ij,ij->j", V, M @ V)
    blind = sigma_a ** 2 * m.sum()
    read = sigma_a ** 2 * float(np.sum(m / (1.0 + snr)))
    post = np.linalg.inv(np.eye(k) / sigma_a ** 2 + Z.T @ Z)
    out = dict(snr=snr, snr_reference=rv.mode_snr(body, part, "force", t_window, fs, band_hz,
                                                  sigma_a, eps),
               blind=float(blind), read=read, read_direct=float(np.trace(M @ post)),
               fraction=read / blind, lower=1.0 / (1.0 + snr[0]), upper=1.0 / (1.0 + snr[-1]),
               weights=m / m.sum())
    if n_mc:
        rng = np.random.default_rng(seed)
        a = sigma_a * rng.standard_normal((n_mc, k))
        z = a @ Z.T + rng.standard_normal((n_mc, Z.shape[0]))
        r = a - z @ Z @ post
        out["read_mc"] = float(np.mean(np.einsum("ni,ij,nj->n", r, M, r)))
    return out


# ---------------------------------------------------------------------------------------
# Open-loop limit
# ---------------------------------------------------------------------------------------

def motor_to_foot(ks, omega: float, theta=(0.0, 0.0)) -> complex:
    """G(i omega) = e_0^T (K - omega^2 H + i omega D)^-1 e_motor: the response of the
    leg's first coordinate to a sinusoidal motor torque."""
    s = leg_system(ks, theta)
    Z = s.K - omega ** 2 * s.H + 1j * omega * pg.damping_matrix(s)
    e = np.zeros(s.n)
    e[0 if ks is None else 1] = 1.0
    return complex(np.linalg.solve(Z, e)[0])


def natural_frequencies(ks) -> np.ndarray:
    """Undamped natural frequencies (rad/s) of the leg on the nominal ground, ascending."""
    s = leg_system(ks)
    return np.sqrt(np.sort(sla.eigh(s.K, s.H, eigvals_only=True)))


def open_loop_curvature(design, omegas, h: float = 1e-4) -> np.ndarray:
    """Regret curvature with no feedback. The foot should follow r cos(omega t); the motor
    plays the torque that would do so on the estimated ground, u = r / G_hat(i omega). On
    the true ground the foot's amplitude is r G / G_hat, the mean squared tracking error is
    r^2 / 2 |G / G_hat - 1|^2, and its Hessian in the tuning error, in units of the mean
    squared target r^2 / 2, is

        H_ij(omega) = 2 Re[conj(g_i) g_j],   g = grad_theta log G(i omega).

    g is taken by central differences of log G. Returns an array (len(omegas), 2, 2).
    For the rigid leg (H q'' + D q' + K q = u) this is, in closed form,
    H_kk = 2 k^2 / |Z|^2 and H_bb = 2 (omega b)^2 / |Z|^2 with Z = K - omega^2 H + i omega D
    and k, b the ground's share of K and D; H_kk peaks near the natural frequency at about
    2 (k / (omega_n D))^2."""
    out = []
    for w in np.atleast_1d(omegas):
        g = np.array([(np.log(motor_to_foot(design, w, h * e))
                       - np.log(motor_to_foot(design, w, -h * e))) / (2 * h)
                      for e in np.eye(2)])
        out.append(2.0 * np.real(np.outer(np.conj(g), g)))
    return np.array(out)


def open_loop_regret(design, omega: float, d) -> float:
    """Exact |G(theta) / G(theta + d) - 1|^2 (mean squared tracking error over the mean
    squared target) for a tuning error d."""
    return float(abs(motor_to_foot(design, omega) / motor_to_foot(design, omega, d) - 1) ** 2)


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=False, linewidth=150)
    for task in TASKS:
        for part in ("whole", "rotor"):
            for T in (T_SHORT, T_LONG):
                print(f"\n== task {task}, part {part}, T {T}")
                for ks in DESIGNS:
                    r = study(ks, task, part, T)
                    print(f"{r['design']:10s} J0 {r['J0']:.4f} H {r['H'].ravel()[[0, 1, 3]]} "
                          f"F {r['F'].ravel()[[0, 1, 3]]} formula {r['formula']:.3e} "
                          f"exact {r['exact']:.3e} ratio {r['ratio']:.3f} share {r['share']:.3f} "
                          f"dir {r['direction']} cosF {r['cos_least_resolved']:.3f} "
                          f"cosH {r['cos_most_sensitive']:.3f}")
