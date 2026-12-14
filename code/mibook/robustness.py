"""The cost of not knowing the ground (research note, thread T16).

A motor on the leg holds the foot still against thermal noise, with the quadratic cost
E[q_foot^2 w + u^2] in the stationary state. The best (LQR) gain depends on the ground's
stiffness k_c. A controller that uses an estimate theta_hat of theta = log k_c pays an
extra cost, the regret

    Delta J(theta_hat) = J(K(theta_hat); theta) - J(K(theta); theta) ~ 1/2 H (theta_hat - theta)^2.

An unbiased estimate from a window of the body's motion has variance at least 1/F, with F
the Fisher information about theta (the Cramer-Rao bound), so to second order the expected
regret is at least 1/2 H / F. This module computes H, the bound, and the expected regret of
a Gaussian estimate with variance exactly 1/F, by Gauss-Hermite quadrature.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla

from passive_info.information import SIGMA_ENERGY
from mibook import parameters as pm
from mibook import propagation as pg

#: Weight on the foot's squared position, against a unit weight on the squared motor torque.
FOOT_WEIGHT = 1e8


def leg_lq(ks, theta: float = 0.0):
    """(A, B, W) for the rigid leg (ks=None) or an SEA on ground K_I e^theta: B is a motor
    torque at the rotor, W = 2 sigma_T^2 diag(0, H^-1 D H^-1) the thermal noise intensity."""
    s = pm.leg_at(ks, theta)
    n = s.n
    Hi = np.linalg.inv(s.H)
    W = np.zeros((2 * n, 2 * n))
    W[n:, n:] = 2.0 * SIGMA_ENERGY ** 2 * Hi @ pg.damping_matrix(s) @ Hi
    e = np.zeros(n)
    e[0 if ks is None else 1] = 1.0
    B = np.zeros((2 * n, 1))
    B[n:, 0] = Hi @ e
    return s.A, B, W


def weights(n: int, foot_weight: float = FOOT_WEIGHT):
    Q = np.zeros((2 * n, 2 * n))
    Q[0, 0] = foot_weight
    return Q, np.eye(1)


def lqr_gain(A, B, Q, R) -> np.ndarray:
    P = sla.solve_continuous_are(A, B, Q, R)
    return np.linalg.solve(R, B.T @ P)


def lq_cost(A, B, W, K, Q, R) -> float:
    """Stationary E[x^T Q x + u^T R u] under u = -K x; inf if the loop is unstable."""
    Acl = A - B @ K
    if np.max(np.linalg.eigvals(Acl).real) >= 0:
        return np.inf
    S = sla.solve_continuous_lyapunov(Acl, -W)
    return float(np.trace((Q + K.T @ R @ K) @ S))


def regret_fn(ks, foot_weight: float = FOOT_WEIGHT):
    """J0 (the cost with the true ground) and delta -> Delta J(theta + delta)."""
    A, B, W = leg_lq(ks, 0.0)
    Q, R = weights(A.shape[0] // 2, foot_weight)
    J0 = lq_cost(A, B, W, lqr_gain(A, B, Q, R), Q, R)

    def regret(delta: float) -> float:
        Ah, Bh, _ = leg_lq(ks, delta)
        return lq_cost(A, B, W, lqr_gain(Ah, Bh, Q, R), Q, R) - J0

    return J0, regret


def cost_of_ignorance(ks, fisher: float, foot_weight: float = FOOT_WEIGHT,
                      h: float = 1e-2, n_quad: int = 40) -> dict:
    """The second-order bound 1/2 H / F against the expected regret of a Gaussian estimate
    with variance 1/F. Also the cost with the true ground (J0) and with no control."""
    J0, regret = regret_fn(ks, foot_weight)
    H = (regret(h) + regret(-h)) / h ** 2
    x, w = np.polynomial.hermite_e.hermegauss(n_quad)
    w = w / w.sum()
    exact = float(sum(wi * regret(xi / np.sqrt(fisher)) for xi, wi in zip(x, w)))
    A, B, W = leg_lq(ks, 0.0)
    Q, R = weights(A.shape[0] // 2, foot_weight)
    passive = lq_cost(A, B, W, np.zeros((1, A.shape[0])), Q, R)
    return dict(J0=J0, passive=passive, H=H, fisher=fisher, bound=0.5 * H / fisher,
                exact=exact)
