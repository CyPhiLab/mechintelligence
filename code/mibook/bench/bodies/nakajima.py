"""Task layer of Nakajima et al. (2013), "A soft body as a reservoir: case studies in a
dynamic model of octopus-inspired soft robotic arm", Front. Comput. Neurosci. 7:91.

The paper drives a simulated octopus-inspired arm (20 compartments, 80 longitudinal
springs; its Sect. 2.1, after Kang et al. 2011, 2012) with a base rotation and reads the
80 spring lengths with a linear readout. This module holds the parts of the paper that
do not depend on the arm:

- the input In(t), Eq. 17, with one timestep = dt = 0.001 s (Sect. 2.1);
- the three emulation targets of Task 1: the 2nd order system (Eq. 19), the 10th order
  system (Eqs. 20-21) and the discrete Volterra series (Eqs. 22-23);
- the trial protocol of Sect. 2.2.1: a random start T_ini in [0, 1000], then 1000
  washout, 10,000 training and 5000 evaluation timesteps;
- the linear-regression baseline O(t+1) = a In(t) + b of Sect. 2.2.1, whose MSEs the
  paper prints in Table 2 (and for one trial in the Fig. 4 caption);
- the limit cycles of Task 2 (Eqs. 27-29), integrated by RK4 with dt = 0.01.

The arm itself is not here yet. The 2013 paper gives Eqs. 1-15 and Table 1 but leaves
the ceiling-plane mass and inertia, the joint geometry and the constraint torque to
Kang et al. (2011, IROS; 2012, Comput. Math. Appl. 64:1004-1016).

Printed inconsistency, Eq. 22. The paper prints A = 0.0001. With that value the Volterra
target peaks near 0.012, and the linear regressor's MSE is about 8e-6. Fig. 4C plots the
Volterra target up to about 0.12, and Table 2 prints a linear-regressor MSE of
9.28e-4 (Fig. 4 caption: 9.48e-4). Both agree with A = 0.001 (peak 0.117, MSE 8.2e-4)
and not with A = 0.0001. The default here is A = 0.001; the printed value is kept as
`VOLTERRA_A_PRINTED`. This choice rests on two printed results, both of which the tests
check, and no parameter was fitted.
"""

from __future__ import annotations

import numpy as np

DT = 1e-3                      # arm timestep, s (Sect. 2.1)
FREQS = (2.11, 3.73, 4.33)     # Hz, Eq. 17
VOLTERRA_A_PRINTED = 1e-4      # Eq. 22 as printed; see the module docstring
VOLTERRA_A = 1e-3

WASHOUT, TRAIN, EVAL = 1000, 10000, 5000   # Sect. 2.2.1


def input_signal(t: np.ndarray, dt: float = DT) -> np.ndarray:
    """In(t) = 0.2 sin(2 pi f1 t dt) sin(2 pi f2 t dt) sin(2 pi f3 t dt), Eq. 17; t in
    timesteps."""
    s = 0.2 * np.ones(len(t))
    for f in FREQS:
        s = s * np.sin(2 * np.pi * f * np.asarray(t) * dt)
    return s


def second_order(u: np.ndarray) -> np.ndarray:
    """Eq. 19: y(t+1) = 0.4 y(t) + 0.4 y(t) y(t-1) + 0.6 In(t)^3 + 0.1."""
    y = np.zeros(len(u))
    for t in range(1, len(u) - 1):
        y[t + 1] = 0.4 * y[t] + 0.4 * y[t] * y[t - 1] + 0.6 * u[t] ** 3 + 0.1
    return y


def tenth_order(u: np.ndarray) -> np.ndarray:
    """Eqs. 20-21: y(t+1) = 0.3 y(t) + 0.05 y(t) sum_{i=0}^{9} y(t-i)
    + 1.5 In(t-9) In(t) + 0.1."""
    y = np.zeros(len(u))
    for t in range(9, len(u) - 1):
        y[t + 1] = (0.3 * y[t] + 0.05 * y[t] * y[t - 9:t + 1].sum()
                    + 1.5 * u[t - 9] * u[t] + 0.1)
    return y


def volterra(u: np.ndarray, A: float = VOLTERRA_A, dt: float = DT,
             mu: float = 0.1, sigma: float = 0.05) -> np.ndarray:
    """Eqs. 22-23: y(t+1) = A sum_{t1,t2=0}^{200} h(t1, t2) In(t-t1) In(t-t2), with the
    Gaussian kernel h = exp(-((t1 dt - mu)^2 + (t2 dt - mu)^2) / (2 sigma^2)),
    mu = 0.1, sigma = 0.05. The kernel is separable, so the double sum is A z(t)^2 with
    z(t) = sum_t1 g(t1) In(t - t1)."""
    g = np.exp(-(np.arange(201) * dt - mu) ** 2 / (2 * sigma ** 2))
    z = np.convolve(u, g)[:len(u)]
    y = np.zeros(len(u))
    y[201:] = A * z[200:-1] ** 2
    return y


TARGETS = {"2nd order": second_order, "10th order": tenth_order, "Volterra": volterra}


def trial(rng: np.random.Generator, history: int = 1000) -> tuple[np.ndarray, dict, slice, slice]:
    """One Task 1 trial: the input from a random start T_ini in [0, 1000] (Sect. 2.2.1)
    and the three targets. `history` extra steps before the trial let the targets settle;
    the paper's washout follows. Returns (u, targets, train, eval) with the slices over
    the time index t of O(t+1)."""
    t0 = int(rng.integers(0, 1001))
    n = history + WASHOUT + TRAIN + EVAL + 1
    u = input_signal(np.arange(t0, t0 + n))
    ys = {k: f(u) for k, f in TARGETS.items()}
    a = history + WASHOUT
    return u, ys, slice(a, a + TRAIN), slice(a + TRAIN, a + TRAIN + EVAL)


def fit_readout(X: np.ndarray, y: np.ndarray, train: slice, ev: slice) -> float:
    """Least squares O(t+1) = X(t) w (the paper uses the pseudo-inverse, Sect. 2.2.1);
    returns the evaluation MSE (1/n) sum (O(t+1) - y(t+1))^2 with n = 5000."""
    w = np.linalg.lstsq(X[train], y[train.start + 1:train.stop + 1], rcond=None)[0]
    return float(np.mean((X[ev] @ w - y[ev.start + 1:ev.stop + 1]) ** 2))


def linear_regressor_mse(n_trials: int = 20, seed: int = 0) -> dict[str, np.ndarray]:
    """The baseline of Sect. 2.2.1, O(t+1) = a In(t) + b, over `n_trials` trials (the
    paper averages 20). Returns per-target arrays of MSEs."""
    rng = np.random.default_rng(seed)
    out: dict[str, list] = {k: [] for k in TARGETS}
    for _ in range(n_trials):
        u, ys, tr, ev = trial(rng)
        X = np.stack([u, np.ones_like(u)], 1)
        for k, y in ys.items():
            out[k].append(fit_readout(X, y, tr, ev))
    return {k: np.array(v) for k, v in out.items()}


# Printed results (Table 2, mean +- SD over 20 trials; Fig. 4 caption, one trial).
TABLE2_LINEAR = {"2nd order": (1.01e-6, 0.03e-6), "10th order": (5.05e-4, 0.11e-4),
                 "Volterra": (9.28e-4, 0.11e-4)}
TABLE2_ARM = {"2nd order": (1.84e-7, 0.05e-7), "10th order": (3.77e-6, 0.03e-6),
              "Volterra": (8.89e-5, 0.18e-5)}
FIG4_LINEAR = {"2nd order": 9.96e-7, "10th order": 4.95e-4, "Volterra": 9.48e-4}


# Task 2 limit cycles (Eqs. 27-29), RK4 with dt = 0.01 (Sect. 2.2.2).

def van_der_pol(x: np.ndarray) -> np.ndarray:
    """Eq. 27."""
    return np.array([x[1], -x[0] + (1 - x[0] ** 2) * x[1]])


def quadratic_cycle(x: np.ndarray) -> np.ndarray:
    """Eq. 28, the 'quadratic limit cycle' (Hauser et al. 2012; Khalil 2002)."""
    r2 = x[0] ** 2 + x[1] ** 2
    return np.array([x[0] + x[1] - 5 * x[0] * r2, -2 * x[0] + x[1] - x[1] * r2])


def limit_cycle(f, x0, n: int, dt: float = 0.01) -> np.ndarray:
    """RK4 trajectory of x' = f(x), n steps."""
    x = np.array(x0, float)
    out = np.empty((n, 2))
    for i in range(n):
        k1 = f(x)
        k2 = f(x + 0.5 * dt * k1)
        k3 = f(x + 0.5 * dt * k2)
        k4 = f(x + dt * k3)
        x = x + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        out[i] = x
    return out


def lissajous(n: int, f2: float = 1.0, dt: float = 0.01) -> np.ndarray:
    """Eq. 29, x1 = sin(f1 t), x2 = sin(f2 t) with f1/f2 = 2 as printed. The paper does
    not print f2; the default 1.0 is a placeholder."""
    t = np.arange(n) * dt
    return np.stack([np.sin(2 * f2 * t), np.sin(f2 * t)], 1)
