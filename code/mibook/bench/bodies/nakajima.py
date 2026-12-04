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


# ---------------------------------------------------------------------------------------
# The arm as a discretized multibody model in MuJoCo (not registered yet).
#
# Status (2026-12-04): reproduces the paper's qualitative claims, not its numbers. With the
# default masses, one trial: at R = 60 the readout's MSE is 0.39, 0.20 and 0.61 of the
# linear regressor's on the 2nd order, 10th order and Volterra tasks (Table 2: 0.18,
# 0.0075, 0.096), and the error falls from R = 15 (ratios 1.39, 0.78, 0.86) to R = 60, as
# in Fig. 5A. The unprinted masses change these numbers by up to an order of magnitude
# (ROADMAP findings log); the Volterra ratio stays at 0.5-0.8 for every mass tried.
# At R = 60 the base turns at up to 28 rad/s and the compartments near the base stretch
# to about 41 mm on average (twice the rest length), against 18-22 mm in Fig. 4B; at
# R = 15 they average 21 mm. So the claims above hold in a regime the paper's arm does
# not show, and the tests pin the present state, not a reproduction.
#
# Each compartment j of the paper (Sect. 2.1, Fig. 1B) ends in a ceiling plate. The plate
# sits on a prismatic strut along the previous plate's normal (its height h_j is free) and
# turns on two hinges about its centre B_j (the rotations beta_j, alpha_j of Eq. 6; no
# twist). Its rim carries four point masses on radial slides: the transverse springs of
# Eq. 4 (K_r = 1570 N/m, C_r = 1 N s/m, rest radius l^r_0j). The four longitudinal springs
# of Eq. 1 (K = 196 N/m, C = 1 N s/m) are MuJoCo spatial tendons from the rim masses of
# one plate to those of the next; their 80 lengths are the readout of Eq. 18. The
# isovolumetric force of Eq. 8, delta_v = -K_rv |sum_i xi_ij + F_ex . p_j / h_j| (V_j - V_0j),
# acts on the transverse springs; with no control force (Task 1) xi_ij = 0 and Eq. 7 gives
# no longitudinal constraint force. The hydrodynamic forces of Eqs. 12-15 (Table 1
# coefficients, theta_j in degrees, V_j the velocity of B_j) act at each plate's centre.
# The base rotations theta = phi of Eq. 16 are imposed kinematically.
#
# Choices where the 2013 paper prints no value (Kang et al. 2011, 2012 do not either):
# - masses: each spring's mass (Table 1, 1.25e-3 kg) is lumped half at each of its ends,
#   so a rim mass carries M_r + M_l/2 from its own compartment and M_l/2 from the next;
#   the plate itself has mass PLATE_MASS; `mass_scale` scales all of these;
# - the reference area A_rj is the side area 2 r_j H;
# - the rim of the base plate (radius 0.015 m) is rigid; V_0j is the frustum volume of the
#   rest geometry (1.41e-5 to 2.9e-6 m^3; Table 1 prints 1.38e-5 to 2.99e-6);
# - V_j is the frustum volume from h_j and the mean rim radii of the two plates;
# - gravity and buoyancy are left out (rho_o is not printed); Scale = R / 0.2.

ARM_N, ARM_H = 20, 0.02
ARM_K, ARM_C = 196.0, 1.0                       # longitudinal springs, Table 1
ARM_KR, ARM_CR = 1570.0, 1.0                    # transverse springs, Table 1
ARM_KRV = 1.0e6                                 # K_rv, Table 1
ARM_RC = np.linspace(0.015, 0.0067, ARM_N)      # ceiling radii, Table 1 (l^r_0j)
M_SPRING = 1.25e-3                              # M_l = M_r, Table 1
PLATE_MASS = 1e-4                               # not printed; see above
E_DRAG = (-5.5e-9, 6.3e-7, -7.7e-6, 0.0015, 0.017)     # e^D_1..5, Table 1
E_LIFT = (1.8e-9, -5.9e-7, 2.8e-5, 0.0011, 0.00089)    # e^L_1..5, Table 1
RHO_W = 1000.0


def _frustum(h, ra, rb):
    return np.pi * h * (ra ** 2 + ra * rb + rb ** 2) / 3


class NakajimaArm:
    def __init__(self, dt: float = 2.5e-4, mass_scale: float = 1.0, volume: bool = True):
        import mujoco
        self.mj = mujoco
        self.dt = dt
        self.sub = int(round(1e-3 / dt))             # MuJoCo steps per 1 ms task step
        self.mass_scale, self.volume = mass_scale, volume
        self.rp = np.r_[ARM_RC[0], ARM_RC]           # rest radii: base, then ceilings
        m = self.model = mujoco.MjModel.from_xml_string(self._xml())
        self.data = mujoco.MjData(m)
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
        jad = lambda n: m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]
        jqa = lambda n: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]
        self.P = np.array([bid(f"p{j}") for j in range(ARM_N + 1)])
        self.r_dof = np.array([[jad(f"r{j}_{i}") for i in range(4)] for j in range(1, ARM_N + 1)])
        self.r_q = np.array([[jqa(f"r{j}_{i}") for i in range(4)] for j in range(1, ARM_N + 1)])
        self.h_q = np.array([jqa(f"h{j}") for j in range(1, ARM_N + 1)])
        self.A_ref = 2 * self.rp[1:] * ARM_H
        self.V0 = _frustum(ARM_H, self.rp[:-1], self.rp[1:])

    def _xml(self) -> str:
        rp, H, f = self.rp, ARM_H, self.mass_scale
        az = [(1, 0), (0, 1), (-1, 0), (0, -1)]
        s = ('<body name="p0"><joint name="bx" type="hinge" axis="1 0 0" armature="1e3"/>'
             '<joint name="by" type="hinge" axis="0 1 0" armature="1e3"/>'
             f'<geom type="cylinder" size="{rp[0]} 0.001" mass="0.01"/>'
             + "".join(f'<site name="s0_{i}" pos="{a * rp[0]} {b * rp[0]} 0"/>'
                       for i, (a, b) in enumerate(az)))
        for j in range(1, ARM_N + 1):
            r = rp[j]
            m_rim = f * (M_SPRING + M_SPRING / 2 + (M_SPRING / 2 if j < ARM_N else 0.0))
            mp = f * PLATE_MASS
            Ip = mp * r ** 2 / 4
            s += (f'<body name="p{j}" pos="0 0 {H}">'
                  f'<joint name="h{j}" type="slide" axis="0 0 1"/>'
                  f'<joint name="x{j}" type="hinge" axis="1 0 0"/>'
                  f'<joint name="y{j}" type="hinge" axis="0 1 0"/>'
                  f'<inertial pos="0 0 0" mass="{mp}" diaginertia="{Ip} {Ip} {2 * Ip}"/>')
            for i, (a, b) in enumerate(az):
                s += (f'<body name="rim{j}_{i}" pos="{a * r} {b * r} 0">'
                      f'<joint name="r{j}_{i}" type="slide" axis="{a} {b} 0" '
                      f'stiffness="{ARM_KR}" damping="{ARM_CR}"/>'
                      f'<inertial pos="0 0 0" mass="{m_rim}" diaginertia="1e-12 1e-12 1e-12"/>'
                      f'<site name="s{j}_{i}"/></body>')
        s += "</body>" * (ARM_N + 1)
        ten = "".join(
            f'<spatial name="t{j}_{i}" stiffness="{ARM_K}" damping="{ARM_C}" '
            f'springlength="{np.hypot(H, rp[j] - rp[j - 1])}">'
            f'<site site="s{j - 1}_{i}"/><site site="s{j}_{i}"/></spatial>'
            for j in range(1, ARM_N + 1) for i in range(4))
        return (f'<mujoco><option timestep="{self.dt}" gravity="0 0 0" integrator="implicitfast"/>'
                f'<worldbody>{s}</worldbody><tendon>{ten}</tendon></mujoco>')

    def _forces(self):
        """Eqs. 12-15 at each plate centre B_j, and the transverse constraint force of
        Eq. 8 on each plate's rim."""
        d, B = self.data, self.P[1:]
        x = d.xpos[B]
        v = d.cvel[B, 3:] + np.cross(d.cvel[B, :3], x - d.subtree_com[self.P[0]])
        sp = np.linalg.norm(v, axis=1) + 1e-12
        uv = -v / sp[:, None]                        # fluid velocity relative to the arm
        e = d.xmat[self.P[:-1]].reshape(-1, 3, 3)[:, :, 2]   # compartment axis p_j / h_j
        c = np.einsum("ij,ij->i", e, uv)
        s = np.where(c < 0, -1.0, 1.0)
        ee, c = e * s[:, None], np.abs(c)
        th = np.degrees(np.arccos(np.clip(c, 0.0, 1.0)))
        q = 0.5 * RHO_W * self.A_ref * sp ** 2
        perp = ee - c[:, None] * uv
        pn = np.linalg.norm(perp, axis=1) + 1e-12
        F = (q * np.polyval(E_DRAG, th))[:, None] * uv - (q * np.polyval(E_LIFT, th) / pn)[:, None] * perp
        d.xfrc_applied[B, :3] = F
        d.xfrc_applied[B, 3:] = np.cross(x - d.xipos[B], F)
        if self.volume:
            r = self.rp[1:] + d.qpos[self.r_q].mean(1)
            ra = np.r_[self.rp[0], r[:-1]]
            V = _frustum(ARM_H + d.qpos[self.h_q], ra, r)
            delta = -ARM_KRV * np.abs(np.einsum("ij,ij->i", F, e)) * (V - self.V0)
            d.qfrc_applied[self.r_dof] = delta[:, None]

    def run(self, theta_deg: np.ndarray) -> np.ndarray:
        """Drive the base with theta(t) = phi(t) (degrees, one value per 1 ms task step,
        Eq. 16) from rest; returns the 80 longitudinal spring lengths after every step."""
        mj, m, d = self.mj, self.model, self.data
        mj.mj_resetData(m, d)
        th = np.radians(np.asarray(theta_deg, float))
        w = np.gradient(th) / 1e-3
        out = np.empty((len(th), m.ntendon))
        for k in range(len(th)):
            for _ in range(self.sub):
                d.qpos[:2] = th[k]
                d.qvel[:2] = w[k]
                self._forces()
                mj.mj_step(m, d)
            out[k] = d.ten_length
        if not np.all(np.isfinite(out)):
            raise FloatingPointError("the arm simulation diverged")
        return out
