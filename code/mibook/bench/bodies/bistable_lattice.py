"""Chains of bistable elements whose bistability comes from their mechanics.

`nadkarni_chain`: the chain of Nadkarni, Daraio and Kochmann (2014), "Dynamics of periodic
mechanical structures containing bistable elastic elements: from elastic to solitary wave
propagation", Phys. Rev. E 90: 023204. Each mass m sits at the joint of two linear springs
k1 inclined between fixed rails a distance delta apart, with horizontal offset L (their
Figs. 1-2); neighbouring masses are joined by springs k2. The spring geometry alone gives
the double-well energy psi(u) = k1 [l(u) - l0]^2, l(u) = sqrt((L - u)^2 + (delta/2)^2)
(their Eqs. 1-2), with stable states u = 0 and u = 2L and the unstable one at u = L.
Dimensionless form (their Eqs. 7-11): u = L u_bar, t = T t_bar with T = sqrt(m / k1),
K_r = k2 / k1, d = delta / (2L):

    u_i'' + K_r (2 u_i - u_{i-1} - u_{i+1}) - F(u_i) = 0,
    F(u) = 2 (1 - u) (1 - l0 / l(u)),  l(u) = sqrt((1 - u)^2 + d^2).

Their numerical examples use d = 1, K_r = 10, T = 1 and 100 cells; the first node is driven
and the last is free.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import register
from ..sampling import MechSim


def nadkarni_force(u, d: float = 1.0):
    """Their Eq. 8 (dimensionless)."""
    l0 = np.sqrt(1 + d * d)
    l = np.sqrt((1 - u) ** 2 + d * d)
    return 2 * (1 - u) * (1 - l0 / l)


def nadkarni_energy(u, d: float = 1.0):
    """psi(u) / (k1 L^2) = (l(u) - l0)^2 (their Eq. 1, dimensionless)."""
    l0 = np.sqrt(1 + d * d)
    return (np.sqrt((1 - u) ** 2 + d * d) - l0) ** 2


def omega0_sq(d: float = 1.0) -> float:
    """Their Eq. 16: omega_0^2 = 2 / (1 + d^2), the linear on-site stiffness."""
    return 2.0 / (1 + d * d)


def dispersion(q, Kr: float = 10.0, d: float = 1.0):
    """Their Eq. 20, the discrete dispersion relation omega(q)."""
    return np.sqrt(omega0_sq(d) + 2 * Kr * (1 - np.cos(q)))


def kink_integral(u, d: float = 1.0):
    """Their Eq. 64 left side, with a = u - 1 and b = sqrt(1 + d^2)(u - 1) /
    sqrt((u - 1)^2 + d^2) (their Eq. 65). It equals -(2 / sqrt(1 + d^2)) times the integral
    of du / sqrt(psi(u)) in their Eq. 63 (checked numerically for several d), so the printed
    Eq. 64 makes the kink narrower by that factor; the simulated kink follows Eq. 63 (see
    tests). Use `kink_position` for the profile."""
    a = np.asarray(u, float) - 1.0
    s = np.sqrt(1 + d * d)
    b = s * a / np.sqrt(a * a + d * d)
    return (2 / s * np.log(a + a / b * s)
            + np.log((1 - a) / (1 + a) * (1 - b) / (1 + b)))


def kink_position(u, v: float, Kr: float = 10.0, d: float = 1.0, z0: float = 0.0, n: int = 20001):
    """Their Eq. 63: position z = x - v t of the displacement level u of a kink moving at
    speed v < c0 = sqrt(Kr) (continuum limit), sqrt((c0^2 - v^2)/2) times the integral of
    du / sqrt(psi(u)) from 1 (z = z0 at u = 1); u falls from 2 behind to 0 ahead."""
    from scipy.integrate import cumulative_trapezoid
    uu = np.linspace(1e-4, 2 - 1e-4, n)
    G = cumulative_trapezoid(1 / np.sqrt(nadkarni_energy(uu, d)), uu, initial=0)
    G -= np.interp(1.0, uu, G)
    return z0 - np.sqrt((Kr - v * v) / 2) * np.interp(u, uu, G)


def kink_energy(v: float, Kr: float = 10.0, d: float = 1.0) -> float:
    """Energy of the kink: the integral of their energy density h = c0^2 u_z^2 (Eq. 68) along
    their Eq. 63, c0^2 sqrt(2 / (c0^2 - v^2)) times the integral of sqrt(psi) over (0, 2):
    E = c0^2 / sqrt(2 (c0^2 - v^2)) [2 sqrt(1 + d^2) - d^2 ln((1 + sqrt(1 + d^2)) /
    (sqrt(1 + d^2) - 1))]. Their printed Eq. 69 has the bracket with the opposite sign,
    which is negative for d = 1."""
    s = np.sqrt(1 + d * d)
    return Kr / np.sqrt(2 * (Kr - v * v)) * (2 * s - d * d * np.log((1 + s) / (s - 1)))


@dataclass
class NadkarniChain:
    n: int = 100
    Kr: float = 10.0
    d: float = 1.0
    damping: float = 0.0

    def accel(self, u, v):
        lap = np.zeros_like(u)
        lap[1:-1] = u[2:] - 2 * u[1:-1] + u[:-2]
        lap[0] = u[1] - u[0]                        # first node: one neighbour
        lap[-1] = u[-2] - u[-1]                     # free end
        return self.Kr * lap + nadkarni_force(u, self.d) - self.damping * v

    def run(self, t_end: float, dt: float = 0.01, u0=None, v0=None, drive=None, every: int = 10):
        """Velocity-Verlet integration. `drive(t)` -> (u, v) prescribes the first node, or
        None to leave it free. Returns times and displacement snapshots."""
        u = np.zeros(self.n) if u0 is None else np.array(u0, float)
        v = np.zeros(self.n) if v0 is None else np.array(v0, float)
        a = self.accel(u, v)
        ts, us = [], []
        for k in range(int(round(t_end / dt))):
            t = k * dt
            if drive is not None:
                u[0], v[0] = drive(t)
            if k % every == 0:
                ts.append(t)
                us.append(u.copy())
            v_half = v + 0.5 * dt * a
            u = u + dt * v_half
            a = self.accel(u, v_half)
            v = v_half + 0.5 * dt * a
        return np.array(ts), np.array(us)


@register("bistable_lattice", "2-nonlinear",
          "Chain of bistable spring elements after Nadkarni, Daraio and Kochmann 2014: masses "
          "on inclined springs (double well from geometry) coupled by springs; drive at node 1.")
def bistable_lattice(n: int = 20, Kr: float = 10.0, d: float = 1.0, gamma: float = 0.05,
                     sigma_T2: float = 1e-3) -> MechSim:
    """Dimensionless chain (m = k1 = L = 1). gamma is an assumed light damping on each mass
    (the paper's analysis is conservative; its numerics use small damping to remove
    transients). sigma_T2 is the declared thermal energy."""
    H = np.eye(n)
    D = gamma * np.eye(n)

    def force(q, p):
        lap = np.zeros_like(q)
        lap[:, 1:-1] = q[:, 2:] - 2 * q[:, 1:-1] + q[:, :-2]
        lap[:, 0] = q[:, 1] - q[:, 0]
        lap[:, -1] = q[:, -2] - q[:, -1]
        return Kr * lap + nadkarni_force(q, d)

    J = np.zeros((1, n))
    J[0, 0] = 1.0
    sim = MechSim(H=H, D=D, force=force, J=lambda q: np.broadcast_to(J, (q.shape[0], 1, n)),
                  sigma_T2=sigma_T2, params=dict(n=n, Kr=Kr, d=d),
                  parts={"first": np.eye(2 * n)[[0]], "last": np.eye(2 * n)[[n - 1]]},
                  name="bistable lattice (Nadkarni)", q0=np.zeros(n))
    return sim
