"""Parked, not registered in mibook.bench. With an assumed 5.4 mm beam depth the element is
bistable but does not match the paper's force curve, and the predicted wave speed falls
with d where the measured one rises (ROADMAP, audit). Kept for reference only.

Chain of bistable tilted-beam elements after Raney, Nadkarni, Daraio, Kochmann, Lewis and
Bertoldi (2016), "Stable propagation of mechanical signals in soft media using stored
elastic energy", PNAS 113: 9722-9727, and its Supporting Information (SI).

Element (paper, Fig. 1; SI, "Computation of the on-site potential" and Fig. S3A). Each
bistable element is two tilted beams joined at a central mass. By symmetry one beam is
modelled: its support end A is clamped at the beam's original angle and pushed towards the
mass by a precompression v0 set by the lateral constraint d; its mass end B is clamped at
the same angle, held at v = 0, and moved along the chain by x. The force at B, doubled for
the two beams, is the element's force. Here the beam is an extensible planar elastica
(stretching and bending energy of a discretized centreline, solved by energy minimization
along a displacement-controlled path); the paper used corotational beam finite elements with
a Neo-Hookean axial law, which for the strains here is close to linear.

Values from the paper and SI: beam length L = 7 mm and aspect ratio L/t = 18 (paper, Fig. 1
text); initial slope E = 1.8 MPa (SI); undeformed lateral distance d = 19.0 mm, d from 14.5 to
19.0 mm (SI, Parameters); nodal mass 0.419 g, damping 0.08 N s/m fitted by the authors to the
wave speed at (k, d) = (80 N/m, 17.5 mm), connector stiffness k from 50 to 2,500 N/m (SI).
Beam geometry in Fig. S3A: from A at (0, 0) to B at about (1.8, -6.6) mm before
precompression, so the beam leans about 15 degrees from the constraint direction.

Not given anywhere: the beam's out-of-plane depth. It is assumed to be 5.4 mm, the printed
thickness quoted for the connecting elements (paper, Fig. 1 text: "length 10 mm, width
5 mm, and thickness 5.4 mm"). The precompression per beam is taken as v0 = (19.0 mm - d)/2,
each beam taking half of the change in d.

Chain dynamics (paper, Eq. 3): m x_i'' + gamma x_i' + k (2 x_i - x_{i-1} - x_{i+1})
+ V'(x_i) = 0, all elements starting in the high-energy stable state x_s0 and the first
displaced to the low-energy state x_s1 = 0.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .. import register

L_BEAM = 7e-3
T_BEAM = L_BEAM / 18
E_MOD = 1.8e6
DEPTH = 5.4e-3                        # assumed (see docstring)
D_FREE = 19.0e-3
TILT = np.arctan2(1.8, 6.6)           # from Fig. S3A
MASS = 0.419e-3
GAMMA = 0.08


@dataclass
class TiltedBeam:
    d: float = 17.5e-3
    depth: float = DEPTH
    E: float = E_MOD
    L: float = L_BEAM
    t: float = T_BEAM
    n: int = 60
    tilt: float = TILT

    def __post_init__(self):
        self.EA = self.E * self.depth * self.t
        self.EI = self.E * self.depth * self.t ** 3 / 12
        self.h = self.L / self.n
        self.v0 = (D_FREE - self.d) / 2
        # Undeformed centreline from A (0, 0) to B, leaning by `tilt` from the -y axis.
        self.e0 = np.array([np.sin(self.tilt), -np.cos(self.tilt)])
        self.X0 = np.outer(np.arange(self.n + 1) * self.h, self.e0)

    def _pos(self, z, x):
        P = self.X0.copy()
        P[0] = np.array([0.0, -self.v0])                    # A pushed towards the mass
        P[-1] = self.X0[-1] + np.array([x, 0.0])             # B moved along the chain
        P[1:-1] = z.reshape(-1, 2)
        return P

    def _energy_grad(self, P):
        """Energy and its gradient with respect to all node positions."""
        seg = np.diff(P, axis=0)
        ell = np.linalg.norm(seg, axis=1)
        Es = 0.5 * self.EA / self.h * np.sum((ell - self.h) ** 2)
        gs = (self.EA / self.h * (ell - self.h) / ell)[:, None] * seg        # dE/dseg
        ang = np.arctan2(seg[:, 1], seg[:, 0])
        a0 = np.arctan2(self.e0[1], self.e0[0])
        full = np.concatenate([[a0], ang, [a0]])
        dphi = np.angle(np.exp(1j * np.diff(full)))                         # n + 1 values
        w = np.full(len(dphi), self.h)
        w[0] = w[-1] = self.h / 2                                           # clamped ends
        Eb = 0.5 * self.EI * np.sum(dphi ** 2 / w)
        tau = self.EI * dphi / w                                            # dE/d(dphi)
        dE_dang = tau[:-1] - tau[1:]                                        # segment angles
        perp = np.stack([-seg[:, 1], seg[:, 0]], 1) / (ell ** 2)[:, None]
        gseg = gs + dE_dang[:, None] * perp
        G = np.zeros_like(P)
        G[1:] += gseg
        G[:-1] -= gseg
        return Es + Eb, G

    def solve(self, x, z0):
        from scipy.optimize import minimize

        def f(z):
            E, G = self._energy_grad(self._pos(z, x))
            return E, G[1:-1].ravel()
        sol = minimize(f, z0, jac=True, method="L-BFGS-B",
                       options=dict(maxiter=20000, maxcor=30, ftol=1e-16, gtol=1e-13))
        return sol.x

    def force_curve(self, x_max: float = 7e-3, n_steps: int = 141):
        """Element force (two beams) against the mass displacement x measured from the first
        equilibrium after precompression, in the direction of snap-through (Fig. S3A: the
        precompressed beam pushes B away from the lean; snap-through carries B back across).
        F > 0 resists the displacement, as in their Fig. S3B."""
        z = self.X0[1:-1].ravel().copy()
        # 1. First equilibrium: sweep B outwards from its undeformed position.
        grid = np.linspace(0, 4e-3, 81)
        Fx = []
        for xb in grid:
            z = self.solve(xb, z)
            Fx.append(self._energy_grad(self._pos(z, xb))[1][-1, 0])
        Fx = np.array(Fx)
        k = int(np.flatnonzero((Fx[:-1] < 0) & (Fx[1:] >= 0))[0])
        x_e1 = grid[k] - Fx[k] * (grid[k + 1] - grid[k]) / (Fx[k + 1] - Fx[k])
        self.x_e1 = x_e1
        # 2. Sweep back through snap-through.
        z = self.solve(x_e1, z)
        xs = np.linspace(0, x_max, n_steps)
        F, shapes = [], []
        for x in xs:
            xb = x_e1 - x
            z = self.solve(xb, z)
            P = self._pos(z, xb)
            F.append(-2 * self._energy_grad(P)[1][-1, 0])
            shapes.append(P)
        return xs, np.array(F), shapes


def stable_states(xs, F):
    """Zero crossings of the element force with positive slope (stable equilibria)."""
    s = np.flatnonzero((F[:-1] < 0) & (F[1:] >= 0) | (F[:-1] <= 0) & (F[1:] > 0))
    out = [0.0] if abs(F[0]) < 1e-9 * np.abs(F).max() else []
    for i in s:
        out.append(xs[i] - F[i] * (xs[i + 1] - xs[i]) / (F[i + 1] - F[i]))
    return np.array(out)


@dataclass
class RaneyChain:
    xs: np.ndarray                      # element force table (m)
    F: np.ndarray                       # (N)
    n: int = 50
    k: float = 80.0
    m: float = MASS
    gamma: float = GAMMA

    def force(self, x):
        return np.interp(x, self.xs, self.F)

    def run(self, t_end: float = 0.5, dt: float = 2e-6, every: int = 50):
        """All elements start in the high-energy state x_s0, the first is moved to x_s1 = 0
        (held there). Returns times, displacements and velocities."""
        x_s0 = stable_states(self.xs, self.F)[-1]
        x = np.full(self.n, x_s0)
        x[0] = 0.0
        v = np.zeros(self.n)

        def acc(x, v):
            lap = np.zeros_like(x)
            lap[1:-1] = x[2:] - 2 * x[1:-1] + x[:-2]
            lap[-1] = x[-2] - x[-1]                          # free far end
            a = (self.k * lap - self.force(x) - self.gamma * v) / self.m
            a[0] = 0.0                                       # first element held at x_s1
            return a
        a = acc(x, v)
        ts, X, V = [], [], []
        for s in range(int(t_end / dt)):
            if s % every == 0:
                ts.append(s * dt)
                X.append(x.copy())
                V.append(v.copy())
            vh = v + 0.5 * dt * a
            x = x + dt * vh
            a = acc(x, vh)
            v = vh + 0.5 * dt * a
        return np.array(ts), np.array(X), np.array(V), x_s0

    def wave(self, t_end: float = 0.5, dt: float = 2e-6) -> dict:
        """Wave speed by tracking the point of maximum particle speed (paper: 'computed by
        tracking the point of maximum particle velocity'), and pulse width as the number of
        elements between 10% and 90% of the transition (paper's definition), averaged over
        the middle of the chain."""
        t, X, V, x_s0 = self.run(t_end, dt)
        idx = np.argmax(np.abs(V[:, 1:]), axis=1) + 1
        frac = 1 - X / x_s0                                   # 0 before, 1 after transition
        k = (idx > 0.2 * self.n) & (idx < 0.8 * self.n)
        if k.sum() < 5:
            return dict(speed=np.nan, width=np.nan, t=t, X=X)
        spacing = 1.0                                         # elements
        speed_el = np.polyfit(t[k], idx[k], 1)[0]
        width = np.mean([np.sum((f > 0.1) & (f < 0.9)) for f in frac[k]])
        return dict(speed_elements=speed_el, width=width, t=t, X=X, x_s0=x_s0)


@register("raney_chain", "3-contact",
          "Chain of bistable tilted-beam elements after Raney et al. 2016 (PNAS): on-site force "
          "from elastic beam mechanics, soft connectors; a transition wave propagates.")
def raney_chain(d: float = 17.5e-3, k: float = 80.0, n: int = 50, depth: float = DEPTH) -> RaneyChain:
    xs, F, _ = TiltedBeam(d=d, depth=depth).force_curve()
    return RaneyChain(xs=xs, F=F, n=n, k=k)
