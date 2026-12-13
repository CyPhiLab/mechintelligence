"""Tilted-beam bistable element and multistable assembly of Shan, Kang, Raney, Wang, Fang,
Candido, Lewis and Bertoldi (2015), "Multistable architected materials for trapping
elastic strain energy", Adv. Mater. 27:4296-4301, and its Supporting Information (SI).

Status (2026-12-04): work in progress, not registered. See "Comparison with the SI tables".

Element (paper, Fig. 2c; SI, "Finite element analysis of elastic tilted beams"). A strip
of length L and thickness t, tilted by theta from the horizontal. The bottom end is fixed;
the top end moves down by u and is held horizontally (no horizontal motion, no rotation).
Fig. 2c does not settle the shape of the ends. Two readings are coded: `ends="square"`, a
rectangle clamped on its end faces (default), and `ends="cut"`, a parallelogram whose ends
are the horizontal cuts where the strip meets the printed layers. Plane strain, nearly incompressible neo-Hookean material, SI Eq. S2:
W = mu0/2 (I1bar - 3) + K0/2 (J - 1)^2 with K0/mu0 = 2500, mu0 = 0.32 MPa.

Model here: 2D finite elements on the strip, bilinear quadrilaterals with one pressure per
element (the Q1/P0 mixed element of Simo, Taylor and Pister 1985, with the pressure
condensed out, so the volumetric energy uses each element's mean J), in plane strain with
I1 = tr(F^T F) + 1. Quasi-static displacement control with Newton's method; derivatives by
automatic differentiation (JAX). The paper used ABAQUS/Explicit with 6-node hybrid
triangles (CPE6MH) and a small damping factor.

From the force-displacement curve P(u): E_in is the area under the positive force up to
the first zero (the energy the beam absorbs), E_out the area of the negative force that
follows (the energy needed to snap it back); both are normalized by t d L mu0 as in SI
Tables I and II (`tables`). "0" in the tables means a snap-through instability without a
second stable state, "N" no snap-through.

Assembly (SI, "Analysis of multistable structures", Eqs. S5-S9). Four rows in series,
each of eight beams in parallel, between rigid layers: P_row(u) = 8 alpha_i P(u_i), the
rows carry the same force, and their displacements add. The imperfection factors
alpha = (0.94, 0.99, 1.02, 1.04) make the rows collapse one after another. Beams with
theta = 40 deg, t/L = 0.12, L = 5.06 mm, out-of-plane depth d = 14.8 mm.

Printed results used in tests/test_bench_shan.py: SI Tables I and II; Fig. 2d; the
single-beam fit of SI Eq. S4 near its peak; the measured row collapse force of about
3.1 N (SI, "Uniaxial compression tests").

Comparison with the SI tables (2026-12-04, 40 x 4 elements, not converged in mesh):
- square ends: bistable at (20, 0.10), (25, 0.12), (30, 0.16) and (40, 0.20) as in the
  tables; E_in is 0.78-0.84 of Table I at these points; E_out is 0.2-4.8 times Table II;
  the runs at (40, 0.12) and (60, 0.14) did not converge.
- cut ends: the bistable region starts about 5-10 deg higher in theta than in the tables;
  E_in at (theta + 5, t/L) is within 2-6% of Table I at (theta, t/L) for theta = 35-40.
Table II's E_out values are close to multiples of 3.85e-4, which suggests coarse sampling
of the force; small values there are uncertain.

SI Eq. S4 (a degree-10 polynomial fit to the FE curve for theta = 40 deg, t/L = 0.12) is
printed with coefficients rounded to four decimals. Near u = 3 mm the rounding alone can
move P by several newtons, and the printed polynomial falls to -1.6 N there, while the
FE curve's negative force is of order 0.1 N. It is used here only near its peak (0.371 N
at u = 0.58 mm), where the rounding error is below 1e-3 N.
"""
from __future__ import annotations

import pathlib

import numpy as np

DATA = pathlib.Path(__file__).resolve().parents[1] / "data" / "shan2015" / "tables.csv"
MU0 = 0.32e6
K_OVER_MU = 2500.0
S4 = (0.0005, -0.0133, 0.1395, -0.8079, 2.8184, -5.9982, 7.3955, -4.2852, -0.2205, 1.2877, 0.0)
S4_GEOMETRY = dict(theta=40.0, tL=0.12, L=5.06e-3, d=14.8e-3)
ALPHA = (0.94, 0.99, 1.02, 1.04)


def tables() -> dict:
    """SI Tables I and II as {"Ein"|"Eout": {(theta, tL): value or "N"}}."""
    out: dict = {"Ein": {}, "Eout": {}}
    rows = [r.split(",") for r in DATA.read_text().splitlines() if r and not r.startswith("#")]
    cols = [float(c) for c in rows[0][2:]]
    for r in rows[1:]:
        for tL, v in zip(cols, r[2:]):
            out[r[0]][(float(r[1]), tL)] = v if v == "N" else float(v)
    return out


def s4(u_mm: np.ndarray) -> np.ndarray:
    """SI Eq. S4, force (N) against displacement (mm); see the module docstring."""
    return np.polyval(S4, u_mm)


def _jax():
    try:
        import jax
        import jax.numpy as jnp
    except ImportError as err:                       # the physics extra is optional
        raise ImportError("the tilted-beam FE needs JAX: uv sync --extra physics") from err
    jax.config.update("jax_enable_x64", True)
    return jax, jnp


_G = np.array([-1.0, 1.0]) / np.sqrt(3.0)
_QP = np.array([(a, b) for a in _G for b in _G])
_DN = np.array([0.25 * np.array([[-(1 - e), (1 - e), (1 + e), -(1 + e)],
                                 [-(1 - x), -(1 + x), (1 + x), (1 - x)]]) for x, e in _QP])


class TiltedStrip:
    """The strip of Fig. 2c in units L = 1, mu0 = 1, unit depth. Forces are per mu0 d L,
    displacements per L, energies per mu0 d L^2."""

    def __init__(self, theta: float, tL: float, nx: int = 60, ny: int = 6,
                 K: float = K_OVER_MU, ends: str = "square"):
        import scipy.sparse as sp
        jax, jnp = _jax()
        self.sp = sp
        self.theta, self.tL = np.radians(theta), tL
        th = self.theta
        w = tL / np.sin(th)                          # horizontal width at the layers
        if ends == "square":                         # rectangle, ends normal to the axis
            pt = lambda x, e: [x * np.cos(th) - e * tL * np.sin(th), x * np.sin(th) + e * tL * np.cos(th)]
        else:                                        # parallelogram cut by the layers
            pt = lambda x, e: [x * np.cos(th) + e * w, x * np.sin(th)]
        X = np.array([pt(x, e) for x in np.linspace(0, 1, nx + 1)
                      for e in np.linspace(-0.5, 0.5, ny + 1)])
        idx = lambda i, j: i * (ny + 1) + j
        E = np.array([[idx(i, j), idx(i, j + 1), idx(i + 1, j + 1), idx(i + 1, j)]
                      for i in range(nx) for j in range(ny)])
        Jm = np.einsum("qan,enb->eqab", _DN, X[E])
        if np.linalg.det(Jm).min() < 0:
            E = E[:, [0, 3, 2, 1]]
            Jm = np.einsum("qan,enb->eqab", _DN, X[E])
        self.X, self.E, self.nn = X, E, len(X)
        detJ = np.linalg.det(Jm)
        dNdX = np.einsum("eqac,qcn->eqan", np.linalg.inv(Jm), _DN)
        self.bot = np.arange(ny + 1)
        self.top = np.arange(nx * (ny + 1), (nx + 1) * (ny + 1))
        fixed = np.zeros((self.nn, 2), bool)
        fixed[self.bot] = fixed[self.top] = True
        self.free = ~fixed.ravel()
        self.dofs = np.stack([2 * E, 2 * E + 1], -1).reshape(len(E), 8)
        self.rows = np.repeat(self.dofs, 8, 1).ravel()
        self.cols = np.tile(self.dofs, (1, 8)).ravel()

        def elem(ue, dN, dJ):
            F = jnp.eye(2)[None] + jnp.einsum("qan,nb->qba", dN, ue)
            J = jnp.linalg.det(F)
            I1 = jnp.einsum("qab,qab->q", F, F) + 1.0              # plane strain, F33 = 1
            V = jnp.sum(dJ)
            Jbar = jnp.sum(J * dJ) / V                             # P0 pressure, condensed
            return jnp.sum(0.5 * (J ** (-2 / 3) * I1 - 3.0) * dJ) + 0.5 * K * V * (Jbar - 1.0) ** 2

        self._e = jax.jit(jax.vmap(elem))
        self._g = jax.jit(jax.vmap(jax.grad(elem)))
        self._h = jax.jit(jax.vmap(jax.hessian(elem)))
        self._args = (jnp.array(dNdX), jnp.array(detJ))
        self._jnp = jnp

    def _ue(self, U):
        return self._jnp.array(U.reshape(-1, 2)[self.E])

    def energy(self, U) -> float:
        return float(self._jnp.sum(self._e(self._ue(U), *self._args)))

    def _egh(self, U):
        ue = self._ue(U)
        g = np.zeros(2 * self.nn)
        np.add.at(g, self.dofs.ravel(), np.asarray(self._g(ue, *self._args)).ravel())
        H = np.asarray(self._h(ue, *self._args)).ravel()
        H = self.sp.csr_matrix((H, (self.rows, self.cols)), shape=(2 * self.nn,) * 2)
        return self.energy(U), g, H

    def _newton(self, U, tol=1e-10, it=60):
        from scipy.sparse.linalg import spsolve
        f = self.free
        for _ in range(it):
            e, g, H = self._egh(U)
            r = g[f]
            if np.linalg.norm(r) < tol:
                return U, True
            du = spsolve(H[f][:, f].tocsc(), -r)
            a = 1.0
            for _ in range(30):                      # backtracking on the energy
                V = U.copy()
                V[f] += a * du
                ev = self.energy(V)
                if np.isfinite(ev) and ev <= e + 1e-4 * a * (r @ du):
                    break
                a *= 0.5
            U = V
        return U, bool(np.linalg.norm(self._egh(U)[1][f]) < 1e-7)

    def sweep(self, us: np.ndarray) -> dict:
        """Push the top layer down through `us` (units of L) from the unloaded strip. Each
        step starts from the tangent predictor. Returns u, the force P pushing down, the
        displacements and a convergence flag per step."""
        from scipy.sparse.linalg import spsolve
        U = np.zeros(2 * self.nn)
        f = self.free
        p = np.zeros(2 * self.nn, bool)
        p[2 * self.top + 1] = True
        u_prev, P, Us, ok = 0.0, [], [], []
        for u in us:
            _, g, H = self._egh(U)
            dp = np.zeros(2 * self.nn)
            dp[p] = -(u - u_prev)
            V = U + dp
            V[f] += spsolve(H[f][:, f].tocsc(), -(g[f] + H[f][:, p] @ dp[p]))
            U, conv = self._newton(V)
            u_prev = u
            P.append(-self._egh(U)[1].reshape(-1, 2)[self.top, 1].sum())
            Us.append(U.copy())
            ok.append(conv)
        return dict(u=np.asarray(us), P=np.array(P), U=np.array(Us), ok=np.array(ok))


def energies(u: np.ndarray, P: np.ndarray, tL: float) -> dict:
    """E_in and E_out (per t d L mu0) from a curve starting at u = 0, P = 0 (units of L and
    mu0 d L), and the classification of SI Tables I and II."""
    u, P = np.r_[0.0, u], np.r_[0.0, P]
    snap = bool((np.diff(P) < 0).any())
    neg = np.where(P[1:] < 0)[0] + 1
    if not len(neg):
        return dict(Ein=0.0, Eout=0.0, snap=snap, bistable=False)
    a = neg[0]
    rest = P[a:] >= 0
    b = a + int(np.argmax(rest)) if rest.any() else len(P) - 1
    Ein = np.trapezoid(P[:a + 1].clip(0), u[:a + 1]) / tL
    Eout = -np.trapezoid(P[a - 1:b + 1].clip(None, 0), u[a - 1:b + 1]) / tL
    return dict(Ein=float(Ein), Eout=float(Eout), snap=snap, bistable=True)


def strip_energies(theta: float, tL: float, nx: int = 60, ny: int = 6, steps: int = 160,
                   u_max: float = 1.9, ends: str = "square") -> dict:
    """Run the strip to u = u_max L sin(theta) and return its curve and energies."""
    s = TiltedStrip(theta, tL, nx, ny, ends=ends)
    us = np.linspace(0, u_max * np.sin(s.theta), steps + 1)[1:]
    run = s.sweep(us)
    return dict(run, **energies(run["u"], run["P"], tL))


def assembly_curve(u_beam: np.ndarray, P_beam: np.ndarray, U_total: np.ndarray,
                   n_par: int = 8, alpha=ALPHA) -> dict:
    """Rows in series under displacement control of the stack (SI Eqs. S5-S9). Row i
    carries n_par alpha_i P(u_i); the rows carry one force F and their displacements add
    to the applied U. An intact row sits on the rising branch of P up to its peak; when
    the force would exceed the peak of the weakest intact row, that row snaps to the
    branch beyond the minimum of P (quasi-static snap, as in the experiments). F at each U
    is found by bisection on the sum of row displacements. Returns U, F and the rows'
    displacements."""
    u_b = np.r_[0.0, np.asarray(u_beam)]
    P_b = np.r_[0.0, np.asarray(P_beam)]
    k_pk = int(np.argmax(P_b[: len(P_b) // 2 + 1]))        # first peak
    k_mn = k_pk + int(np.argmin(P_b[k_pk:]))
    rise_u, rise_P = u_b[: k_pk + 1], P_b[: k_pk + 1]
    back_u, back_P = u_b[k_mn:], P_b[k_mn:]
    if np.any(np.diff(rise_P) <= 0) or np.any(np.diff(back_P) <= 0):
        raise ValueError("P must rise to its first peak and rise again after its minimum")
    a = np.asarray(alpha, float)
    collapsed = np.zeros(len(a), bool)

    def rows_at(F):
        f = F / (n_par * a)
        return np.where(collapsed, np.interp(f, back_P, back_u, left=back_u[0]),
                        np.interp(f, rise_P, rise_u, left=0.0))

    out_F, out_rows = [], []
    for U in U_total:
        while True:
            lo = n_par * np.max(np.where(collapsed, a * back_P[0], -np.inf)) if collapsed.any() else 0.0
            lo = min(lo, 0.0)
            hi = n_par * np.min(np.where(collapsed, np.inf, a * rise_P[-1]))
            if not np.isfinite(hi):
                hi = n_par * a.min() * back_P[-1]
            if rows_at(hi).sum() >= U or collapsed.all():
                break
            collapsed[np.argmin(np.where(collapsed, np.inf, a))] = True    # weakest intact row snaps
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if rows_at(mid).sum() < U else (lo, mid)
        F = 0.5 * (lo + hi)
        out_F.append(F)
        out_rows.append(rows_at(F))
    return dict(U=np.asarray(U_total), F=np.array(out_F), rows=np.array(out_rows))
