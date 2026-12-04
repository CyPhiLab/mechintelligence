"""Curved-beam bistable element of Qiu, Lang and Slocum (2004), "A curved-beam bistable
mechanism", J. Microelectromech. Syst. 13(2):137-146.

A clamped-clamped beam of span l, thickness t, depth b, made stress-free in the shape of
the first buckling mode, w0(x) = (h/2)(1 - cos(2 pi x / l)) (Eq. 7), is pushed at its centre.
With the centre's rotation held (the "second mode constrained"; in practice two beams
clamped together at their centres, Sect. III), the beam is bistable when Q = h/t is large
enough.

Two models are here.

1. Qiu's mode-superposition analysis (Sect. II). The deflection is expanded in the
   buckling modes of the straight beam (Eqs. 17-18), the axial force follows from the
   change of length (Eq. 23), and minimizing the energy gives three kinds of solution
   (Eqs. 32-34). In normalized form, F = f l^3 / (E I h) and Delta = d / h (Eq. 20):
   - first kind, F1(Delta), from Eq. 42 (with the higher modes j = 5, 9, 13, ... of Eq. 30)
     or Eq. 36 (without them);
   - third kind, the straight line F3(Delta) when the axial load reaches the third buckling
     load, N^2 = N3^2 (Eq. 39 without higher modes: F3 = 8 pi^4 - 6 pi^4 Delta).
   The force-displacement curve follows F1 up to d_top, F3 to d_bot, then F1 (Fig. 4).

2. A discretized nonlinear beam (`CurvedBeam`): n straight segments with axial springs
   E A / L0 and rotational springs E I / ell at the nodes (a discrete Kirchhoff rod), both
   ends clamped, the centre's displacement prescribed and its rotation held by a stiff
   penalty. Static equilibrium by energy minimization (trust-region with the exact Hessian
   of the discrete energy, by finite differences of the analytic gradient). This is an
   independent check of Qiu's analysis with no modal truncation and large rotations.

Printed results checked in tests/test_bench_qiu.py:
- Eqs. 38-39: F2 = 4.18 pi^4 - 2.18 pi^4 Delta and F3 = 8 pi^4 - 6 pi^4 Delta; the
  conditions Q > 1.67 (F2 exists) and Q > 2.31 (F3 exists).
- Eqs. 40-41 (without higher modes, Q >> 1): f_top = 8 pi^4, f_bot = 4 pi^4,
  d_mid = 1.33 h, d_top = 8t/(3Q), d_bot = 2h - 8t/(3Q), d_end = 2h - 4t/(3Q).
- Eqs. 43-44 (with higher modes, Q >= 6): f_top = 740, f_bot = 370 (in E I h / l^3),
  d_mid = 4h/3, d_top = 0.16 h, d_bot = 1.92 h, d_end = 1.99 h.
- Fig. 5a: the double beam (twice the force, Eq. 45) with l = 3 mm, t = 6 um, h = 60 um,
  b = 490 um and E = 169 GPa (the paper prints "169 Pa") peaks near 4.5 mN.

Printed inconsistency, Eq. 38. The second buckling load N2 is the root of
tan(N/2) = N/2, which is 2.8606 pi, as Eq. 6 prints (2.86 pi). With it the coefficients of
Eq. 38 are 4.09 and 2.09 (printed 4.18 and 2.18) and the condition of Eq. 38 is
Q > 1.65 (printed 1.67). The printed numbers correspond to N2 near 2.89 pi. The F2 line
does not enter the second-mode-constrained curve, so nothing else depends on it.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq, minimize

PI = np.pi
N1 = 2 * PI                                    # Eq. 5, j = 1
N3 = 4 * PI                                    # Eq. 5, j = 3
N2 = brentq(lambda N: np.tan(N / 2) - N / 2, 2.5 * PI + 1e-9, 3 * PI - 1e-9)   # Eq. 4
_NJ = (np.arange(1, 4 * 400, 4) + 1) * PI     # modes j = 1, 5, 9, ... (Eqs. 29-30)


def second_kind_line() -> tuple[float, float]:
    """Eq. 38 as F2 = a - c Delta; returns (a, c) in units of pi^4."""
    a = N1 ** 2 * N2 ** 2 / 8
    c = N1 ** 2 * (N2 ** 2 - N1 ** 2) / 8
    return a / PI ** 4, c / PI ** 4


def thresholds() -> tuple[float, float]:
    """Smallest Q for which the second (Eq. 38) and third (Eq. 39) kinds exist:
    2 N_j / (sqrt(3) N1)."""
    return 2 * N2 / (np.sqrt(3) * N1), 2 * N3 / (np.sqrt(3) * N1)


def _amplitudes(F: float, n2: float, higher: bool) -> np.ndarray:
    """A_j for j = 1, 5, 9, ... from Eqs. 29-30."""
    nj = _NJ if higher else _NJ[:1]
    A = 4 * F / (nj ** 2 * (n2 - nj ** 2))
    A[0] += -0.5 * N1 ** 2 / (n2 - N1 ** 2)
    return A


def first_kind(n2: float, Q: float, higher: bool = True) -> list[tuple[float, float]]:
    """Eq. 42 (Eq. 36 when `higher` is False): the two (F, Delta) on the first-kind curve
    with axial load N^2 = n2, sorted by Delta."""
    nj = _NJ if higher else _NJ[:1]
    a = np.sum(4 * (n2 - N1 ** 2) ** 2 / (nj ** 2 * (n2 - nj ** 2) ** 2))
    b = -N1 ** 2
    c = n2 * (n2 - N1 ** 2) ** 2 / (12 * Q ** 2) - N1 ** 2 * n2 * (n2 - 2 * N1 ** 2) / 16
    disc = b * b - 4 * a * c
    if disc < 0:
        return []
    out = []
    for F in ((-b - np.sqrt(disc)) / (2 * a), (-b + np.sqrt(disc)) / (2 * a)):
        out.append((float(F), float(1 - 2 * _amplitudes(F, n2, higher).sum())))   # Eq. 21
    return sorted(out, key=lambda r: r[1])


def third_kind(higher: bool = True):
    """F3(Delta) at N^2 = N3^2 (Eq. 39 without higher modes); Delta is linear in F."""
    D0 = 1 - 2 * _amplitudes(0.0, N3 ** 2, higher).sum()
    slope = (1 - 2 * _amplitudes(1.0, N3 ** 2, higher).sum()) - D0
    return lambda Delta: (np.asarray(Delta) - D0) / slope


def key_values(Q: float, higher: bool = True) -> dict:
    """f_top, f_bot (in E I h / l^3) and d_top, d_mid, d_bot, d_end (in h) of Fig. 4."""
    (f_top, d_top), (f_b, d_bot) = first_kind(N3 ** 2 * (1 - 1e-12), Q, higher)
    F3 = third_kind(higher)
    hb = lambda n2: first_kind(n2, Q, higher)[1]
    n2z = brentq(lambda n2: hb(n2)[0], 1e-9, N3 ** 2 * (1 - 1e-12))
    return dict(f_top=f_top, f_bot=-f_b, d_top=d_top, d_bot=d_bot,
                d_mid=float(brentq(F3, 0.0, 2.0)), d_end=hb(n2z)[1])


def qiu_curve(Delta: np.ndarray, Q: float, higher: bool = True) -> np.ndarray:
    """The second-mode-constrained force-displacement curve of Fig. 4: F1 up to d_top,
    F3 up to d_bot, F1 beyond. Requires Q > 2.31."""
    k = key_values(Q, higher)
    n2 = np.linspace(1e-9, N3 ** 2 * (1 - 1e-12), 4000)
    lo = np.array([first_kind(x, Q, higher)[0] for x in n2])
    hi = np.array([first_kind(x, Q, higher)[1] for x in n2])
    lo, hi = lo[np.argsort(lo[:, 1])], hi[np.argsort(hi[:, 1])]
    D = np.asarray(Delta, float)
    F = third_kind(higher)(D)
    a, b = D < k["d_top"], D > k["d_bot"]
    F[a] = np.interp(D[a], lo[:, 1], lo[:, 0])
    F[b] = np.interp(D[b], hi[:, 1], hi[:, 0])
    return F


class CurvedBeam:
    """Discretized nonlinear curved beam in normalized units l = 1, E I = 1; forces are
    returned as F = f l^3 / (E I h) and displacements as Delta = d / h."""

    def __init__(self, Q: float = 10.0, h: float = 0.02, n: int = 40, Kc: float = 1e3):
        self.Q, self.h, self.n = Q, h, n
        t = h / Q
        self.EI, self.EA = 1.0, 12.0 / t ** 2
        x = np.linspace(0.0, 1.0, n + 1)
        self.P0 = np.stack([x, h / 2 * (1 - np.cos(2 * PI * x))], 1)      # Eq. 7
        e0 = np.diff(self.P0, axis=0)
        self.L0 = np.linalg.norm(e0, axis=1)
        th0 = np.arctan2(e0[:, 1], e0[:, 0])
        self.phi0 = np.diff(np.r_[0.0, th0, 0.0])                         # clamped ends
        self.ell = np.r_[self.L0[0] / 2, (self.L0[:-1] + self.L0[1:]) / 2, self.L0[-1] / 2]
        self.c, self.Kc = n // 2, Kc
        self.free = np.ones((n + 1, 2), bool)
        self.free[0] = self.free[-1] = False
        self.free[self.c, 1] = False

    def energy(self, P: np.ndarray) -> tuple[float, np.ndarray]:
        e = np.diff(P, axis=0)
        L = np.linalg.norm(e, axis=1)
        th = np.arctan2(e[:, 1], e[:, 0])
        k = self.EA / self.L0
        dphi = np.diff(np.r_[0.0, th, 0.0]) - self.phi0
        c = self.c
        tc = 0.5 * (th[c - 1] + th[c])                 # centre rotation, held by a penalty
        E = (0.5 * np.sum(k * (L - self.L0) ** 2) + 0.5 * np.sum(self.EI / self.ell * dphi ** 2)
             + 0.5 * self.Kc * tc ** 2)
        a = self.EI / self.ell * dphi
        gth = a[:-1] - a[1:]
        gth[c - 1] += 0.5 * self.Kc * tc
        gth[c] += 0.5 * self.Kc * tc
        gE = (k * (L - self.L0) / L)[:, None] * e
        gE += gth[:, None] * np.stack([-e[:, 1], e[:, 0]], 1) / (L ** 2)[:, None]
        g = np.zeros_like(P)
        g[1:] += gE
        g[:-1] -= gE
        return float(E), g

    def sweep(self, Delta: np.ndarray) -> dict:
        """Push the centre through the displacements Delta (in h), each from the previous
        equilibrium. Returns F and the node positions."""
        P, free = self.P0.copy(), self.free

        def fg(z):
            Q = P.copy()
            Q[free] = z
            E, g = self.energy(Q)
            return E, g[free]

        def hess(z, eps=1e-7):
            g0 = fg(z)[1]
            H = np.empty((len(z), len(z)))
            for i in range(len(z)):
                zz = z.copy()
                zz[i] += eps
                H[i] = (fg(zz)[1] - g0) / eps
            return 0.5 * (H + H.T)

        F, shapes = [], []
        for D in Delta:
            P[self.c, 1] = self.P0[self.c, 1] - D * self.h
            r = minimize(fg, P[free], jac=True, hess=hess, method="trust-exact",
                         options=dict(gtol=1e-9))
            P[free] = r.x
            F.append(-self.energy(P)[1][self.c, 1] / self.h)
            shapes.append(P.copy())
        return dict(Delta=np.asarray(Delta), F=np.array(F), P=np.array(shapes))


def fig5a_double_beam_peak(F_top: float, l=3e-3, t=6e-6, h=60e-6, b=490e-6, E=169e9) -> float:
    """Peak force (N) of the double beam of Fig. 5a: 2 F_top E I h / l^3 (Eq. 45)."""
    I = b * t ** 3 / 12
    return 2 * F_top * E * I * h / l ** 3
