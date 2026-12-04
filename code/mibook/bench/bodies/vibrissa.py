"""A rat vibrissa (whisker): a tapered, intrinsically curved cantilever pushed against an
object, after Birdwell et al. (2007), "Biomechanical models for radial distance
determination by the rat vibrissal system", J. Neurophysiol. 98: 2439-2455, and Quist and
Hartmann (2012), "Mechanical signals at the base of a rat vibrissa: the effect of intrinsic
vibrissa curvature and implications for tactile exploration", J. Neurophysiol. 107:
2298-2312.

Geometry (Quist and Hartmann, Methods, "typical of a C2 vibrissa"): arc length 35 mm, base
diameter 163 um, taper ratio (base over tip diameter) 15, Young's modulus 3 GPa, intrinsic
curvature y = A x^2 with A = 0.0233 1/mm. Birdwell et al. model the whisker as a cone
(radius falling linearly to zero at the tip).

Closed forms (Birdwell et al.):
- Eq. 4: small-angle deflection of a cone of base radius r_b, length L, under a force F at
  arc length a:
  y(x) = 2 F L x^2 (3 L a - L x - 2 a x) / (3 E pi r_b^4 (L - x)^2) for x <= a, and
  y(x) = 2 F L a^2 (3 L x - L a - 2 a x) / (3 E pi r_b^4 (L - a)^2) for x >= a;
- Eq. 6: base moment M = C theta (1/d - 1/L_BT), C = 3 E pi r_b^4 / 4 = 3 E I_base;
- Eq. 8: radial distance d = C L_BT / (C + (dM/dtheta) L_BT).

Large deflection (Quist and Hartmann, Methods): the vibrissa is "discretized into a series
of rigid links connected by torsional springs", with the change in curvature at each node
kappa_i = M_i / (E_i I_i) (their Eq. 1); the contact force and its arc length are varied
until the contact point lies on the object. Here the contact is frictionless, so the force
is normal to the deformed whisker; the base is rotated by theta_push against a point object
that the undeflected whisker touched at arc length s.

`vibrissa` registers the linear dynamic body (tapered Euler-Bernoulli finite elements, a
follicle spring at the base) for the information measures.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import root

from .. import register
from ..linear import LinearBody

C2 = dict(length=0.035, d_base=163e-6, taper=15.0, E=3e9, A=0.0233e3)   # A in 1/m


# ---------------------------------------------------------------------------------------
# Birdwell et al. (2007) closed forms
# ---------------------------------------------------------------------------------------

def birdwell_deflection(x, a, F, E, r_base, L):
    """Their Eq. 4 (cone, small angles)."""
    x = np.asarray(x, float)
    k = 2 * F * L / (3 * E * np.pi * r_base ** 4)
    inner = k * x ** 2 * (3 * L * a - L * x - 2 * a * x) / (L - np.minimum(x, a)) ** 2
    outer = k * a ** 2 * (3 * L * x - L * a - 2 * a * x) / (L - a) ** 2
    return np.where(x <= a, inner, outer)


def birdwell_C(E, r_base):
    return 3 * E * np.pi * r_base ** 4 / 4


def birdwell_moment(theta, d, E, r_base, L_bt):
    """Their Eq. 6."""
    return birdwell_C(E, r_base) * theta * (1 / d - 1 / L_bt)


def birdwell_distance(dM_dtheta, E, r_base, L_bt):
    """Their Eq. 8."""
    C = birdwell_C(E, r_base)
    return C * L_bt / (C + dM_dtheta * L_bt)


# ---------------------------------------------------------------------------------------
# Quasi-static large deflection (Quist and Hartmann 2012)
# ---------------------------------------------------------------------------------------

@dataclass
class Vibrissa:
    length: float = C2["length"]
    d_base: float = C2["d_base"]
    taper: float = C2["taper"]          # base / tip diameter; np.inf for a cone
    E: float = C2["E"]
    A: float = C2["A"]                  # intrinsic curvature y = A x^2 (1/m); 0 = straight
    n: int = 200
    rest: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        L, n = self.length, self.n
        self.ds = L / n
        s_nodes = np.arange(n + 1) * self.ds
        d_tip = 0.0 if np.isinf(self.taper) else self.d_base / self.taper
        s_mid = s_nodes[:-1]                       # springs at the base end of each link
        d = self.d_base + (d_tip - self.d_base) * s_mid / L
        self.EI = self.E * np.pi * d ** 4 / 64
        self.k = self.EI / self.ds                 # kappa = M/(EI) over a link of length ds
        # Rest shape: y = A x^2 parametrised by arc length (heading angle of each link).
        x = np.linspace(0, L, 20001)
        y = self.A * x ** 2
        arc = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
        xs = np.interp(s_nodes, arc, x)
        ys = self.A * xs ** 2
        heading = np.arctan2(np.diff(ys), np.diff(xs))
        self.rest = heading                        # absolute heading of each link at rest

    def shape(self, heading, theta_base=0.0):
        h = heading + theta_base
        pts = np.concatenate([[[0.0, 0.0]], np.cumsum(self.ds * np.stack([np.cos(h), np.sin(h)], 1), 0)])
        return pts, h

    def point(self, pts, s):
        """Position on the whisker at arc length s (linear along the link)."""
        i = min(int(s // self.ds), self.n - 1)
        f = s / self.ds - i
        return pts[i] + f * (pts[i + 1] - pts[i]), i

    def deform(self, P, s, theta_base, heading0=None, iters=200, tol=1e-13):
        """Shape under a force vector P at arc length s (link headings), by fixed-point
        iteration on the large-deflection moment balance."""
        h = self.rest.copy() if heading0 is None else heading0.copy()
        for _ in range(iters):
            pts, habs = self.shape(h, theta_base)
            c, j = self.point(pts, s)
            # Moment at each spring node i (base end of link i) from P at c, for i <= j.
            r = c[None, :] - pts[:-1]
            M = r[:, 0] * P[1] - r[:, 1] * P[0]
            M[j + 1:] = 0.0
            dk = M / self.k                       # change in relative angle at each node
            h_new = self.rest + np.cumsum(dk)
            if np.max(np.abs(h_new - h)) < tol:
                h = h_new
                break
            h = 0.5 * h + 0.5 * h_new
        return h

    def push(self, s_contact: float, theta_push: float, side: int = +1) -> dict:
        """Rotate the base by theta_push against a point object that touches the undeflected
        whisker at arc length s_contact. side=+1 puts the object on the concave side (the
        side the intrinsic curvature bends towards), -1 on the convex side. Returns base
        forces (axial Fx along the base tangent, transverse Fy), base moment Mz, the contact
        force, its arc length and the deformed shape."""
        pts0, _ = self.shape(self.rest)
        obj, _ = self.point(pts0, s_contact)
        # Rotating the base towards the object: the object sits on the concave side (+y for
        # A > 0); rotating by +theta moves the whisker towards +y.
        rot = side * theta_push
        state = {"h": self.rest.copy()}

        def resid(z):
            F, s = z
            s = float(np.clip(s, 1e-6, self.length - 1e-6))
            for _ in range(5):                    # force normal to the deformed whisker
                pts, habs = self.shape(state["h"], rot)
                _, j = self.point(pts, s)
                nvec = side * np.array([-np.sin(habs[j]), np.cos(habs[j])])   # towards the object side
                P = -F * nvec                     # the object pushes the whisker back
                state["h"] = self.deform(P, s, rot, state["h"])
            pts, _ = self.shape(state["h"], rot)
            c, _ = self.point(pts, s)
            return c - obj

        F0 = 1e-6
        sol = root(resid, [F0, s_contact], method="hybr", options=dict(xtol=1e-12))
        F, s = sol.x
        pts, habs = self.shape(state["h"], rot)
        _, j = self.point(pts, s)
        nvec = side * np.array([-np.sin(habs[j]), np.cos(habs[j])])
        P = -F * nvec
        c, _ = self.point(pts, s)
        # Reaction at the base: force -P, moment -(c x P). Resolve along the base tangent.
        t = np.array([np.cos(habs[0]), np.sin(habs[0])])
        nb = np.array([-t[1], t[0]])
        Rf = -P
        Mz = -(c[0] * P[1] - c[1] * P[0])
        return dict(F=F, s=s, Fx=float(Rf @ t), Fy=float(Rf @ nb), Mz=float(Mz), shape=pts,
                    object=obj, ok=bool(sol.success and F > 0))


# ---------------------------------------------------------------------------------------
# Linear dynamic body: tapered Euler-Bernoulli finite elements
# ---------------------------------------------------------------------------------------

_GP, _GW = np.polynomial.legendre.leggauss(4)


def _hermite(xi, h):
    return np.array([1 - 3 * xi ** 2 + 2 * xi ** 3, h * (xi - 2 * xi ** 2 + xi ** 3),
                     3 * xi ** 2 - 2 * xi ** 3, h * (-xi ** 2 + xi ** 3)])


def _hermite_dd(xi, h):
    return np.array([-6 + 12 * xi, h * (-4 + 6 * xi), 6 - 12 * xi, h * (-2 + 6 * xi)]) / h ** 2


def tapered_fe(n_el, length, d_base, taper, E, rho):
    """Stiffness and mass of a tapered cantilever (cubic Hermite elements, Gauss quadrature
    of E I(x) and rho A(x)); dofs (w, w') per node, base node included."""
    d_tip = 0.0 if np.isinf(taper) else d_base / taper
    h = length / n_el
    nd = 2 * (n_el + 1)
    K, M = np.zeros((nd, nd)), np.zeros((nd, nd))
    for e in range(n_el):
        ke, me = np.zeros((4, 4)), np.zeros((4, 4))
        for gp, gw in zip(_GP, _GW):
            xi = 0.5 * (gp + 1)
            x = (e + xi) * h
            d = d_base + (d_tip - d_base) * x / length
            EI = E * np.pi * d ** 4 / 64
            rA = rho * np.pi * d ** 2 / 4
            B = _hermite_dd(xi, h)
            N = _hermite(xi, h)
            ke += 0.5 * gw * h * EI * np.outer(B, B)
            me += 0.5 * gw * h * rA * np.outer(N, N)
        idx = slice(2 * e, 2 * e + 4)
        K[idx, idx] += ke
        M[idx, idx] += me
    return K, M, h


@register("vibrissa", "1-linear",
          "Rat vibrissa (C2 geometry of Quist and Hartmann 2012): tapered cantilever in a "
          "compliant follicle, touched at a point; Birdwell et al. 2007 closed forms.")
def vibrissa(n_el: int = 12, length: float = C2["length"], d_base: float = C2["d_base"],
             taper: float = C2["taper"], E: float = C2["E"], rho: float = 1300.0,
             k_f: float = 1e-4, b_f: float = 1e-8, beta: float = 1e-5, contact: float = 0.6,
             sigma_T2: float = 1e-12) -> LinearBody:
    """Linear dynamics about the straight shape. contact: contact location as a fraction of
    the length. rho, k_f, b_f, beta and sigma_T2 are assumed (no source). 12 elements by
    default: with the taper of 15 the bending stiffness falls by 15^4 along the length, and
    with 16 elements the stiffness matrix (condition number about 1e11) makes the exact
    information computations fail."""
    Kf, Mf, h = tapered_fe(n_el, length, d_base, taper, E, rho)
    nd = Kf.shape[0]
    keep = np.arange(1, nd)                       # base deflection removed; base angle kept
    K = Kf[np.ix_(keep, keep)].copy()
    H = Mf[np.ix_(keep, keep)].copy()
    D = beta * K.copy()
    K[0, 0] += k_f
    D[0, 0] += b_f
    a = contact * length
    e = min(int(a // h), n_el - 1)
    load = np.zeros(nd)
    load[2 * e:2 * e + 4] = _hermite((a - e * h) / h, h)
    J = load[keep][None, :]
    n = H.shape[0]

    def sel(i):
        C = np.zeros((1, 2 * n))
        C[0, i] = 1.0
        return C
    params = dict(n_el=n_el, length=length, d_base=d_base, taper=taper, E=E, rho=rho, k_f=k_f,
                  b_f=b_f, beta=beta, contact=contact, sigma_T2=sigma_T2)
    return LinearBody(H=H, D=D, K=K, inputs={"force": J}, parts={"follicle": sel(0), "tip": sel(n - 2)},
                      sigma_T2=sigma_T2, name=f"vibrissa contact={contact:g}", params=params,
                      build=vibrissa)
