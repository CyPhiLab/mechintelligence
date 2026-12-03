"""The simplest walking model of Garcia, Chatterjee, Ruina and Coleman (1998), "The simplest
walking model: stability, complexity, and scaling", J. Biomech. Eng. 120: 281-288.

Two rigid massless legs hinged at a point-mass hip, with infinitesimal point-mass feet,
on a slope gamma. Time is in units of sqrt(l/g). theta is the stance leg's angle from the
slope normal, phi the angle between the legs. In the limit of foot mass over hip mass -> 0
the swing phase is (their Eqs. 1-2)

    theta'' = sin(theta - gamma),
    phi''   = theta'' + theta'^2 sin(phi) - cos(theta - gamma) sin(phi).

Heelstrike happens when phi - 2 theta = 0 (Eq. 3), ignoring scuffing while the legs pass
each other ("we ignore scuffing and let the swing leg swing through"). The transition rule
(Eq. 4) swaps the legs: theta+ = -theta-, theta'+ = cos(2 theta-) theta'-,
phi+ = -2 theta-, phi'+ = cos(2 theta-)(1 - cos(2 theta-)) theta'-. The state just after
heelstrike is fixed by (theta, theta'), so the stride map f is two-dimensional; gait cycles
are its fixed points and their stability is the eigenvalues of its Jacobian (Sect. 3-4,
Appendix A.1). The Jacobian is computed with perturbations of size 1e-6 as in Sect. 4.1.

Environment property: the slope gamma.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, fsolve

from .. import register


def z_step(tau0: float) -> float:
    """Their Eq. 5, z(tau0) = (1 + exp tau0) sin tau0 + 3 (exp tau0 - 1)(1 + cos tau0); its
    first two nonzero roots are the short (pi) and long (about 3.8121) step periods."""
    return (1 + np.exp(tau0)) * np.sin(tau0) + 3 * (np.exp(tau0) - 1) * (1 + np.cos(tau0))


def long_period_tau0() -> float:
    return brentq(z_step, 3.3, 4.5)


def stance_angle_asymptotic(gamma, gait: str = "long"):
    """Fig. 3 caption: short period theta* ~ 0.943976 gamma^(1/3) - 0.264561 gamma; long
    period theta* ~ 0.970956 gamma^(1/3) - 0.270837 gamma."""
    a, b = (0.970956, 0.270837) if gait == "long" else (0.943976, 0.264561)
    return a * np.cbrt(gamma) - b * gamma


@dataclass
class SimplestWalker:
    gamma: float = 0.009
    rtol: float = 1e-12
    atol: float = 1e-12

    # -- dynamics ----------------------------------------------------------------------
    def rhs(self, t, x):
        th, thd, ph, phd = x
        thdd = np.sin(th - self.gamma)
        phdd = thdd + thd ** 2 * np.sin(ph) - np.cos(th - self.gamma) * np.sin(ph)
        return [thd, thdd, phd, phdd]

    @staticmethod
    def after_heelstrike(th, thd):
        """Full state just after heelstrike from (theta, theta')+ (Eq. 4 with phi = 2 theta)."""
        return np.array([th, thd, 2 * th, (1 - np.cos(2 * th)) * thd])

    @staticmethod
    def transition(x):
        """Eq. 4 applied to the state just before heelstrike."""
        th, thd = x[0], x[1]
        c = np.cos(2 * th)
        return np.array([-th, c * thd, -2 * th, c * (1 - c) * thd])

    def step(self, th, thd, t_max: float = 12.0, dense: bool = False):
        """One step from (theta, theta')+. Returns the state just before heelstrike, the step
        time, and (if dense) the solution. Heelstrike is the zero of phi - 2 theta that
        follows the swing leg passing the stance leg (that earlier zero is the scuffing the
        paper ignores). None if the walker falls (|theta| > pi/2) or no heelstrike occurs
        within t_max."""
        x0 = self.after_heelstrike(th, thd)

        def fall(t, x):
            return np.pi / 2 - abs(x[0])
        fall.terminal = True

        def cross(direction):
            def g(t, x):
                return x[2] - 2 * x[0]
            g.terminal, g.direction = True, direction
            return g
        kw = dict(rtol=self.rtol, atol=self.atol, method="DOP853", dense_output=dense)
        # Stage 1: phi - 2 theta first rises from zero, then falls through zero as the swing
        # leg passes the stance leg (the scuffing the paper ignores).
        s1 = solve_ivp(self.rhs, (0, t_max), x0, events=(cross(-1), fall), **kw)
        if len(s1.t_events[0]) == 0:
            return None
        t1, x1 = s1.t_events[0][0], s1.y_events[0][0]
        # Stage 2: heelstrike, phi - 2 theta rising through zero again.
        s2 = solve_ivp(self.rhs, (t1, t_max), x1, events=(cross(1), fall), **kw)
        if len(s2.t_events[0]) == 0:
            return None
        if not dense:
            return s2.y_events[0][0], s2.t_events[0][0], None
        sols = (s1, s2)

        class Joined:
            t_end = s2.t_events[0][0]

            @staticmethod
            def sol(t):
                t = np.asarray(t)
                return np.where(t <= t1, s1.sol(np.minimum(t, t1)), s2.sol(np.maximum(t, t1)))
        return s2.y_events[0][0], s2.t_events[0][0], Joined()

    def stride(self, q):
        """The stride map f: (theta, theta')+ -> (theta, theta')+ one step later."""
        r = self.step(*q)
        if r is None:
            return np.array([np.nan, np.nan])
        x = self.transition(r[0])
        return x[:2]

    # -- gait cycles -------------------------------------------------------------------
    def guess(self, gait: str = "long"):
        """Initial guess from the asymptotic solution: theta* from Fig. 3 and, for the hip
        moving as an inverted pendulum through -theta* to theta* in the step time,
        theta'* ~ -theta* (as in Fig. 2, where theta runs from theta* to -theta*)."""
        th = stance_angle_asymptotic(self.gamma, gait)
        tau = long_period_tau0() if gait == "long" else np.pi
        # Inverted pendulum about gamma: theta - gamma = A cosh t + B sinh t through the step.
        A = th - self.gamma
        B = (-th - self.gamma - A * np.cosh(tau)) / np.sinh(tau)
        return np.array([th, B])

    def fixed_point(self, gait: str = "long", q0=None):
        q0 = self.guess(gait) if q0 is None else np.asarray(q0, float)
        def resid(q):
            r = self.stride(q) - q
            return r if np.all(np.isfinite(r)) else np.array([1e3, 1e3])   # fell: steer away
        q, info, ok, msg = fsolve(resid, q0, full_output=True, xtol=1e-13)
        if ok != 1 or not np.all(np.isfinite(q)):
            raise RuntimeError(f"no {gait}-period gait cycle found at gamma={self.gamma}: {msg}")
        return q

    def jacobian(self, q, eps: float = 1e-6):
        J = np.empty((2, 2))
        for j in range(2):
            d = np.zeros(2)
            d[j] = eps
            J[:, j] = (self.stride(q + d) - self.stride(q - d)) / (2 * eps)
        return J

    def cycle(self, gait: str = "long") -> dict:
        q = self.fixed_point(gait)
        lam = np.linalg.eigvals(self.jacobian(q))
        x_minus, tau, _ = self.step(*q)
        return dict(theta=q[0], thetadot=q[1], tau=tau, eig=lam, stable=bool(np.all(np.abs(lam) < 1)))

    def walk(self, q0, n_steps: int):
        """Iterate the stride map; returns the (theta, theta')+ sequence (NaN after a fall)."""
        out = np.full((n_steps + 1, 2), np.nan)
        out[0] = q0
        for k in range(n_steps):
            out[k + 1] = self.stride(out[k])
            if not np.all(np.isfinite(out[k + 1])):
                break
        return out


@register("walker", "3-contact",
          "Simplest passive walker (Garcia et al. 1998): point-mass hip, massless legs, "
          "point feet, on a slope; property: slope.")
def walker(gamma: float = 0.009) -> SimplestWalker:
    return SimplestWalker(gamma=gamma)
