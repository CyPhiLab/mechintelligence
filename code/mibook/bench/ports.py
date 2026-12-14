"""Environmental inputs at a port (thread T11).

An input enters a linear body x' = A x + B u + G xi through its column B. The book's result
for a contact force (@prp-contact) generalizes: if B lies in the range of the noise
intensity G G^T, the whole state's per-sample signal-to-noise ratio about a white input is

    g = B_d^T Q_d^{-1} B_d <= dt * kappa,   g = dt * kappa * (1 + O(dt)),
    kappa = B^T (G G^T)^+ B,

so only the way the input and the noise enter at the port matter. With thermal noise
G G^T = 2 sigma_T^2 diag(0, H^-1 D H^-1) this is J D^+ J^T / (2 sigma_T^2). If B has a part
outside that range, the input reaches states with no noise of their own, and the whole
state's information is unbounded.
"""
from __future__ import annotations

import numpy as np

from .linear import StateSpaceBody
from . import make


def port_constant(body, channel: str) -> dict:
    """kappa = B^T (G G^T)^+ B for one input channel, and the fraction of B (by norm) that
    lies outside the range of G G^T. The theorem needs that fraction to be zero."""
    B = body.B(channel)
    GG = body.GG
    Pinv = np.linalg.pinv(GG)
    outside = float(np.linalg.norm(B - GG @ Pinv @ B) / np.linalg.norm(B))
    return dict(kappa=float((B.T @ Pinv @ B).item()), outside=outside)


def whole_state_gain(body, channel: str, dt: float, states=None) -> float:
    """g = B_d^T Q_d^{-1} B_d for the body sampled at step dt with the input held over each
    step. `states` restricts to a subset of the state (for bodies with states that carry
    neither noise nor this input). Raises LinAlgError if Q_d is singular."""
    s = body.discretize(dt, channel)
    idx = list(range(s.Ad.shape[0])) if states is None else list(states)
    Q, Bd = s.Qd[np.ix_(idx, idx)], s.Bd[idx]
    np.linalg.cholesky(Q)                       # fails if Q_d is singular
    return float((Bd.T @ np.linalg.solve(Q, Bd)).item())


def bird_quasi_steady(**kw) -> StateSpaceBody:
    """The `bird` benchmark with two changes, used to check the port theorem.

    - The gust reaches the wing as quasi-steady lift c (w_g - y_w'), with no Kussner lag,
      so it enters through the air's damping c on the wing.
    - That damping carries its own thermal noise, as the fluctuation-dissipation theorem
      requires of every damper; in `bird` it is a deterministic coupling.

    States: shoulder deflection, body velocity, wing velocity. The lag and turbulence states
    of `bird` are dropped (with no input they stay at zero). Channel: "gust" (m/s).
    """
    b = make("bird", **kw)
    p = b.params
    c = 0.5 * p["rho"] * p["U"] * p["S"] * p["cla"]
    idx = [0, 1, 2]
    A = b.A[np.ix_(idx, idx)]
    f = np.zeros((3, 1))
    f[2, 0] = 1.0 / p["m_w"]
    GG = b.GG[np.ix_(idx, idx)] + 2 * p["sigma_T2"] * c * (f @ f.T)
    sel = lambda i: np.eye(3)[[i]]
    return StateSpaceBody(A_=A, Bs={"gust": c * f}, GG_=GG,
                          parts={"shoulder": sel(0), "body_velocity": sel(1),
                                 "wing_velocity": sel(2)},
                          positions=sel(0), sigma_T2=p["sigma_T2"],
                          name=f"bird (quasi-steady) k_s={p['k_s']:g}", params=dict(p, c=c))
