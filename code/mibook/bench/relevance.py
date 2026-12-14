"""How many bits must a controller receive? (thread T9)

A body part X holds I(X;W) bits about an environmental input W: the force profile of
`linear.profile_bits`, with i.i.d. N(0, sigma_a^2) coefficients. A controller does not see X.
It receives a message T made from X, and the rate I(X;T) counts the bits it receives.

With the noise whitened, the part's record is z = Z w + n with n ~ N(0, I). The singular
value decomposition of sigma_a Z splits this into independent scalar channels ("modes"):
x_i = sqrt(s_i) w_i + n_i, where the s_i are the eigenvalues of the Gram matrix
sigma_a^2 Z^T Z. Mode i holds 1/2 log2(1 + s_i) bits, and its squared correlation with W is
rho_i^2 = s_i / (1 + s_i).

Two closed forms follow from the s_i alone.

* Information bottleneck (Tishby, Pereira and Bialek 1999; Gaussian case, Chechik et al.
  2005): the largest I(T;W) for a given rate I(X;T). A message that keeps r_i nats of mode i
  carries -1/2 ln(1 - rho_i^2 (1 - e^{-2 r_i})) nats about W. The best split of a total
  rate puts r_i = 1/2 ln(s_i (1 - lam) / lam) into every mode with rho_i^2 > lam, and
  nothing into the rest; lam in (0, 1) is the slope of the curve.
* Distortion and rate: the smallest mean squared error E|W - What|^2 for a given rate. The
  error is the error of the best estimate from X itself, sigma_a^2 sum 1/(1 + s_i), plus the
  error of describing that estimate, whose covariance has eigenvalues sigma_a^2 rho_i^2, at
  the given rate (reverse water-filling).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from . import approaches as ap
from . import linear as L

LN2 = np.log(2.0)


def mode_snr(body, part="whole", channel: str = "force", t_window: float = 0.085,
             fs: float = 4000.0, band_hz: float = 100.0, sigma_a: float = 100.0,
             eps: float = 1e-9) -> np.ndarray:
    """The mode signal-to-noise ratios s_i of a part, largest first: the eigenvalues of the
    Gram matrix whose 1/2 log2 det(I + .) is `profile_bits`."""
    C, s, n_t, k, Y = ap._setup(body, part, channel, t_window, fs, band_hz)
    Z = L.Filter.build(s, C, n_t, eps).whiten(Y)
    g = np.linalg.eigvalsh(sigma_a ** 2 * (Z.T @ Z))[::-1]
    return np.clip(g, 0.0, None)


def held_bits(s) -> float:
    """I(X;W) in bits: 1/2 sum log2(1 + s_i)."""
    return float(0.5 * np.sum(np.log1p(np.asarray(s, float))) / LN2)


def _ib_at_slope(s: np.ndarray, lam: float) -> tuple[float, float, np.ndarray]:
    """The point of the bottleneck curve where its slope is lam: (rate, relevant bits,
    per-mode rates in bits)."""
    with np.errstate(divide="ignore"):
        arg = s * (1.0 - lam) / lam
    r = np.where(arg > 1.0, 0.5 * np.log(np.where(arg > 1.0, arg, 1.0)), 0.0)   # nats
    rho2 = s / (1.0 + s)
    iw = -0.5 * np.log1p(-rho2 * (-np.expm1(-2.0 * r)))
    return float(r.sum() / LN2), float(iw.sum() / LN2), r / LN2


def gaussian_bottleneck(s, rates) -> np.ndarray:
    """The information bottleneck curve: for each rate R (bits the controller receives),
    the most bits I(T;W) about the input that a message of that rate can carry."""
    s = np.asarray(s, float)
    s = s[s > 0]
    out = []
    for R in np.atleast_1d(rates):
        if R <= 0 or s.size == 0:
            out.append(0.0)
            continue
        f = lambda u: _ib_at_slope(s, 1.0 / (1.0 + np.exp(u)))[0] - R
        u_lo, u_hi = np.log(1.0 / s.max()), np.log(1.0 / s.max()) + 1.0
        while f(u_hi) < 0:
            u_hi += 2.0 * (u_hi - u_lo)
        u = brentq(f, u_lo, u_hi, xtol=1e-13, rtol=1e-13)
        out.append(_ib_at_slope(s, 1.0 / (1.0 + np.exp(u)))[1])
    return np.array(out)


def rate_for_fraction(s, fraction: float) -> float:
    """The fewest bits a controller must receive to get `fraction` of the bits the part
    holds about the input (fraction < 1; getting all of them needs an unbounded rate)."""
    s = np.asarray(s, float)
    s = s[s > 0]
    target = fraction * held_bits(s)
    f = lambda u: _ib_at_slope(s, 1.0 / (1.0 + np.exp(u)))[1] - target
    u_lo, u_hi = np.log(1.0 / s.max()), np.log(1.0 / s.max()) + 1.0
    while f(u_hi) < 0:
        u_hi += 2.0 * (u_hi - u_lo)
    u = brentq(f, u_lo, u_hi, xtol=1e-13, rtol=1e-13)
    return _ib_at_slope(s, 1.0 / (1.0 + np.exp(u)))[0]


def weak_mode_cost(fraction: float) -> float:
    """Bits per mode needed to keep `fraction` of a mode's bits, in the limit of a weak mode
    (s -> 0): 1/2 log2(1 / (1 - fraction)). It does not depend on how weak the mode is."""
    return float(-0.5 * np.log2(1.0 - fraction))


def mode_rate_for_fraction(s: float, fraction: float) -> float:
    """Bits needed to keep `fraction` of one mode's 1/2 log2(1 + s) bits."""
    e = 1.0 - (1.0 + s) * (1.0 - (1.0 + s) ** (-fraction)) / s
    return float(-0.5 * np.log2(e))


def distortion_rate(s, rates, sigma_a: float = 1.0) -> np.ndarray:
    """The smallest mean squared error E|W - What|^2 over all coefficients for a controller
    that receives R bits about the part, for each R in `rates`. At R = 0 it is
    sigma_a^2 * k; as R grows it falls to the error of the best estimate from the whole
    part, sigma_a^2 * sum 1 / (1 + s_i)."""
    s = np.asarray(s, float)
    mmse = sigma_a ** 2 * float(np.sum(1.0 / (1.0 + s)))
    v = sigma_a ** 2 * s / (1.0 + s)            # variances of the best estimate's modes
    v = np.sort(v[v > 0])[::-1]
    logv = np.log(v)
    out = []
    for R in np.atleast_1d(rates):
        if R <= 0 or v.size == 0:
            out.append(mmse + float(v.sum()))
            continue
        # reverse water-filling: the m largest modes are described down to a common
        # error theta, the rest are not described at all
        for m in range(v.size, 0, -1):
            log_th = (logv[:m].sum() - 2.0 * R * LN2) / m
            if log_th <= logv[m - 1] and (m == v.size or log_th >= logv[m]):
                break
        out.append(mmse + m * float(np.exp(log_th)) + float(v[m:].sum()))
    return np.array(out)


def linear_message_bits(Zs: np.ndarray, A: np.ndarray, noise: np.ndarray) -> tuple[float, float]:
    """A direct check, with no modes: for a record x = Zs w + n (w, n standard normal) and a
    message T = A x + e with e ~ N(0, diag(noise)), return (I(X;T), I(T;W)) in bits."""
    Sx = Zs @ Zs.T + np.eye(Zs.shape[0])
    St = A @ Sx @ A.T + np.diag(noise)
    St_x = np.diag(noise)
    St_w = A @ A.T + np.diag(noise)
    ld = lambda M: np.linalg.slogdet(M)[1]
    return (0.5 * (ld(St) - ld(St_x)) / LN2, 0.5 * (ld(St) - ld(St_w)) / LN2)
