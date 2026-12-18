"""Thread T8: when information arrives at a part, and how long it stays.

All bodies are linear with Gaussian noise, so every number here is exact (no sampling).
The body starts in its stationary thermal state. An *event* is one input sample
u_0 ~ N(0, q) at the input port at time 0 (or a short profile u_k = a p_k with one random
amplitude a ~ N(0, q)); nothing follows it.

Three curves describe a part:

* the arrival curve  I(u_0; y_0, ..., y_T): what the part's whole record up to T holds;
* the snapshot curve I(u_0; y_t): what the part's reading at one instant holds;
* the capacity curve C_T: the most bits any input law of average power P per sample can put
  into the record of T inputs.

The part's reading is y_k = C x_k + v_k with a small sensor noise v_k ~ N(0, eps^2), as in
`compare.families()`.
"""
from __future__ import annotations

import numpy as np

from . import linear as L

LOG2 = np.log(2.0)


def _selector(body, part) -> np.ndarray:
    return body.part(part) if isinstance(part, str) else np.atleast_2d(part)


# ---------------------------------------------------------------------------------------
# A uniform chain as a LinearBody
# ---------------------------------------------------------------------------------------

def uniform_chain(n: int = 12, m: float = 0.1, k: float = 1.0e4, b: float = 0.5,
                  k_c: float = 1.0e4, b_c: float = 5.0, sigma_T2: float = 1e-4) -> L.LinearBody:
    """A chain of n equal masses m. Node 0 takes the force and touches the ground through a
    contact spring k_c and damper b_c; element j joins node j to node j+1 with a spring k and
    a damper b; the far end is free. Parts are "node0" ... "node{n-1}" (positions). This is
    the chain of `mibook.chain` (thread T2) as a bench body. A slow wave travels
    sqrt(k/m) links per second."""
    H = m * np.eye(n)
    K = np.zeros((n, n))
    D = np.zeros((n, n))
    for j in range(n - 1):
        a = np.zeros(n)
        a[j], a[j + 1] = 1.0, -1.0
        K += k * np.outer(a, a)
        D += b * np.outer(a, a)
    K[0, 0] += k_c
    D[0, 0] += b_c
    J = np.zeros((1, n))
    J[0, 0] = 1.0
    parts = {}
    for j in range(n):
        C = np.zeros((1, 2 * n))
        C[0, j] = 1.0
        parts[f"node{j}"] = C
    params = dict(n=n, m=m, k=k, b=b, k_c=k_c, b_c=b_c, sigma_T2=sigma_T2)
    return L.LinearBody(H=H, D=D, K=K, inputs={"force": J}, parts=parts, sigma_T2=sigma_T2,
                        name="uniform_chain", params=params, build=uniform_chain)


# ---------------------------------------------------------------------------------------
# Arrival: the record over [0, T]
# ---------------------------------------------------------------------------------------

def event_innovations(body, part, channel: str = "force", fs: float = 4000.0,
                      n_steps: int = 400, eps: float = 1e-9, profile=None) -> np.ndarray:
    """Whitened response of the part to a unit event: z_k, k = 0..n_steps-1, shape
    (n_steps, m). The Kalman filter of the noise-only model is causal, so z_0..z_T is the
    whitened record over [0, T] for every T at once."""
    C = _selector(body, part)
    s = body.discretize(1.0 / fs, channel)
    U = np.zeros((n_steps, s.Bd.shape[1], 1))
    p = np.ones(1) if profile is None else np.asarray(profile, float)
    U[:len(p), 0, 0] = p
    Y = L.responses(s, C, U)
    Z = L.Filter.build(s, C, n_steps, eps).whiten(Y)
    return Z.reshape(n_steps, C.shape[0])


def arrival_curve(body, part, channel: str = "force", q: float = 1.0, fs: float = 4000.0,
                  n_steps: int = 400, eps: float = 1e-9, profile=None) -> np.ndarray:
    """I(u_0; y_0, ..., y_T) in bits for T = 0..n_steps-1.

    Formula: I(T) = 1/2 log2(1 + q sum_{k<=T} |z_k|^2), with z_k the whitened response to a
    unit event (`event_innovations`). The sum q sum |z_k|^2 is the signal-to-noise ratio of
    the best linear estimate of u_0 from the record. The curve never decreases."""
    Z = event_innovations(body, part, channel, fs, n_steps, eps, profile)
    return 0.5 * np.log2(1.0 + q * np.cumsum(np.sum(Z ** 2, axis=1)))


def arrival_time(curve: np.ndarray, fs: float, frac: float = 0.5) -> float:
    """First time (seconds) at which the curve reaches `frac` of its last value, with linear
    interpolation between samples. The last value stands for the final value, so the curve
    must be long enough to have levelled off."""
    curve = np.asarray(curve, float)
    target = frac * curve[-1]
    i = int(np.argmax(curve >= target))
    if i == 0:
        return 0.0
    lo, hi = curve[i - 1], curve[i]
    return (i - 1 + (target - lo) / (hi - lo)) / fs


def group_delay(body, part, channel: str = "force", f_hz: float = 1.0) -> float:
    """Group delay -d(phase)/d(omega) in seconds of the continuous-time transfer function
    C (i w - A)^{-1} B from the port to a scalar part, at frequency f_hz (central
    difference)."""
    C = _selector(body, part)
    A, B = body.A, body.B(channel)
    n = A.shape[0]

    def phase_pair(w0, w1):
        h0 = (C @ np.linalg.solve(1j * w0 * np.eye(n) - A, B)).item()
        h1 = (C @ np.linalg.solve(1j * w1 * np.eye(n) - A, B)).item()
        return np.angle(h1 / h0)

    w = 2.0 * np.pi * f_hz
    dw = 1e-3 * w
    return float(-phase_pair(w - dw, w + dw) / (2.0 * dw))


# ---------------------------------------------------------------------------------------
# Persistence: one snapshot at time t
# ---------------------------------------------------------------------------------------

def snapshot_snr(body, part, channel: str = "force", q: float = 1.0, fs: float = 4000.0,
                 n_steps: int = 400, eps: float = 1e-9) -> np.ndarray:
    """Signal-to-noise ratio of one reading: snr_t = q h_t^T N^{-1} h_t, with
    h_t = C A_d^{t-1} B_d the response to a unit event (h_0 = 0) and
    N = C P C^T + eps^2 I the stationary noise of the reading."""
    C = _selector(body, part)
    s = body.discretize(1.0 / fs, channel)
    Ni = np.linalg.inv(C @ s.P @ C.T + eps ** 2 * np.eye(C.shape[0]))
    out = np.zeros(n_steps)
    M = s.Bd
    for t in range(1, n_steps):
        h = (C @ M)[:, 0]
        out[t] = q * h @ Ni @ h
        M = s.Ad @ M
    return out


def snapshot_curve(body, part, channel: str = "force", q: float = 1.0, fs: float = 4000.0,
                   n_steps: int = 400, eps: float = 1e-9) -> np.ndarray:
    """I(u_0; y_t) in bits for t = 0..n_steps-1: 1/2 log2(1 + snr_t), see `snapshot_snr`."""
    return 0.5 * np.log2(1.0 + snapshot_snr(body, part, channel, q, fs, n_steps, eps))


def visible_rates(body, part, channel: str = "force", tol: float = 1e-8) -> np.ndarray:
    """Damping rates -Re(lambda_i) of the modes of A that the event excites and the part
    reads: those with residue (C v_i)(w_i^T B) above `tol` times the largest. Sorted."""
    C = _selector(body, part)
    lam, V = np.linalg.eig(body.A)
    Wl = np.linalg.inv(V)
    res = np.linalg.norm(C @ V, axis=0) * np.abs(Wl @ body.B(channel))[:, 0]
    return np.sort(-lam.real[res > tol * res.max()])


def persistence(body, part, channel: str = "force", q: float = 1.0, fs: float = 4000.0,
                n_steps: int = 400, eps: float = 1e-9, frac: float = 0.5) -> dict:
    """Peak and decay of the snapshot curve.

    peak_time, peak_bits: where I(u_0; y_t) is largest.
    hold_time: the last time at which the snapshot still holds `frac` of its peak.
    decay_rate: slope of -log(snr_t) fitted on the local maxima of the last half of the
      curve (per second). predicted_rate: twice the slowest damping rate visible at the part.
    snr_sum: sum over t of snr_t; for a scalar part snr_sum / (1 + snr_sum) is the linear
      memory capacity of `linear.memory_capacity`."""
    snr = snapshot_snr(body, part, channel, q, fs, n_steps, eps)
    bits = 0.5 * np.log2(1.0 + snr)
    ip = int(np.argmax(bits))
    above = np.nonzero(bits >= frac * bits[ip])[0]
    t = np.arange(n_steps) / fs
    half = n_steps // 2
    tail = np.arange(half, n_steps - 1)
    peaks = tail[(snr[tail] >= snr[tail - 1]) & (snr[tail] >= snr[tail + 1]) & (snr[tail] > 0)]
    if len(peaks) < 3:                       # no oscillation in the tail: use every sample
        peaks = tail[snr[tail] > 0]
    rate = float(-np.polyfit(t[peaks], np.log(snr[peaks]), 1)[0]) if len(peaks) >= 2 else np.nan
    return dict(peak_time=float(t[ip]), peak_bits=float(bits[ip]),
                hold_time=float(t[above[-1]]), decay_rate=rate,
                predicted_rate=float(2.0 * visible_rates(body, part, channel)[0]),
                snr_sum=float(snr.sum()))


# ---------------------------------------------------------------------------------------
# Finite-horizon capacity
# ---------------------------------------------------------------------------------------

def waterfill_bits(g2: np.ndarray, power: float) -> float:
    """max sum_i 1/2 log2(1 + p_i g2_i) over p_i >= 0 with sum p_i = power. The solution is
    p_i = (nu - 1/g2_i)^+ with the level nu set by the power."""
    g2 = np.asarray(g2, float)
    g2 = g2[g2 > g2.max() * 1e-14]
    inv = np.sort(1.0 / g2)
    for k in range(len(inv), 0, -1):
        nu = (power + inv[:k].sum()) / k
        if nu > inv[k - 1]:
            break
    p = np.clip(nu - 1.0 / g2, 0.0, None)
    return float(0.5 * np.sum(np.log2(1.0 + p * g2)))


def capacity_curve(body, part, channel: str = "force", power: float = 1.0, fs: float = 4000.0,
                   horizons=(50, 100, 200, 400), eps: float = 1e-9, prior=None) -> np.ndarray:
    """C_T in bits for each horizon T: the most bits an input u_0..u_{T-1} with
    E sum u_k^2 <= power * T can put into the record y_0..y_T.

    Formula: with Z_T the whitened response of the record to unit inputs at each of the T
    times, C_T = max sum_i 1/2 log2(1 + p_i g_i), g_i the eigenvalues of Z_T^T Z_T,
    sum p_i = power * T (water-filling). The filter is causal, so Z_T is the leading block
    of the matrix for the longest horizon. `prior` is the covariance of the initial state
    (default: stationary)."""
    C = _selector(body, part)
    s = body.discretize(1.0 / fs, channel)
    T_max = int(max(horizons))
    m = C.shape[0]
    U = np.zeros((T_max + 1, 1, T_max))
    U[np.arange(T_max), 0, np.arange(T_max)] = 1.0
    Y = L.responses(s, C, U)
    Z = L.Filter.build(s, C, T_max + 1, eps, P0=prior).whiten(Y)
    out = []
    for T in horizons:
        Zt = Z[:(T + 1) * m, :T]
        out.append(waterfill_bits(np.linalg.eigvalsh(Zt.T @ Zt), power * T))
    return np.array(out)


def capacity_rate(body, part, channel: str = "force", power: float = 1.0, fs: float = 4000.0,
                  eps: float = 1e-9, n_w: int = 4096) -> float:
    """Steady capacity rate in bits per sample for a scalar input: water-filling over
    frequency. With H(w) = C (e^{iw} - A_d)^{-1} B_d and noise spectrum
    S(w) = C (e^{iw} - A_d)^{-1} Q_d (e^{iw} - A_d)^{-*} C^T + eps^2 I, the gain is
    g(w) = H^* S^{-1} H and the rate is the mean over w in (0, pi) of
    1/2 log2(1 + p(w) g(w)), p(w) = (nu - 1/g)^+ with mean `power`."""
    C = _selector(body, part)
    s = body.discretize(1.0 / fs, channel)
    n = s.Ad.shape[0]
    w = (np.arange(n_w) + 0.5) * np.pi / n_w
    g = np.empty(n_w)
    for i, wi in enumerate(w):
        R = C @ np.linalg.inv(np.exp(1j * wi) * np.eye(n) - s.Ad)
        Sn = R @ s.Qd @ R.conj().T + eps ** 2 * np.eye(C.shape[0])
        h = (R @ s.Bd)[:, 0]
        g[i] = (h.conj() @ np.linalg.solve(Sn, h)).real
    return waterfill_bits(g, power * n_w) / n_w


def capacity_fit(body, part, channel: str = "force", power: float = 1.0, fs: float = 4000.0,
                 horizons=(200, 400), eps: float = 1e-9, n_w: int = 4096, prior=None) -> dict:
    """Slope (bits per sample) and intercept (bits) of the line through C_T at the two
    horizons given, with the steady rate of `capacity_rate` for comparison."""
    T1, T2 = horizons
    c1, c2 = capacity_curve(body, part, channel, power, fs, (T1, T2), eps, prior)
    slope = (c2 - c1) / (T2 - T1)
    return dict(slope=float(slope), offset=float(c1 - slope * T1),
                rate=capacity_rate(body, part, channel, power, fs, eps, n_w))


# ---------------------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------------------

def summary(body, part, channel: str = "force", q: float = 1.0, fs: float = 4000.0,
            n_steps: int = 2000, eps: float = 1e-9, horizons=(200, 400),
            capacity: bool = True, n_snap: int | None = None, n_w: int = 4096) -> dict:
    """One row of the table: final bits about the event, arrival times t_50 and t_10
    (from `n_steps` samples of the arrival curve), snapshot peak, hold time and decay rate
    (from `n_snap` samples of the snapshot curve), and, if `capacity`, the capacity rate,
    slope and offset at power q. `settled` is the arrival curve at half its length over its
    last value; it should be close to 1."""
    curve = arrival_curve(body, part, channel, q, fs, n_steps, eps)
    p = persistence(body, part, channel, q, fs, n_snap or n_steps, eps)
    row = dict(final_bits=float(curve[-1]), t50=arrival_time(curve, fs, 0.5),
               t10=arrival_time(curve, fs, 0.1), settled=float(curve[n_steps // 2] / curve[-1]),
               **p)
    if capacity:
        c = capacity_fit(body, part, channel, q, fs, horizons, eps, n_w)
        row.update(cap_rate=c["rate"], cap_slope=c["slope"], cap_offset=c["offset"])
    return row
