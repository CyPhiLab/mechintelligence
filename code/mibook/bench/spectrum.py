"""One spectrum, many measures (thread T13).

Setting: a linear body with Gaussian noise, a part, and an environmental input channel.
Over a window the whitened record of the part is z = Z w + n, with n ~ N(0, I) and input
coefficients w ~ N(0, sigma_a^2 I_k). The *spectrum* of the record is the list
s_1 >= ... >= s_k >= 0 of eigenvalues of sigma_a^2 Z^T Z (`relevance.mode_snr`). Rotating w
and z turns the record into k independent scalar channels x_i = sqrt(s_i) w_i + n_i (unit
variances), so s_i is the signal-to-noise ratio of mode i.

This module sorts the measures of other approaches into three classes.

(a) Functions of the spectrum alone (given sigma_a and k, which are settings of the
    comparison): `measures_from_spectrum`.
      bits        1/2 sum log2(1 + s_i)                  information held, I(X;W)
      mc          sum s_i / (1 + s_i)                    linear memory capacity of the record
      mmse        sigma_a^2 sum 1 / (1 + s_i)            least mean squared error of the input
      van_trees   sigma_a^2 sum 1 / (1 + s_i)            Bayesian Cramer-Rao bound (attained)
      fisher_trace  sum s_i / sigma_a^2                  trace of the Fisher matrix Z^T Z
      capacity    water-filling over g_i = s_i / sigma_a^2 at power k sigma_a^2
      design_bits 1/2 sum log2 s_i                       the finite term of the low-noise limit
      rank        number of s_i > 0                      k (1 - Geiger-Kubin relative loss)
      density_var sum s_i / (1 + s_i)  (nats^2)          variance of the information density
    and the bottleneck and distortion-rate curves of `relevance`.
    Three identities tie these together:
      mc = k - mmse / sigma_a^2 = d(nats held) / d ln(sigma_a) = density_var.
(b) Functions of a spectrum of a *different* record: `linear.memory_capacity` (one
    snapshot, white input history), `linear.empowerment` (readout at the horizon, known
    start), `linear.white_input_bits` and `di_rate` (same window, white input:
    `white_spectrum`).
(c) Not functions of the spectrum: Fisher information about a body property, one-step
    transfer entropy, per-coordinate credit and SURD parts, the singular values of the
    noise-free map.

The consequence (`dominates`, `family_report`): if one spectrum is at least the other mode
by mode, every class (a) measure that is nondecreasing in each s_i orders the two items the
same way, so two such measures can disagree only on a pair whose spectra cross.
"""
from __future__ import annotations

import itertools

import numpy as np

from . import approaches as ap
from . import linear as L
from . import relevance as rv

LN2 = np.log(2.0)


# -- records and their spectra ------------------------------------------------------------

def whitened_response(body, part="whole", channel: str = "force", t_window: float = 0.085,
                      fs: float = 4000.0, band_hz: float = 100.0, eps: float = 1e-9) -> np.ndarray:
    """The matrix Z of the whitened record z = Z w + n, n ~ N(0, I): the noise-free response
    to each of the k input coefficients, passed through the part's whitening filter.
    Shape (n_t * m, k). Same sampling as `linear.profile_bits`."""
    C, s, n_t, k, Y = ap._setup(body, part, channel, t_window, fs, band_hz)
    return L.Filter.build(s, C, n_t, eps).whiten(Y)


def spectrum(body, part="whole", channel: str = "force", **kw) -> np.ndarray:
    """The mode signal-to-noise ratios s_i, largest first: eigenvalues of sigma_a^2 Z^T Z.
    A thin name for `relevance.mode_snr`; keywords t_window, fs, band_hz, sigma_a, eps."""
    return rv.mode_snr(body, part, channel, **kw)


def family_kwargs(fam) -> dict:
    """The window settings of a `compare.Family`, as keywords for `spectrum`."""
    return dict(t_window=fam.t_window, fs=fam.fs, band_hz=fam.band_hz, sigma_a=fam.sigma_a,
                eps=fam.eps)


def family_spectra(fam) -> dict:
    """label -> spectrum, for every item of a `compare.Family`."""
    kw = family_kwargs(fam)
    return {label: spectrum(body, part, fam.channel, **kw) for label, body, part in fam.items}


def white_spectrum(body, part="whole", channel: str = "force", q: float = 1.0, n_t: int = 400,
                   fs: float = 4000.0, eps: float = 0.0) -> np.ndarray:
    """Spectrum of the same kind of record for a white input: the coefficients are the
    n_t - 1 input samples that can reach the record, each N(0, q). 1/2 sum log2(1 + s_i)
    equals `linear.white_input_bits`, the directed information over the window."""
    C = body.part(part) if isinstance(part, str) else np.atleast_2d(part)
    s = body.discretize(1.0 / fs, channel)
    U = np.eye(n_t)[:, None, :n_t - 1]
    Z = L.Filter.build(s, C, n_t, eps).whiten(L.responses(s, C, U))
    return np.clip(np.linalg.eigvalsh(q * (Z.T @ Z))[::-1], 0.0, None)


def snapshot_spectrum(body, part="whole", channel: str = "force", q: float = 1.0,
                      fs: float = 4000.0) -> np.ndarray:
    """Spectrum of the record behind `linear.memory_capacity`: one snapshot of the part, in
    its stationary thermal noise, about the whole past of a white N(0, q) input."""
    return np.sort(L.memory_capacity(body, part, channel, q, fs)["lam"])[::-1]


# -- class (a): functions of the spectrum ---------------------------------------------------

def waterfill(gains, power: float) -> tuple[float, np.ndarray]:
    """Capacity in bits of parallel channels y_i = sqrt(g_i) a_i + n_i (unit noise) under
    sum E a_i^2 <= power: max sum 1/2 log2(1 + p_i g_i) with p_i = (nu - 1/g_i)^+ and
    sum p_i = power. Returns (bits, p). Channels with zero gain get no power."""
    g = np.asarray(gains, float)
    p = np.zeros_like(g)
    pos = np.where(g > 0)[0]
    if pos.size == 0 or power <= 0:
        return 0.0, p
    inv = np.sort(1.0 / g[pos])
    for m in range(inv.size, 0, -1):
        nu = (power + inv[:m].sum()) / m
        if nu > inv[m - 1]:
            break
    p[pos] = np.clip(nu - 1.0 / g[pos], 0.0, None)
    return float(0.5 * np.sum(np.log2(1.0 + p * g))), p


def effective_modes(s) -> float:
    """Participation ratio of the bits per mode b_i = 1/2 log2(1 + s_i):
    (sum b_i)^2 / sum b_i^2. It is k when every mode holds the same and 1 when one mode
    holds everything."""
    b = np.log1p(np.asarray(s, float))
    return float(b.sum() ** 2 / np.sum(b ** 2)) if b.sum() > 0 else 0.0


def measures_from_spectrum(s, sigma_a: float = 1.0, zero: float = 0.0) -> dict:
    """Every class (a) measure, from the spectrum s (and the input scale sigma_a).

    bits = 1/2 sum log2(1+s); mc = sum s/(1+s); mmse = sigma_a^2 sum 1/(1+s);
    van_trees = trace of the inverse of the Bayesian information Z^T Z + I/sigma_a^2, which
    has eigenvalues (1+s)/sigma_a^2, so it equals mmse; fisher_trace = sum s/sigma_a^2;
    capacity = `waterfill` over g = s/sigma_a^2 at the power k sigma_a^2 that the Gaussian
    ensemble itself uses; rank = number of s_i > `zero`; gk_relative_loss = (k - rank)/k;
    design_bits = 1/2 sum log2 s over the nonzero modes; density_var = sum s/(1+s) nats^2;
    strong = number of s_i > 1; n_eff = `effective_modes`.
    """
    s = np.asarray(s, float)
    k = s.size
    rank = int(np.sum(s > zero))
    mmse = sigma_a ** 2 * float(np.sum(1.0 / (1.0 + s)))
    mc = float(np.sum(s / (1.0 + s)))
    return dict(
        k=k, bits=rv.held_bits(s), mc=mc, mmse=mmse, mmse_fraction=mmse / (k * sigma_a ** 2),
        van_trees=mmse, fisher_trace=float(s.sum()) / sigma_a ** 2,
        capacity=waterfill(s / sigma_a ** 2, k * sigma_a ** 2)[0],
        rank=rank, gk_relative_loss=(k - rank) / k,
        design_bits=float(0.5 * np.sum(np.log2(s[s > zero]))) if rank else -np.inf,
        density_var=mc, strong=int(np.sum(s > 1.0)), n_eff=effective_modes(s))


#: class (a) measures that are nondecreasing in every s_i (sign +1) or nonincreasing (-1).
MONOTONE = dict(bits=1, mc=1, mmse=-1, fisher_trace=1, capacity=1, rank=1, design_bits=1)


def bits_at_scale(s, c: float) -> float:
    """Bits held when the input amplitude sigma_a is multiplied by c: the spectrum becomes
    c^2 s, so the result is 1/2 sum log2(1 + c^2 s_i)."""
    return rv.held_bits(c * c * np.asarray(s, float))


def two_number_prediction(bits: float, n_eff: float) -> dict:
    """Memory capacity of the flat spectrum with the same bits and effective number of
    modes: n_eff modes, each with s = 2^(2 bits / n_eff) - 1, so mc = n_eff s / (1 + s)."""
    s = 2.0 ** (2.0 * bits / n_eff) - 1.0
    return dict(s=s, mc=n_eff * s / (1.0 + s))


# -- direct computations, with no modes (used as checks) ------------------------------------

def direct_measures(Z: np.ndarray, sigma_a: float) -> dict:
    """The same quantities from covariance matrices of z = Z w + n, without the spectrum.

    bits = 1/2 log2 det(I + sigma_a^2 Z Z^T); mmse = trace of the posterior covariance
    (Z^T Z + I/sigma_a^2)^-1; mc = sum over input coefficients of the fraction of variance
    that the best linear readout of the record explains, tr(S_wz S_zz^-1 S_zw) / sigma_a^2;
    fisher = Z^T Z, the Fisher matrix about w for a fixed w."""
    n, k = Z.shape
    Szz = sigma_a ** 2 * Z @ Z.T + np.eye(n)
    Swz = sigma_a ** 2 * Z.T
    post = np.linalg.inv(Z.T @ Z + np.eye(k) / sigma_a ** 2)
    return dict(bits=0.5 * np.linalg.slogdet(Szz)[1] / LN2, mmse=float(np.trace(post)),
                mc=float(np.trace(Swz @ np.linalg.solve(Szz, Swz.T))) / sigma_a ** 2,
                fisher=Z.T @ Z)


def information_density_samples(s, n: int, rng) -> np.ndarray:
    """n samples, in nats, of the information density ln p(x|w)/p(x) of the mode channels
    x_i = sqrt(s_i) w_i + n_i. Its mean is the nats held and its variance sum s_i/(1+s_i)."""
    s = np.asarray(s, float)
    w = rng.standard_normal((n, s.size))
    e = rng.standard_normal((n, s.size))
    x = np.sqrt(s) * w + e
    return np.sum(0.5 * np.log1p(s) - 0.5 * e ** 2 + 0.5 * x ** 2 / (1.0 + s), axis=1)


# -- class (c): counterexamples -------------------------------------------------------------

def rotate_rows(rows: np.ndarray, angle: float) -> np.ndarray:
    """An orthogonal change of coordinates of a two-row part: the rows (r0, r1) become
    (cos r0 - sin r1, sin r0 + cos r1). The stacked part spans the same readings, and
    isotropic readout noise keeps its law, so the spectrum does not change."""
    c, sn = np.cos(angle), np.sin(angle)
    return np.array([[c, -sn], [sn, c]]) @ np.atleast_2d(rows)


def credit_under_rotation(body, rows: np.ndarray, angle: float, channel: str = "force",
                          **kw) -> dict:
    """Per-coordinate credit (`approaches.coordinate_credit`) and SURD parts
    (`approaches.surd_gaussian`) for a two-coordinate part before and after `rotate_rows`,
    with the spectrum of the stacked part in both coordinates."""
    out = {}
    for name, R in (("before", np.atleast_2d(rows)), ("after", rotate_rows(rows, angle))):
        cr = ap.coordinate_credit(body, [R[0], R[1]], channel=channel, **kw)
        mi = {(0,): cr["alone"][0], (1,): cr["alone"][1], (0, 1): cr["total"]}
        red, syn = ap.surd_gaussian(mi, 2)
        out[name] = dict(spectrum=spectrum(body, R, channel, **kw), total=cr["total"],
                         alone=cr["alone"], shapley=cr["shapley"],
                         redundant=red[(0, 1)], unique=max(red[(0,)], red[(1,)]),
                         synergy=syn[(0, 1)])
    return out


def property_fisher_pair(body, params, part="whole", **kw) -> dict:
    """Fisher information about log(parameter) from the part's thermal record
    (`linear.window_fisher`) for several parameters of one body. The body, part and hence
    spectrum are the same for all of them; the values differ."""
    return {p: L.window_fisher(body, p, part, **kw) for p in params}


# -- dominance and crossing -----------------------------------------------------------------

def dominates(sa, sb, rtol: float = 1e-9) -> bool:
    """True when spectrum sa is at least sb mode by mode after sorting: s^A_i >= s^B_i for
    every i (up to a relative tolerance on the largest value). Spectra of unequal length
    are padded with zeros."""
    a = np.sort(np.asarray(sa, float))[::-1]
    b = np.sort(np.asarray(sb, float))[::-1]
    n = max(a.size, b.size)
    a, b = np.pad(a, (0, n - a.size)), np.pad(b, (0, n - b.size))
    return bool(np.all(a >= b - rtol * max(a[0], b[0], 1e-300)))


def relation(sa, sb, rtol: float = 1e-9) -> str:
    """'A' if sa dominates sb, 'B' if sb dominates sa, 'equal' if both, else 'cross'."""
    ab, ba = dominates(sa, sb, rtol), dominates(sb, sa, rtol)
    return "equal" if ab and ba else "A" if ab else "B" if ba else "cross"


def family_report(fam, measures=("bits", "mc", "mmse", "capacity", "fisher_trace",
                                 "design_bits"), rtol: float = 1e-9) -> dict:
    """Spectra, class (a) measures, and the pair structure of one `compare.Family`.

    Returns
      spectra, table        per item;
      n_pairs, n_ordered, n_cross   pairs whose spectra are dominance-ordered or cross;
      reversals             {(m1, m2): [(a, b), ...]} pairs that the two measures order
                            oppositely (each measure taken with its sign in `MONOTONE`);
      reversals_at_ordered  the number of such reversals at a dominance-ordered pair
                            (the dominance statement says it is 0);
      violations            dominance-ordered pairs on which some measure in `measures`
                            ranks the dominated item strictly higher (also 0).
    """
    sp = family_spectra(fam)
    table = {lab: measures_from_spectrum(s, fam.sigma_a) for lab, s in sp.items()}
    labels = list(sp)
    rel = {}
    for a, b in itertools.combinations(labels, 2):
        rel[(a, b)] = relation(sp[a], sp[b], rtol)
    val = lambda lab, m: MONOTONE[m] * table[lab][m]
    tol = lambda x, y: 1e-9 * max(abs(x), abs(y), 1e-300)
    violations = []
    for (a, b), r in rel.items():
        if r in ("A", "B"):
            hi, lo = (a, b) if r == "A" else (b, a)
            for m in measures:
                if val(hi, m) < val(lo, m) - tol(val(hi, m), val(lo, m)):
                    violations.append((hi, lo, m))
    reversals, at_ordered = {}, 0
    for m1, m2 in itertools.combinations(measures, 2):
        lst = []
        for (a, b), r in rel.items():
            d1, d2 = val(a, m1) - val(b, m1), val(a, m2) - val(b, m2)
            if (abs(d1) > tol(val(a, m1), val(b, m1)) and abs(d2) > tol(val(a, m2), val(b, m2))
                    and d1 * d2 < 0):
                lst.append((a, b))
                at_ordered += r != "cross"
        reversals[(m1, m2)] = lst
    n_cross = sum(r == "cross" for r in rel.values())
    return dict(spectra=sp, table=table, relation=rel, n_pairs=len(rel),
                n_ordered=len(rel) - n_cross, n_cross=n_cross, reversals=reversals,
                reversals_at_ordered=at_ordered, violations=violations)


def two_number_fit(fam_report: dict) -> dict:
    """How well (bits, n_eff) predicts memory capacity on a family: for each item the
    relative error of `two_number_prediction` against the true mc. Returns the per-item
    errors and their largest absolute value."""
    err = {}
    for lab, row in fam_report["table"].items():
        pred = two_number_prediction(row["bits"], row["n_eff"])["mc"]
        err[lab] = pred / row["mc"] - 1.0
    return dict(errors=err, worst=max(abs(e) for e in err.values()))


def fig_crossing(a: str = "node4", b: str = "node5"):
    """Left: the spectra of two parts of the Hauser network that cross. Right: what one mode
    of signal-to-noise ratio s adds to the bits held and to the memory capacity."""
    import matplotlib.pyplot as plt
    from . import compare
    fam = [f for f in compare.families() if f.name == "network"][0]
    kw = family_kwargs(fam)
    fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.4))
    for lab in (a, b):
        body, part = next((bd, pt) for l, bd, pt in fam.items if l == lab)
        s = spectrum(body, part, fam.channel, **kw)
        ax[0].semilogy(np.arange(1, s.size + 1), s, marker="o", ms=3, label=lab)
    ax[0].set_xlabel("mode, strongest first")
    ax[0].set_ylabel("signal-to-noise ratio $s_i$")
    ax[0].legend(frameon=False)
    x = np.logspace(-2, 3, 200)
    ax[1].semilogx(x, 0.5 * np.log2(1 + x), label="bits held, $\\frac{1}{2}\\log_2(1+s)$")
    ax[1].semilogx(x, x / (1 + x), label="memory capacity, $s/(1+s)$")
    ax[1].set_xlabel("signal-to-noise ratio $s$ of one mode")
    ax[1].set_ylabel("contribution of the mode")
    ax[1].legend(frameon=False)
    fig.tight_layout()
    return fig
