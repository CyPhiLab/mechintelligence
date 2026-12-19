"""One table for the measures about the body's own next state (threads T12 and T13).

`bench.compare_all` ranks sixteen measures about an *input*. This module does the same for
the measures that ask what a body's present says about its own next value. Everything is
for the stationary thermal motion with no input, one step at each family's sampling rate,
and exact for Gaussians (no sampling).

Notation: z is the state at one sample, z' the state one step later, z' = A_d z + w with
w ~ N(0, Q_d) and z ~ N(0, P). For a state coordinate i, "rest" is every coordinate but i.

Measures per coordinate i, in bits unless stated:
- own:    I(z_i'; z_i), what the coordinate's present says about its next value;
- total:  I(z_i'; z) = 1/2 log2(P_ii / Q_d,ii), what the whole present state says;
- leak:   I(z_i'; rest | z_i), what only the other coordinates add (Lozano-Duran and
          Arranz); frac = leak / total;
- te_in:  sum over j != i of I(z_i'; z_j | every coordinate but j), the conditional
          transfer entropies into i;
- sv_in:  sum over j != i of Sinha and Vaidya's transfer from j to i;
- te_out: sum over j != i of I(z_j'; z_i | every coordinate but i);
- sv_out: sum over j != i of Sinha and Vaidya's transfer from i to j;
- ee:     I(z_i at the last k samples; z_i at the next k samples), the excess entropy
          (predictive information) of the coordinate's own time series over a short window;
- mcw:    I(z'; z) for the whole state, Zahedi and Ay's MC_W of the passive body (one
          number per body);
- fte:    the one-step Fisher information of the coordinate about one property of the
          body (Prokopenko and colleagues), where the family names a property;
- bits:   the window bits about the family's input, kept for comparison only.

Entropy production is left out: `bridges.check_dissipation` works on a shaken chain, and
no per-coordinate entropy production of the thermal motion is available to reuse.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.linalg import toeplitz
from scipy.stats import spearmanr

from .. import bridges
from . import approaches as ap
from . import compare as cmp
from . import compare_all as ca
from . import linear as L
from . import make

STATE = ("own", "total", "leak", "frac", "te_in", "sv_in", "te_out", "sv_out", "ee", "mcw",
         "fte")
ALL = STATE + ("bits",)
EE_WINDOW = 2          # k of the excess-entropy window, in samples
NETWORK_NODES = 14     # the network family uses the x position of every other free node


def sampled(body, dt: float) -> L.Sampled:
    """The body sampled at step dt, with its stationary covariance.

    For a mechanical body with thermal noise the stationary covariance is known in closed
    form, P = sigma_T^2 E^-1 with E the energy metric, and that form is used. The general
    Lyapunov solver loses accuracy on a stiff body: on the vibrissa its diagonal is off by
    more than 100% for some coordinates, and then A_d P A_d^T + Q_d = P fails (see
    `stationarity_gap`). `LinearBody.stationary_cov` now uses the closed form as well."""
    s = body.discretize(dt)
    if isinstance(body, L.LinearBody) and body.noise_intensity is None:
        P = body.sigma_T2 * np.linalg.inv(body.energy_metric())
        s = replace(s, P=0.5 * (P + P.T))
    return s


def stationarity_gap(s: L.Sampled) -> float:
    """Largest relative error of diag(A_d P A_d^T + Q_d) against diag(P); zero when P is
    the stationary covariance of the sampled body."""
    R = s.Ad @ s.P @ s.Ad.T + s.Qd - s.P
    return float(np.max(np.abs(np.diag(R)) / np.diag(s.P)))


def predictability(body, dt: float) -> dict:
    """One-step predictability of the whole state of a linear body sampled at step dt.

    Since z' = A_d z + w, the entropy of z' given z is that of w, and z' has the stationary
    covariance P, so
        I(z'; z) = 1/2 log2 det(P) - 1/2 log2 det(Q_d).
    Returns `formula` (this expression), `direct` (the same mutual information from the
    joint covariance of (z, z') by `approaches.one_step_cmi`), `sum_total` (the sum over
    coordinates of I(z_i'; z)), and `tc_state`, `tc_noise`: the total correlations
    1/2 sum_i log2 S_ii - 1/2 log2 det S of P and of Q_d. They satisfy
        formula = sum_total - tc_state + tc_noise.
    """
    s = sampled(body, dt)
    N = s.P.shape[0]
    ld = lambda M: np.linalg.slogdet(M)[1] / L.LOG2
    tc = lambda M: 0.5 * (np.sum(np.log2(np.diag(M))) - ld(M))
    everyone = list(range(N))
    return dict(formula=float(0.5 * (ld(s.P) - ld(s.Qd))),
                direct=float(ap.one_step_cmi(s.Ad, s.Qd, s.P, everyone, everyone, [])),
                sum_total=float(0.5 * np.sum(np.log2(np.diag(s.P) / np.diag(s.Qd)))),
                tc_state=float(tc(s.P)), tc_noise=float(tc(s.Qd)))


def series_excess(s: L.Sampled, i: int, k: int = EE_WINDOW) -> float:
    """I(z_i at k consecutive samples; z_i at the next k samples) in bits. The 2k samples
    of the scalar series are Gaussian with covariance c_l = (A_d^l P)_ii at lag l."""
    c, M = [], s.P.copy()
    for _ in range(2 * k):
        c.append(M[i, i])
        M = s.Ad @ M
    return float(bridges._gauss_mi(toeplitz(c), k) / L.LOG2)


def state_measures(body, fs: float, coords, k: int = EE_WINDOW) -> dict:
    """The per-coordinate measures of the module docstring for the state coordinates
    `coords` of a body sampled at fs: {measure: array over coords}, plus the per-body
    number "mcw" repeated for every coordinate.

    own, total, leak and the transfer entropies use `approaches.one_step_cmi` (total and
    leak are the quantities of `approaches.information_leak`, computed here with the
    covariance of `sampled`); Sinha and Vaidya's transfers use `approaches.sv_transfer`; ee
    is `series_excess`; mcw is `predictability`."""
    s = sampled(body, 1.0 / fs)
    N = s.Ad.shape[0]
    out = {m: [] for m in STATE if m != "fte"}
    mcw = predictability(body, 1.0 / fs)["formula"]
    for i in coords:
        others = [j for j in range(N) if j != i]
        total = ap.one_step_cmi(s.Ad, s.Qd, s.P, list(range(N)), [i], [])
        leak = ap.one_step_cmi(s.Ad, s.Qd, s.P, others, [i], [i])
        out["own"].append(ap.one_step_cmi(s.Ad, s.Qd, s.P, [i], [i], []))
        out["total"].append(total)
        out["leak"].append(leak)
        out["frac"].append(leak / total)
        out["te_in"].append(sum(ap.one_step_cmi(s.Ad, s.Qd, s.P, [j], [i],
                                                [m for m in range(N) if m != j])
                                for j in others))
        out["sv_in"].append(sum(ap.sv_transfer(s.Ad, s.Qd, s.P, [j], [i]) for j in others))
        out["te_out"].append(sum(ap.one_step_cmi(s.Ad, s.Qd, s.P, [i], [j], others)
                                 for j in others))
        out["sv_out"].append(sum(ap.sv_transfer(s.Ad, s.Qd, s.P, [i], [j]) for j in others))
        out["ee"].append(series_excess(s, i, k))
        out["mcw"].append(mcw)
    return {m: np.array(v, dtype=float) for m, v in out.items()}


# -- families ------------------------------------------------------------------------------

def _coord(body, part) -> int:
    C = body.part(part) if isinstance(part, str) else np.atleast_2d(part)
    return int(np.flatnonzero(C[0])[0])


def state_families() -> list[cmp.Family]:
    """The families of this study, built from `compare_all.families()` with every part a
    single state coordinate:

    - "legs, rotor":  the seven leg designs, coordinate = rotor angle;
    - "legs, link":   the six designs with a series spring, coordinate = link angle;
      property for fte = the series stiffness;
    - "network":      the x position of every other free node of the Hauser network
                      (`NETWORK_NODES` coordinates, to keep the per-pair sums cheap);
    - "vibrissa":     the seven coordinates along the vibrissa;
    - "gull states":  the four states of one gull;
    - "gull wings":   the pitch rate at the six wrist angles.
    The foil is left out: its part has two coordinates."""
    fams = {f.name: f for f in ca.families()}
    out = []

    def clone(f, name, items, fisher, note):
        return cmp.Family(name, items, f.channel, f.fs, f.q, f.sigma_a, f.t_window, f.band_hz,
                          f.horizon, f.eps, fisher, note)
    legs = fams["legs"]
    out.append(clone(legs, "legs, rotor", legs.items, None, "leg designs; coordinate = rotor"))
    out.append(clone(legs, "legs, link",
                     [(lab, b, "link") for lab, b, _ in legs.items if "link" in b.parts],
                     ("ks", {}), "leg designs with a series spring; coordinate = link"))
    net = fams["network"]
    body = net.items[0][1]
    items = []
    for lab, _, part in net.items[::2][:NETWORK_NODES]:
        items.append((f"{lab} x", body, body.part(part)[:1]))
    out.append(clone(net, "network", items, net.fisher, "x positions of free nodes"))
    out.append(clone(fams["vibrissa"], "vibrissa", fams["vibrissa"].items,
                     fams["vibrissa"].fisher, "coordinates along the vibrissa"))
    out.append(clone(fams["gull parts"], "gull states", fams["gull parts"].items, None,
                     "the four states of one gull"))
    out.append(clone(fams["gull wings"], "gull wings", fams["gull wings"].items, None,
                     "wrist angles of the gull; coordinate = pitch rate"))
    return out


def family_table(fam: cmp.Family) -> dict:
    """All measures for every item of a family: {label: {measure: value}}. Items that share
    a body are computed together. fte is NaN where the family names no property."""
    rows = {}
    by_body: dict[int, list] = {}
    for label, body, part in fam.items:
        by_body.setdefault(id(body), []).append((label, body, part))
    for group in by_body.values():
        body = group[0][1]
        coords = [_coord(body, part) for _, _, part in group]
        m = state_measures(body, fam.fs, coords)
        for n, (label, _, part) in enumerate(group):
            r = {name: float(v[n]) for name, v in m.items()}
            r["fte"] = np.nan
            if fam.fisher is not None and body.build is not None and fam.fisher[0] in body.params:
                C = np.zeros((1, body.A.shape[0]))
                C[0, coords[n]] = 1.0
                r["fte"] = float(ap.one_step_fisher(body, fam.fisher[0], fam.fs, C))
            r["bits"] = float(L.profile_bits(body, part, fam.channel, t_window=fam.t_window,
                                             fs=fam.fs, band_hz=fam.band_hz,
                                             sigma_a=fam.sigma_a, eps=fam.eps))
            rows[label] = r
    return {label: rows[label] for label, _, _ in fam.items}


def rank_agreement(rows: dict, measures=ALL) -> tuple[list[str], np.ndarray]:
    """Spearman correlations between the measures that are finite and vary across the items
    by more than `compare_all.VARIES` of their largest value (the rule of
    `compare_all.rank_agreement`)."""
    vals = {m: np.array([r[m] for r in rows.values()]) for m in measures}
    names = [m for m in measures if np.all(np.isfinite(vals[m]))
             and np.ptp(vals[m]) > ca.VARIES * max(1e-300, np.abs(vals[m]).max())]
    X = np.column_stack([vals[m] for m in names])
    return names, np.atleast_2d(spearmanr(X).correlation)


def run() -> dict:
    """{family: rows, names, rho, note, with_bits}. `with_bits` is the Spearman correlation
    of each next-state measure with the window bits about the input."""
    out = {}
    for fam in state_families():
        rows = family_table(fam)
        names, rho = rank_agreement(rows)
        b = names.index("bits")
        out[fam.name] = dict(rows=rows, names=names, rho=rho, note=fam.note,
                             with_bits={m: float(rho[b, j]) for j, m in enumerate(names)
                                        if m != "bits"})
    return out


def groups(res: dict, agree: float = 0.9) -> list[list[str]]:
    """Groups of next-state measures that rank the items alike in every family where both
    are defined and vary: connected components of the pairs that `compare_all.pair_summary`
    lists under `always` (rank correlation at least `agree` in every shared family, at
    least two families). The input bits are not grouped."""
    always = ca.pair_summary(res, agree)["always"]
    parent = {m: m for m in STATE}

    def find(m):
        while parent[m] != m:
            m = parent[m]
        return m
    for a, b in always:
        if a in parent and b in parent:
            parent[find(a)] = find(b)
    comp: dict[str, list[str]] = {}
    for m in STATE:
        comp.setdefault(find(m), []).append(m)
    return sorted((g for g in comp.values() if len(g) > 1), key=len, reverse=True)


def tracks_input(res: dict) -> dict:
    """For each next-state measure, its rank correlation with the input bits in every
    family where it varies: {measure: {family: rho}}."""
    out: dict[str, dict[str, float]] = {m: {} for m in STATE}
    for fam, r in res.items():
        for m, v in r["with_bits"].items():
            out[m][fam] = v
    return out


# -- the limit of a small time step --------------------------------------------------------

SCALED = ("own", "total", "leak", "frac", "te_in", "sv_in", "te_out", "sv_out", "ee", "mcw")


def dt_scaling(body, dts, coords=None, k: int = EE_WINDOW) -> dict:
    """The measures of `state_measures` at each time step in `dts` (decreasing).

    Returns `values[measure]`, of shape (len(dts), len(coords)), and `slope[measure]`, of
    shape (len(coords),): the change of the measure per doubling of the sampling rate
    between the last two steps, (v_last - v_prev) / log2(dt_prev / dt_last). A measure that
    grows like c log2(1/dt) has slope c; a finite limit has slope near 0. `ratio[measure]`
    is v_last / v_prev scaled to one halving of dt: 1/2 for a measure proportional to dt,
    whose rate per second is then finite."""
    coords = list(range(body.A.shape[0])) if coords is None else list(coords)
    vals = {m: [] for m in SCALED}
    for dt in dts:
        m = state_measures(body, 1.0 / dt, coords, k)
        for name in SCALED:
            vals[name].append(m[name])
    vals = {m: np.array(v) for m, v in vals.items()}
    halvings = np.log2(dts[-2] / dts[-1])
    slope = {m: (v[-1] - v[-2]) / halvings for m, v in vals.items()}
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = {m: (v[-1] / v[-2]) ** (1.0 / halvings) for m, v in vals.items()}
    rate = {m: v[-1] / dts[-1] for m, v in vals.items()}
    return dict(dts=np.array(dts), coords=coords, values=vals, slope=slope, ratio=ratio,
                rate=rate)


def mcw_gap(body_a, body_b, dts) -> np.ndarray:
    """I(z'; z) of body_a minus that of body_b at each time step.

    For two mechanical bodies with the same number n of coordinates, each with noise on
    every velocity, det(Q_d) tends to det(N)^2 dt^(4n) / 12^n, where N is the velocity
    block of the noise intensity G G^T. The powers of dt cancel in the gap, which tends to
    [1/2 log2 det(P_a) - log2 det(N_a)] - [1/2 log2 det(P_b) - log2 det(N_b)]
    (`mcw_gap_limit`). With different numbers of coordinates the gap diverges."""
    return np.array([predictability(body_a, dt)["formula"] - predictability(body_b, dt)["formula"]
                     for dt in dts])


def mcw_gap_limit(body_a, body_b) -> float:
    """The limit of `mcw_gap` as dt goes to zero, for two `LinearBody` with equally many
    coordinates and noise on every velocity."""
    def finite(b):
        n = b.n
        ld = lambda M: np.linalg.slogdet(M)[1] / L.LOG2
        return 0.5 * ld(sampled(b, 1.0).P) - ld(b.GG[n:, n:])
    return float(finite(body_a) - finite(body_b))


# -- identities ----------------------------------------------------------------------------

def closest_pairs(res: dict, n: int = 6) -> list[tuple[str, str, float, int]]:
    """The pairs of next-state measures with the highest worst-case rank correlation:
    (a, b, lowest correlation over the families where both vary, number of such families),
    for pairs that share at least two families, best first."""
    pairs = ca.pair_summary(res)["pairs"]
    rows = [(a, b, min(v.values()), len(v)) for (a, b), v in pairs.items()
            if len(v) >= 2 and a in STATE and b in STATE]
    return sorted(rows, key=lambda r: -r[2])[:n]


def identities(res: dict) -> dict:
    """Numbers behind the identities of the note.

    - chain:      largest |total - own - leak| over every row (chain rule, exact);
    - leak_sv:    largest |leak_i - T(rest -> i)| on the SEA 1000 leg and the gull, where T
                  is Sinha and Vaidya's transfer from all other coordinates at once (exact);
    - two_state:  on the rigid leg (two states), the largest of |te_in - leak| and
                  |sv_in - leak| (exact for a body with two states);
    - te_minus_leak, sv_minus_leak: smallest and largest of te_in - leak and sv_in - leak
                  over every row (the sums are not the leak in general);
    - mcw_split:  largest |mcw - (sum_total - tc_state + tc_noise)| over the bodies (exact);
    - ee1_own:    largest |ee with k = 1 - own| on the SEA 1000 leg (same quantity);
    - ee_minus_own, ee_minus_total: smallest and largest over every row;
    - mcw_three:  on the SEA 1000 leg in bits, `predictability`, `linear.mc_w` and the
                  passive case of `bridges.zahedi_ay_linear`.
    """
    rows = [r for fam in res.values() for r in fam["rows"].values()]
    col = lambda m: np.array([r[m] for r in rows])
    sea, gull = make("sea", ks=1e3), make("gull_glider")
    leak_sv = 0.0
    for body, fs in ((sea, 4000.0), (gull, 100.0)):
        s = sampled(body, 1.0 / fs)
        N = s.Ad.shape[0]
        for i in range(N):
            others = [j for j in range(N) if j != i]
            leak_sv = max(leak_sv, abs(ap.information_leak(body, [i], i, fs)["leak"]
                                       - ap.sv_transfer(s.Ad, s.Qd, s.P, others, [i])))
    rigid = res["legs, rotor"]["rows"]["rigid"]
    split = 0.0
    for body, fs in ((sea, 4000.0), (gull, 100.0), (make("rigid"), 4000.0),
                     (make("vibrissa"), 4000.0)):
        p = predictability(body, 1.0 / fs)
        split = max(split, abs(p["formula"] - (p["sum_total"] - p["tc_state"] + p["tc_noise"])),
                    abs(p["formula"] - p["direct"]))
    s = sampled(sea, 1.0 / 4000.0)
    m = state_measures(sea, 4000.0, range(4))
    ee1 = max(abs(series_excess(s, i, 1) - m["own"][i]) for i in range(4))
    span = lambda v: (float(v.min()), float(v.max()))
    return dict(
        chain=float(np.max(np.abs(col("total") - col("own") - col("leak")))),
        leak_sv=float(leak_sv),
        two_state=float(max(abs(rigid["te_in"] - rigid["leak"]),
                            abs(rigid["sv_in"] - rigid["leak"]))),
        te_minus_leak=span(col("te_in") - col("leak")),
        sv_minus_leak=span(col("sv_in") - col("leak")),
        mcw_split=float(split), ee1_own=float(ee1),
        ee_minus_own=span(col("ee") - col("own")),
        ee_minus_total=span(col("ee") - col("total")),
        mcw_three=(predictability(sea, 1 / 4000.0)["formula"], L.mc_w(sea),
                   bridges.zahedi_ay_linear(sea)["MC_W"] / L.LOG2))


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True, linewidth=200)
    res = run()
    for fam, r in res.items():
        print(f"\n== {fam}: {r['note']}")
        print("item".ljust(16), " ".join(m.rjust(9) for m in ALL))
        for label, row in r["rows"].items():
            print(label.ljust(16), " ".join(f"{row[m]:9.3g}" for m in ALL))
        print("spearman", r["names"])
        print(r["rho"])
        print("with bits", {m: round(v, 2) for m, v in r["with_bits"].items()})
    print("\ngroups:", groups(res), "at 0.8:", groups(res, 0.8))
    print("closest:", closest_pairs(res, 10))
    print("identities:", identities(res))
    print("tracks:", {m: (round(min(v.values()), 2), round(max(v.values()), 2)) for m, v in tracks_input(res).items() if v})
    legs = [make("sea", ks=k) for k in (70.0, 1e5)]
    d = [1 / 4000 / 4 ** n for n in range(4)]
    print("gap sea", mcw_gap(legs[0], legs[1], d), "gap rigid", mcw_gap(legs[0], make("rigid"), d))
    for p, v in ca.pair_summary(res)["always"].items():
        print("  ", p, {f: round(x, 2) for f, x in v.items()})
    v = make("vibrissa")
    print("gaps", stationarity_gap(v.discretize(1 / 4000)), stationarity_gap(sampled(v, 1 / 4000)))
    for name, body, fs, nmax in (("SEA 1000", make("sea", ks=1e3), 4000.0, 6),
                                 ("gull", make("gull_glider"), 100.0, 4)):
        sc = dt_scaling(body, [1 / fs / 4 ** n for n in range(0, nmax)])
        print(f"\n{name}: slope per doubling of the rate, then ratio per halving of dt")
        for m in SCALED:
            print(m.ljust(8), sc["slope"][m], sc["ratio"][m], sc["rate"][m], sc["values"][m][-2] / sc["dts"][-2])
