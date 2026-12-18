"""Every approach in one table, on every linear benchmark (threads T12 and T13).

`bench.compare` ranks nine measures on three families (leg designs, nodes of the Hauser
network, coordinates along the vibrissa). The approaches studied after it were each computed
in a separate note. This module puts them in the same table and adds three families from the
fluid tier: parts of the gliding gull, wing configurations of the gull, and the foil at
different stream speeds.

Added measures (about the environment input of the family unless stated):
- design: the finite part of the bits when the noise goes to zero, the term that Geiger and
          Kubin's noise-free loss leaves out (`approaches.high_snr_split`);
- sv:     Sinha and Vaidya's one-step information transfer from the input to the part;
- ib:     the bits about the input that a one-bit message made from the part's record can
          carry (the information bottleneck curve at rate 1);
- need:   the message rate needed to pass on 90% of the bits the part holds;
- last:   the bits the part adds when every other part of the family is already known,
          I(W; X_i | X_rest) (families whose items are parts of one body);
- shap:   the part's Shapley share of the bits the parts hold together (same families, up
          to `SHAPLEY_MAX` parts);
- fte:    the one-step Fisher information of the part's own thermal motion about a property
          of the body (Prokopenko and colleagues' setting; families with a property).

A measure that a family cannot define is NaN there, and `compare.rank_agreement` leaves it
out. Empowerment and Zahedi and Ay's MC_W need a mechanical body (`LinearBody`); they are
NaN on the state-space bodies of the fluid tier.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from . import approaches as ap
from . import compare as cmp
from . import linear as L
from . import make
from . import relevance as rel

ADDED = ("design", "sv", "ib", "need", "last", "shap", "fte")
MEASURES = cmp.MEASURES + ADDED

# Measures that take a body's own thermal motion or an actuator, and so need H, D, K.
_MECHANICAL = ("emp", "mcw")


def fluid_families() -> list[cmp.Family]:
    """Three families from the fluid tier.

    The gull's phugoid and short-period motions lie between about 0.1 and 6 Hz, so it is
    sampled at 100 Hz over 4 s with gusts up to 2 Hz. The foil's plunge and pitch springs are
    at 1.6 and 4 Hz; it is sampled at 200 Hz over 2 s with gusts up to 5 Hz."""
    g = make("gull_glider")
    gull_parts = [(name, g, name) for name in ("speed", "angle_of_attack", "pitch_rate", "pitch")]
    wrists = []
    for w in (100.0, 110.0, 120.0, 126.0, 135.0, 145.0, 155.0):
        try:
            b = make("gull_glider", wrist=w)
        except ValueError:                      # this wing shape cannot trim
            continue
        if L.is_stable(b.A):
            wrists.append((f"wrist {w:g}", b, "pitch_rate"))
    foils = [(f"U={U:g}", make("foil", U=U), "structure") for U in (2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)]
    return [
        cmp.Family("gull parts", gull_parts, "vertical_gust", 100.0, 1e-2, 1.0, 4.0, 2.0, 100,
                   note="states of one gliding gull; input = vertical gust"),
        cmp.Family("gull wings", wrists, "vertical_gust", 100.0, 1e-2, 1.0, 4.0, 2.0, 100,
                   note="wrist angles of the gull; part = pitch rate; input = vertical gust"),
        cmp.Family("foil", foils, "gust", 200.0, 1e-2, 1.0, 2.0, 5.0, 100,
                   fisher=None,
                   note="stream speeds below flutter; part = plunge and pitch; input = gust"),
    ]


def families() -> list[cmp.Family]:
    return cmp.families() + fluid_families()


SHAPLEY_MAX = 8        # exact Shapley values need 2^P subsets; larger families get NaN


def _gram(fam: cmp.Family, body, part) -> np.ndarray:
    """The Gram matrix sigma_a^2 Z^T Z of the part's whitened response to the input profile.
    Its 1/2 log2 det(I + .) is `profile_bits`; its eigenvalues are the mode signal-to-noise
    ratios of `relevance.mode_snr`; its 1/2 log2 det is the design term of
    `approaches.high_snr_split`."""
    C, s, n_t, k, Y = ap._setup(body, part, fam.channel, fam.t_window, fam.fs, fam.band_hz)
    Z = L.Filter.build(s, C, n_t, fam.eps).whiten(Y)
    return fam.sigma_a ** 2 * (Z.T @ Z)


def _same_body(fam: cmp.Family) -> bool:
    return len({id(body) for _, body, _ in fam.items}) == 1


def _base(fam: cmp.Family, label, body, part) -> dict:
    """The nine measures of `bench.compare` for one item, NaN where the body cannot define
    one."""
    one = cmp.Family(fam.name, [(label, body, part)], fam.channel, fam.fs, fam.q, fam.sigma_a,
                     fam.t_window, fam.band_hz, fam.horizon, fam.eps, fam.fisher, fam.note)
    if isinstance(body, L.LinearBody):
        return cmp.evaluate(one)[label]
    kw = dict(fs=fam.fs)
    r = {m: np.nan for m in cmp.MEASURES}
    r["bits"] = L.profile_bits(body, part, fam.channel, t_window=fam.t_window, fs=fam.fs,
                               band_hz=fam.band_hz, sigma_a=fam.sigma_a, eps=fam.eps)
    r["di"] = L.di_rate(body, part, fam.channel, fam.q, eps=fam.eps, **kw)
    r["te1"] = L.one_step_te(body, part, fam.channel, fam.q, eps=fam.eps, **kw)
    m = L.memory_capacity(body, part, fam.channel, fam.q, **kw)
    r["mc"], r["snap"] = m["mc"], m["nats"] / np.log(2)
    r["cap"] = L.empowerment(body, fam.channel, part, horizon=fam.horizon,
                             power=fam.horizon * fam.q, eps=fam.eps, **kw)
    return r


def evaluate(fam: cmp.Family) -> dict:
    """All measures for every item of a family: {label: {measure: value}}."""
    rows = {}
    kw = dict(t_window=fam.t_window, fs=fam.fs, band_hz=fam.band_hz)
    for label, body, part in fam.items:
        r = _base(fam, label, body, part)
        gram = _gram(fam, body, part)
        s = np.clip(np.linalg.eigvalsh(gram)[::-1], 0.0, None)
        r["design"] = float(0.5 * np.linalg.slogdet(gram)[1] / L.LOG2)
        r["sv"] = float(ap.sv_input_transfer(body, part, fam.channel, fam.q, n=1, fs=fam.fs)[0])
        r["ib"] = float(rel.gaussian_bottleneck(s, [1.0])[0])
        r["need"] = rel.rate_for_fraction(s, 0.9)
        r["last"] = r["shap"] = r["fte"] = np.nan
        if fam.fisher is not None and body.build is not None and fam.fisher[0] in body.params:
            r["fte"] = ap.one_step_fisher(body, fam.fisher[0], fam.fs, part)
        rows[label] = r
    if _same_body(fam):
        body = fam.items[0][1]
        sel = [body.part(p) if isinstance(p, str) else np.atleast_2d(p) for _, _, p in fam.items]
        P = len(sel)
        nu = ap.coordinate_game(body, sel, channel=fam.channel, sigma_a=fam.sigma_a,
                                eps=fam.eps, **kw)
        everyone = tuple(range(P))
        shap = ap.shapley_values(nu, P) if P <= SHAPLEY_MAX else np.full(P, np.nan)
        for i, (label, _, _) in enumerate(fam.items):
            rows[label]["last"] = nu(everyone) - nu(tuple(j for j in everyone if j != i))
            rows[label]["shap"] = float(shap[i])
    return rows


def direct_step_bits(body, part, channel: str, q: float, fs: float, eps: float = 1e-9) -> float:
    """The bits one sample of a white input (variance q) would put into a scalar part in
    one step if the whole present state were known: 1/2 log2(1 + q (C B_d)^2 / (C Q_d C^T
    + eps)). The one-step transfer entropy conditions on the part's own past only, so it is
    smaller by whatever the unobserved states hide."""
    C = body.part(part) if isinstance(part, str) else np.atleast_2d(part)
    s = body.discretize(1.0 / fs, channel)
    g = q * (C @ s.Bd).item() ** 2 / ((C @ s.Qd @ C.T).item() + eps)
    return float(0.5 * np.log2(1.0 + g))


VARIES = 1e-2          # a measure must vary by 1% of its largest value to be ranked


def rank_agreement(rows: dict) -> tuple[list[str], np.ndarray]:
    """Spearman correlations between the measures that vary across the items of a family.
    A measure that has saturated (it changes by less than `VARIES` of its largest value) is
    left out, since its ranking would rest on rounding."""
    vals = {m: np.array([r[m] for r in rows.values()]) for m in MEASURES}
    names = [m for m in MEASURES if np.all(np.isfinite(vals[m]))
             and np.ptp(vals[m]) > VARIES * max(1e-300, np.abs(vals[m]).max())]
    X = np.column_stack([vals[m] for m in names])
    if X.shape[0] < 3 or len(names) < 2:
        return names, np.zeros((len(names), len(names)))
    return names, np.atleast_2d(spearmanr(X).correlation)


def run() -> dict:
    out = {}
    for fam in families():
        rows = evaluate(fam)
        names, rho = rank_agreement(rows)
        out[fam.name] = dict(rows=rows, names=names, rho=rho, note=fam.note)
    return out


STATE_MEASURES = ("bits", "own", "leak", "total")


def next_state_rows(fam: cmp.Family) -> dict | None:
    """Measures about the part's own next value, for families whose parts are single state
    coordinates (None otherwise). One step of the stationary thermal motion, no input.

    - own:   I(z_i'; z_i), what the coordinate's present says about its next value;
    - leak:  I(z_i'; rest | z_i), what only the other coordinates add (the resolution-free
             part of Lozano-Duran and Arranz's information leak);
    - total: I(z_i'; z), their sum;
    - bits:  the window bits about the family's input, for comparison."""
    rows = {}
    for label, body, part in fam.items:
        C = body.part(part) if isinstance(part, str) else np.atleast_2d(part)
        if C.shape[0] != 1 or np.count_nonzero(C) != 1:
            return None
        i = int(np.flatnonzero(C[0])[0])
        s = body.discretize(1.0 / fam.fs)
        lk = ap.information_leak(body, [i], i, fam.fs)
        rows[label] = dict(
            bits=L.profile_bits(body, part, fam.channel, t_window=fam.t_window, fs=fam.fs,
                                band_hz=fam.band_hz, sigma_a=fam.sigma_a, eps=fam.eps),
            own=ap.one_step_cmi(s.Ad, s.Qd, s.P, [i], [i], []), leak=lk["leak"],
            total=lk["total"])
    return rows


def next_state_agreement() -> dict:
    """Spearman correlation of the window bits about the input with each next-state measure,
    per family where the parts are single coordinates."""
    out = {}
    for fam in families():
        rows = next_state_rows(fam)
        if rows is None:
            continue
        X = np.array([[r[m] for m in STATE_MEASURES] for r in rows.values()])
        rho = np.atleast_2d(spearmanr(X).correlation)
        out[fam.name] = dict(rows=rows, **{m: float(rho[0, j])
                                           for j, m in enumerate(STATE_MEASURES) if j})
    return out


def pair_summary(res: dict, agree: float = 0.9, reverse: float = -0.5) -> dict:
    """For every pair of measures: the families where both vary, and their rank correlation
    in each. `always` lists pairs that agree (correlation at least `agree`) in every family
    where both are defined, with at least two such families. `reversing` lists pairs with a
    correlation at or below `reverse` in at least one family."""
    pairs: dict[tuple[str, str], dict[str, float]] = {}
    for fam, r in res.items():
        names, rho = r["names"], r["rho"]
        for i, a in enumerate(names):
            for j in range(i + 1, len(names)):
                pairs.setdefault((a, names[j]), {})[fam] = float(rho[i, j])
    always = {p: v for p, v in pairs.items() if len(v) >= 2 and min(v.values()) >= agree}
    reversing = {p: v for p, v in pairs.items() if min(v.values()) <= reverse}
    return dict(pairs=pairs, always=always, reversing=reversing)


def clusters(res: dict, agree: float = 0.9) -> list[list[str]]:
    """Groups of measures that rank the items alike in every family where they are defined
    together: connected components of the `always` pairs of `pair_summary`."""
    always = pair_summary(res, agree)["always"]
    parent = {m: m for m in MEASURES}

    def find(m):
        while parent[m] != m:
            m = parent[m]
        return m
    for a, b in always:
        parent[find(a)] = find(b)
    groups: dict[str, list[str]] = {}
    for m in MEASURES:
        groups.setdefault(find(m), []).append(m)
    return sorted((g for g in groups.values() if len(g) > 1), key=len, reverse=True)


if __name__ == "__main__":
    np.set_printoptions(precision=2, suppress=True, linewidth=200)
    res = run()
    for fam, r in res.items():
        print(f"\n== {fam}: {r['note']}")
        print("item".ljust(16), " ".join(m.rjust(9) for m in MEASURES))
        for label, row in r["rows"].items():
            print(label.ljust(16), " ".join(f"{row[m]:9.3g}" for m in MEASURES))
        print("spearman", r["names"])
        print(r["rho"])
    ps = pair_summary(res)
    print("\nagree in every family:")
    for p, v in ps["always"].items():
        print("  ", p, {k: round(x, 2) for k, x in v.items()})
    print("\nreverse somewhere:")
    for p, v in ps["reversing"].items():
        print("  ", p, {k: round(x, 2) for k, x in v.items()})
    print("\nclusters:", clusters(res))
