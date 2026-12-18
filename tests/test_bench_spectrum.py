"""Thread T13: which measures are functions of one spectrum, and what follows for rankings."""
import numpy as np
import pytest
from scipy.optimize import minimize

from mibook import bench
from mibook.bench import approaches as ap
from mibook.bench import compare, linear as L, relevance as rv, spectrum as sp

LN2 = np.log(2.0)


@pytest.fixture(scope="module")
def fams():
    return {f.name: f for f in compare.families()}


@pytest.fixture(scope="module")
def reports(fams):
    return {name: sp.family_report(f) for name, f in fams.items()}


@pytest.fixture(scope="module")
def sea():
    return bench.make("sea", ks=1e3)


def _random_Z(seed=0, n=30, k=6):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, k)) * rng.uniform(0.05, 1.5, k)


# -- class (a): closed forms against direct covariance computations -----------------------

def test_spectrum_reproduces_profile_bits(fams, sea):
    f = fams["legs"]
    s = sp.spectrum(sea, "rotor", f.channel, **sp.family_kwargs(f))
    bits = L.profile_bits(sea, "rotor", f.channel, t_window=f.t_window, fs=f.fs,
                          band_hz=f.band_hz, sigma_a=f.sigma_a, eps=f.eps)
    assert s.size == 17 and abs(rv.held_bits(s) - bits) < 1e-9
    Z = sp.whitened_response(sea, "rotor", f.channel, t_window=f.t_window, fs=f.fs,
                             band_hz=f.band_hz, eps=f.eps)
    assert np.allclose(np.linalg.eigvalsh(f.sigma_a ** 2 * Z.T @ Z)[::-1], s, rtol=1e-10)


def test_closed_forms_match_direct_computation():
    sigma_a = 0.7
    Z = _random_Z()
    s = np.linalg.eigvalsh(sigma_a ** 2 * Z.T @ Z)[::-1]
    m, d = sp.measures_from_spectrum(s, sigma_a), sp.direct_measures(Z, sigma_a)
    assert abs(m["bits"] - d["bits"]) < 1e-10
    assert abs(m["mmse"] - d["mmse"]) < 1e-10
    assert abs(m["mc"] - d["mc"]) < 1e-10
    assert m["van_trees"] == m["mmse"]
    # Fisher matrix about w is Z^T Z: eigenvalues s / sigma_a^2, trace as reported
    assert np.allclose(np.linalg.eigvalsh(d["fisher"])[::-1], s / sigma_a ** 2)
    assert abs(m["fisher_trace"] - np.trace(d["fisher"])) < 1e-10


def test_three_identities():
    """mc = k - mmse / sigma_a^2 = d(nats held) / d ln(sigma_a) = variance of the density."""
    sigma_a = 0.7
    Z = _random_Z(1)
    s = np.linalg.eigvalsh(sigma_a ** 2 * Z.T @ Z)[::-1]
    m = sp.measures_from_spectrum(s, sigma_a)
    assert abs(m["mc"] - (m["k"] - m["mmse"] / sigma_a ** 2)) < 1e-12
    h = 1e-5
    slope = (sp.bits_at_scale(s, np.exp(h)) - sp.bits_at_scale(s, np.exp(-h))) / (2 * h) * LN2
    assert abs(slope - m["mc"]) < 1e-8
    # the I-MMSE relation of Guo, Shamai and Verdu: d nats / d snr = 1/2 * (error of the
    # best estimate of the noise-free record Z w), at snr = 1
    signal_mmse = np.trace(Z @ np.linalg.inv(Z.T @ Z + np.eye(6) / sigma_a ** 2) @ Z.T)
    dsnr = (sp.bits_at_scale(s, np.sqrt(1 + h)) - sp.bits_at_scale(s, np.sqrt(1 - h))) / (2 * h) * LN2
    assert abs(dsnr - 0.5 * signal_mmse) < 1e-8
    assert abs(signal_mmse - m["mc"]) < 1e-10


def test_information_density_mean_and_variance():
    s = np.array([6.0, 1.5, 0.3, 0.02])
    i = sp.information_density_samples(s, 400_000, np.random.default_rng(0))
    m = sp.measures_from_spectrum(s)
    assert abs(i.mean() - m["bits"] * LN2) < 0.01
    assert abs(i.var() - m["density_var"]) < 0.02


def test_waterfill_against_direct_optimization():
    g = np.array([3.0, 1.0, 0.4, 0.05, 0.0])
    for power in (0.2, 1.0, 5.0, 40.0):
        bits, p = sp.waterfill(g, power)
        assert abs(p.sum() - power) < 1e-12 and np.all(p >= 0) and p[-1] == 0
        f = lambda x: -0.5 * np.sum(np.log2(1.0 + x * g))
        res = minimize(f, np.full(5, power / 5), bounds=[(0, None)] * 5, method="SLSQP",
                       constraints=dict(type="eq", fun=lambda x: x.sum() - power),
                       options=dict(ftol=1e-14, maxiter=500))
        assert abs(-res.fun - bits) < 1e-6 and -res.fun <= bits + 1e-9
    # equal power on every mode is one admissible input law, so capacity >= bits held
    s = np.array([20.0, 2.0, 0.1])
    assert sp.measures_from_spectrum(s, 2.0)["capacity"] >= rv.held_bits(s)


def test_waterfill_reproduces_empowerment(fams, sea):
    """`linear.empowerment` is the same water-filling on the gains of a different record:
    the part read once, at the horizon, from a known start."""
    f = fams["legs"]
    C = sea.part("rotor")
    s = sea.discretize(1.0 / f.fs, "force")
    cols, M, Pn = [], s.Bd, np.zeros_like(s.Qd)
    for _ in range(f.horizon):
        cols.append(C @ M)
        M = s.Ad @ M
        Pn = s.Ad @ Pn @ s.Ad.T + s.Qd
    G = np.hstack(cols[::-1])
    N = C @ Pn @ C.T + f.eps ** 2 * np.eye(1)
    gains = np.linalg.svd(np.linalg.inv(np.linalg.cholesky(N)) @ G, compute_uv=False) ** 2
    power = f.horizon * f.q
    ref = L.empowerment(sea, "force", "rotor", horizon=f.horizon, power=power, fs=f.fs, eps=f.eps)
    assert abs(sp.waterfill(gains, power)[0] - ref) < 1e-9 * max(1.0, ref)


def test_bottleneck_and_distortion_curves_end_at_spectrum_measures():
    s = np.array([20.0, 3.0, 0.4, 0.01])
    m = sp.measures_from_spectrum(s, 2.0)
    assert abs(rv.gaussian_bottleneck(s, [400.0])[0] - m["bits"]) < 1e-9
    assert abs(rv.distortion_rate(s, [400.0], 2.0)[0] - m["mmse"]) < 1e-9


# -- class (b): the same functions on other records ---------------------------------------

def test_white_input_record_and_directed_information(fams, sea):
    f = fams["legs"]
    s400 = sp.white_spectrum(sea, "rotor", f.channel, f.q, 400, f.fs, f.eps)
    s200 = sp.white_spectrum(sea, "rotor", f.channel, f.q, 200, f.fs, f.eps)
    ref = L.white_input_bits(sea, "rotor", f.channel, f.q, 400, f.fs, f.eps)
    assert abs(rv.held_bits(s400) - ref) < 1e-8
    assert abs(ref - 36.656) < 2e-3
    di = L.di_rate(sea, "rotor", f.channel, f.q, fs=f.fs, eps=f.eps)
    assert abs((rv.held_bits(s400) - rv.held_bits(s200)) / 200 - di) < 1e-9
    assert abs(di - 0.09335) < 1e-5


def test_one_step_transfer_entropy_is_not_the_window_quantity(fams, sea):
    f = fams["legs"]
    di = L.di_rate(sea, "rotor", f.channel, f.q, fs=f.fs, eps=f.eps)
    te = L.one_step_te(sea, "rotor", f.channel, f.q, fs=f.fs, eps=f.eps)
    assert te < 1e-4 * di and abs(te - 9.16e-7) < 1e-8
    di_w = L.di_rate(sea, "whole", f.channel, f.q, fs=f.fs, eps=f.eps)
    te_w = L.one_step_te(sea, "whole", f.channel, f.q, fs=f.fs, eps=f.eps)
    assert abs(di_w - te_w) < 1e-8 and abs(di_w - 2.2242) < 1e-4


def test_snapshot_record_memory_capacity(fams, sea):
    """linear.memory_capacity is sum s/(1+s) on the spectrum of one snapshot. Check it as a
    sum over lags of squared correlations between the snapshot and the past inputs."""
    f = fams["legs"]
    lam = sp.snapshot_spectrum(sea, "rotor", f.channel, f.q, f.fs)
    mc = L.memory_capacity(sea, "rotor", f.channel, f.q, f.fs)["mc"]
    assert lam.size == 1 and abs(sp.measures_from_spectrum(lam)["mc"] - mc) < 1e-12
    s = sea.discretize(1.0 / f.fs, f.channel)
    C = sea.part("rotor")
    v, M, sig = float((C @ s.P @ C.T)[0, 0]), s.Bd, 0.0
    for _ in range(60_000):
        sig += f.q * float((C @ M)[0, 0]) ** 2
        M = s.Ad @ M
    assert abs(sig / (v + sig) - mc) < 1e-6
    assert abs(mc - 0.7550) < 1e-4 and abs(lam[0] - 3.0813) < 1e-3
    # the windowed record of the same part has 17 modes and a different capacity
    sw = sp.spectrum(sea, "rotor", f.channel, **sp.family_kwargs(f))
    assert abs(sp.measures_from_spectrum(sw)["mc"] - 12.878) < 1e-3


# -- Geiger and Kubin -----------------------------------------------------------------------

def test_geiger_kubin_rank_and_design_term(fams, sea):
    f = fams["legs"]
    s = sp.spectrum(sea, "rotor", f.channel, **sp.family_kwargs(f))
    m = sp.measures_from_spectrum(s, f.sigma_a)
    gk = ap.geiger_kubin_loss(sea, "rotor", f.channel, f.t_window, f.fs, f.band_hz)
    assert m["rank"] == gk["rank"] == 17 and m["gk_relative_loss"] == gk["relative_loss"] == 0.0
    split = ap.high_snr_split(sea, "rotor", f.channel, f.t_window, f.fs, f.band_hz,
                              f.sigma_a, f.eps)
    assert abs(m["design_bits"] - split["design_bits"]) < 1e-8
    assert abs(m["design_bits"] - 15.112) < 1e-3
    # the singular values of the noise-free map are not the spectrum: their spread differs
    assert abs(gk["condition"] - 41.28) < 0.01
    assert abs(np.sqrt(s[0] / s[-1]) - 2.670) < 1e-3


def test_zero_modes_give_the_relative_loss():
    rng = np.random.default_rng(2)
    Z = rng.standard_normal((12, 5))
    Z[:, 4] = Z[:, 0] - 2.0 * Z[:, 1]              # rank 4
    Z[:, 3] = Z[:, 2]                              # rank 3
    s = np.clip(np.linalg.eigvalsh(Z.T @ Z)[::-1], 0, None)
    m = sp.measures_from_spectrum(s, zero=1e-10 * s[0])
    assert m["rank"] == 3 == np.linalg.matrix_rank(Z) and abs(m["gk_relative_loss"] - 0.4) < 1e-15


# -- class (c): counterexamples -------------------------------------------------------------

def test_rotating_the_readout_keeps_the_spectrum_and_changes_the_credit(fams, sea):
    f = fams["legs"]
    rows = np.vstack([sea.part("foot"), sea.part("rotor")])
    r = sp.credit_under_rotation(sea, rows, np.pi / 4, **sp.family_kwargs(f))
    a, b = r["before"], r["after"]
    assert np.allclose(a["spectrum"], b["spectrum"], rtol=1e-9)
    assert abs(a["total"] - b["total"]) < 1e-9 and abs(a["total"] - 37.695) < 1e-3
    assert np.allclose(a["alone"], [34.175, 18.628], atol=1e-3)
    assert np.allclose(b["alone"], [17.473, 20.138], atol=1e-3)
    assert np.allclose(a["shapley"], [26.621, 11.073], atol=1e-3)
    assert np.allclose(b["shapley"], [17.515, 20.180], atol=1e-3)
    assert abs(a["synergy"] - 3.519) < 1e-3 and abs(b["synergy"] - 17.557) < 1e-3
    assert abs(a["redundant"] - 18.628) < 1e-3 and abs(b["redundant"] - 17.473) < 1e-3


def test_property_fisher_is_not_a_function_of_the_spectrum():
    """One body and one part: one spectrum. Two properties: two Fisher informations."""
    p = bench.make("pendulum")
    F = sp.property_fisher_pair(p, ["k", "b"], "angle", n_t=341, fs=4000.0, eps=1e-4,
                                rel_step=1e-2)
    assert abs(F["k"] - 6.31) < 0.02 and abs(F["b"] - 0.390) < 0.003
    assert F["k"] > 10 * F["b"]


# -- dominance ------------------------------------------------------------------------------

def test_dominance_orders_every_monotone_measure():
    rng = np.random.default_rng(5)
    R = [0.5, 2.0, 8.0]
    for _ in range(200):
        k = rng.integers(2, 8)
        b = np.sort(rng.lognormal(0, 2, k))[::-1]
        a = np.sort(b * (1 + rng.exponential(0.5, k) * (rng.random(k) < 0.6)))[::-1]
        assert sp.dominates(a, b) and sp.relation(a, b) in ("A", "equal")
        ma, mb = sp.measures_from_spectrum(a, 1.3), sp.measures_from_spectrum(b, 1.3)
        for name, sign in sp.MONOTONE.items():
            assert sign * ma[name] >= sign * mb[name] - 1e-9 * abs(mb[name])
        assert np.all(rv.gaussian_bottleneck(a, R) >= rv.gaussian_bottleneck(b, R) - 1e-9)
        assert np.all(rv.distortion_rate(a, R) <= rv.distortion_rate(b, R) + 1e-9)


def test_crossing_spectra_can_reverse_bits_and_capacity():
    """One strong mode against several moderate ones, by hand."""
    a, b = np.array([255.0, 0.0, 0.0, 0.0]), np.array([3.0, 3.0, 3.0, 3.0])
    assert sp.relation(a, b) == "cross"
    ma, mb = sp.measures_from_spectrum(a), sp.measures_from_spectrum(b)
    assert abs(ma["bits"] - 4.0) < 1e-12 and abs(mb["bits"] - 4.0) < 1e-12
    assert abs(ma["mc"] - 255 / 256) < 1e-12 and abs(mb["mc"] - 3.0) < 1e-12
    assert not sp.dominates(a, b) and not sp.dominates(b, a)
    assert sp.dominates([2.0, 1.0], [1.0]) and not sp.dominates([1.0], [2.0, 1.0])


def test_family_pair_counts(reports):
    got = {n: (r["n_pairs"], r["n_ordered"], r["n_cross"]) for n, r in reports.items()}
    assert got == dict(legs=(21, 21, 0), network=(378, 258, 120), vibrissa=(21, 11, 10))


def test_every_reversal_is_at_a_crossing_pair(reports):
    for r in reports.values():
        assert r["violations"] == [] and r["reversals_at_ordered"] == 0
        for pairs in r["reversals"].values():
            assert all(r["relation"][p] == "cross" for p in pairs)
    assert all(len(v) == 0 for v in reports["legs"]["reversals"].values())


def test_reversals_between_bits_and_memory_capacity(reports):
    net = reports["network"]
    assert net["reversals"][("bits", "mc")] == [("node4", "node5")]
    assert net["reversals"][("bits", "mmse")] == [("node4", "node5")]
    assert net["reversals"][("mc", "mmse")] == []          # the same measure, by identity
    t4, t5 = net["table"]["node4"], net["table"]["node5"]
    assert abs(t4["bits"] - 10.505) < 1e-3 and abs(t5["bits"] - 10.733) < 1e-3
    assert abs(t4["mc"] - 12.132) < 1e-3 and abs(t5["mc"] - 12.104) < 1e-3
    assert abs(net["spectra"]["node4"][0] - 0.542) < 1e-3
    assert abs(net["spectra"]["node5"][0] - 0.779) < 1e-3
    assert abs(t4["n_eff"] - 38.5) < 0.1 and abs(t5["n_eff"] - 34.3) < 0.1
    assert reports["vibrissa"]["reversals"][("bits", "mc")] == []
    counts = {k: len(v) for k, v in net["reversals"].items()}
    assert counts[("bits", "capacity")] == 14 and counts[("mc", "capacity")] == 15
    assert counts[("bits", "fisher_trace")] == 3 and counts[("bits", "design_bits")] == 7
    v = {k: len(x) for k, x in reports["vibrissa"]["reversals"].items()}
    assert sum(v.values()) == 5 and all(n == 0 or "design_bits" in k for k, n in v.items())


def test_bits_against_capacity_on_the_network(reports):
    t = reports["network"]["table"]
    assert abs(t["node4"]["bits"] - 10.505) < 1e-3 and abs(t["node14"]["bits"] - 8.760) < 1e-3
    assert abs(t["node4"]["capacity"] - 10.922) < 1e-3
    assert abs(t["node14"]["capacity"] - 11.033) < 1e-3
    assert reports["network"]["relation"][("node4", "node14")] == "cross"


def test_leg_table(reports):
    t = reports["legs"]["table"]
    pin = {"rigid": (37.69, 16.21, 0.046, 37.69, 17.0), "SEA 70": (2.27, 2.66, 0.843, 3.75, 8.9),
           "SEA 200": (5.59, 5.72, 0.663, 6.88, 11.4), "SEA 1000": (18.63, 12.88, 0.242, 18.74, 15.5),
           "SEA 3000": (29.04, 15.31, 0.100, 29.05, 16.6)}
    for lab, (bits, mc, frac, cap, neff) in pin.items():
        r = t[lab]
        assert abs(r["bits"] - bits) < 6e-3 and abs(r["mc"] - mc) < 6e-3
        assert abs(r["mmse_fraction"] - frac) < 6e-4 and abs(r["capacity"] - cap) < 6e-3
        assert abs(r["n_eff"] - neff) < 0.06
        assert abs(r["mc"] - 17 * (1 - r["mmse_fraction"])) < 1e-9


def test_weak_modes_make_every_measure_a_multiple_of_the_trace(reports):
    """On the whisker every mode is weak, so mc is close to 2 ln 2 times the bits."""
    for r in reports["vibrissa"]["table"].values():
        assert r["strong"] == 0 and abs(2 * LN2 * r["bits"] / r["mc"] - 1) < 0.024
    assert max(s[0] for s in reports["vibrissa"]["spectra"].values()) < 0.06


def test_two_number_summary(reports):
    """(bits, effective number of modes) predicts memory capacity to a few percent; bits
    with all k modes assumed equal does worse."""
    worst2 = {n: sp.two_number_fit(r)["worst"] for n, r in reports.items()}
    worst1 = {n: max(abs(sp.two_number_prediction(row["bits"], row["k"])["mc"] / row["mc"] - 1)
                     for row in r["table"].values()) for n, r in reports.items()}
    assert worst2["legs"] < 0.025 and worst2["network"] < 0.013 and worst2["vibrissa"] < 1e-4
    assert 0.08 < worst1["legs"] < 0.09 and 0.08 < worst1["network"] < 0.083
    assert 0.009 < worst1["vibrissa"] < 0.011
    assert all(worst2[n] < worst1[n] for n in worst2)


def test_legs_are_ordered_by_stiffness_and_have_no_zero_modes(reports):
    r = reports["legs"]
    order = ["SEA 70", "SEA 200", "SEA 1000", "SEA 3000", "SEA 10000", "SEA 100000", "rigid"]
    for i, soft in enumerate(order):
        for stiff in order[i + 1:]:
            assert sp.dominates(r["spectra"][stiff], r["spectra"][soft])
            assert not sp.dominates(r["spectra"][soft], r["spectra"][stiff])
    assert all(row["rank"] == 17 and row["gk_relative_loss"] == 0.0 for row in r["table"].values())


def test_network_crossing_point(reports):
    s4, s5 = reports["network"]["spectra"]["node4"], reports["network"]["spectra"]["node5"]
    first = int(np.argmax(s4 > s5)) + 1            # first mode where node 4 is the stronger
    assert first == CROSS and np.all(s5[:first - 1] > s4[:first - 1])
    assert np.all(s4[first - 1:] > s5[first - 1:])
    assert s4[0] < 1 and s5[0] < 1


CROSS = 22
