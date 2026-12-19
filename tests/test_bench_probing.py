"""Pins the numbers of notes/2026-12-18-moving-to-learn.qmd (thread T17)."""
import numpy as np
import pytest
from scipy.optimize import minimize

from mibook.bench import probing as P

R = lambda x, rel=0.02: pytest.approx(x, rel=rel)


@pytest.fixture(scope="module")
def whole():
    """Probe shape and crossover of the whole body at 85 ms, for every design."""
    out = {}
    for ks in P.DESIGNS:
        b = P.leg_builder(ks)
        out[ks] = dict(shape=P.probe_shape(b), cross=P.crossover_energy(b),
                       peak=P.spectral_peak(b))
    return out


def test_probe_matrix_is_psd_and_matches_dense_fisher():
    for ks, part in ((None, "whole"), (1e3, "rotor")):
        b = P.leg_builder(ks)
        M = P.probe_matrix(b, 0.0, part)
        assert np.linalg.eigvalsh(M)[0] > -1e-9 * np.linalg.eigvalsh(M)[-1]
        F0 = P.passive_fisher(b, 0.0, part)
        u, gain = P.best_probe(M, 30.0)
        assert F0 + gain == R(P.fisher_dense(ks, part, u), 2e-3)
        rng = np.random.default_rng(0)
        v = rng.standard_normal(len(u))
        assert F0 + v @ M @ v == R(P.fisher_dense(ks, part, v), 2e-3)
        assert F0 == R(P.fisher_dense(ks, part, 0 * u), 2e-3)


def test_leading_eigenvector_beats_direct_optimization():
    """On a 10 ms window, maximize the dense F(u) over the sphere sum u^2 = E directly."""
    T, E, ks = 0.010, 50.0, None
    b = P.leg_builder(ks)
    M = P.probe_matrix(b, 0.0, "whole", T)
    u, gain = P.best_probe(M, E)
    F0 = P.passive_fisher(b, 0.0, "whole", T)
    n = len(u)
    # F is quadratic in u, so it is fixed by its values on a basis: recover it densely
    f0 = P.fisher_dense(ks, "whole", np.zeros(n), T)
    f = lambda x: P.fisher_dense(ks, "whole", x, T) - f0
    I = np.eye(n)
    d = np.array([f(I[i]) for i in range(n)])
    Md = np.diag(d)
    for i in range(0, n, 7):
        for j in range(i + 1, n, 5):
            Md[i, j] = Md[j, i] = 0.5 * (f(I[i] + I[j]) - d[i] - d[j])
    idx = np.nonzero(np.triu(Md, 1))
    assert np.allclose(Md[idx], M[idx], rtol=5e-3, atol=1e-6 * np.abs(M).max())
    assert np.allclose(d, np.diag(M), rtol=5e-3)
    obj = lambda x: -E * (x @ M @ x) / (x @ x)
    best = min(minimize(obj, np.random.default_rng(s).standard_normal(n), method="L-BFGS-B",
                        jac=lambda x: -2 * E * (M @ x - (x @ M @ x) / (x @ x) * x) / (x @ x)).fun
               for s in range(3))
    assert -best == R(gain, 1e-4)
    assert f0 + gain == R(P.fisher_dense(ks, "whole", u, T), 2e-3)
    assert f0 == R(F0, 2e-3)


def test_probe_frequency(whole):
    """The probe sits at the peak of the spectral gain, within the window's resolution."""
    expect = {None: (77.0, 77.8, 79.6), 70.0: (10.3, 13.1, 92.2), 200.0: (22.0, 22.1, 92.9),
              1e3: (46.9, 47.0, 97.9), 3e3: (67.4, 67.7, 67.7), 1e4: (76.2, 75.9, 76.7),
              1e5: (77.0, 77.6, 79.3)}
    for ks, (fp, fpeak, fg) in expect.items():
        sh = whole[ks]["shape"]
        assert sh["f_probe"] == pytest.approx(fp, abs=0.2)
        assert whole[ks]["peak"] == pytest.approx(fpeak, abs=0.15)
        assert sh["f_ground"] == pytest.approx(fg, abs=0.1)
        assert abs(sh["f_probe"] - whole[ks]["peak"]) < 3.0       # 1/T = 11.8 Hz


def test_ground_mode_rule_is_false_for_soft_springs(whole):
    """For ks <= 1000 the probe is at the lower mode, which holds little of its strain
    energy in the ground spring; for ks >= 3000 and the rigid leg it is at the ground mode."""
    for ks in (70.0, 200.0, 1e3):
        sh = whole[ks]["shape"]
        assert sh["f_ground"] == max(sh["f_modes"]) and sh["ground_share"] > 0.8
        assert abs(sh["f_probe"] - min(sh["f_modes"])) < 3.1
        assert sh["f_probe"] < 0.5 * sh["f_ground"]
    for ks in (None, 3e3, 1e4, 1e5):
        sh = whole[ks]["shape"]
        assert abs(sh["f_probe"] - sh["f_ground"]) < 3.0
    assert whole[70.0]["shape"]["ground_share"] == R(0.99, 0.01)
    assert whole[3e3]["shape"]["ground_share"] == R(0.59)
    assert P.probe_shape(P.leg_builder(70.0), "whole", P.T_LONG)["f_probe"] == pytest.approx(13.0, abs=0.2)


def test_rigid_spectral_gain_formula():
    """g(w) = k_c^2 |G|^2 / (2 sigma_T^2 b) for the rigid leg, with eps = 0."""
    b = P.leg_builder(None)
    body = b(0.0)
    f = np.array([5.0, 40.0, 78.0, 150.0])
    w = 2 * np.pi * f
    k, m, d = body.K[0, 0], body.H[0, 0], body.D[0, 0]
    G2 = 1.0 / ((k - m * w ** 2) ** 2 + (w * d) ** 2)
    dk = (b(1e-5).K[0, 0] - b(-1e-5).K[0, 0]) / 2e-5
    assert np.allclose(P.spectral_gain(b, "whole", f, eps=0.0), dk ** 2 * G2 / (2 * body.sigma_T2 * d),
                       rtol=1e-5)
    zeta = d / (2 * np.sqrt(k * m))
    f_peak = np.sqrt(k / m) * np.sqrt(1 - 2 * zeta ** 2) / (2 * np.pi)
    assert f_peak == R(77.8, 2e-3) and P.spectral_peak(b) == pytest.approx(f_peak, abs=0.1)


def test_heavy_damping_and_short_windows_break_the_rhythm():
    z, fp = {}, {}
    for sc in (1, 3, 6):
        sh = P.probe_shape(P.leg_builder(None, b_scale=sc))
        z[sc], fp[sc] = sh["zeta"], sh["f_probe"]
    assert z[1] == R(0.15) and z[3] == R(0.45) and z[6] == R(0.90)
    assert fp[3] == pytest.approx(60.1, abs=0.2) and fp[6] == 0.0
    assert 79.6 * np.sqrt(1 - 2 * 0.45 ** 2) == R(61.4, 2e-3)
    lam = {}
    for T in (0.005, 0.010, 0.020, 0.085):
        sh = P.probe_shape(P.leg_builder(None), "whole", T)
        lam[T] = sh["lam"]
        u = sh["u"]
        changes = int((np.diff(np.sign(u)) != 0).sum())
        if T <= 0.010:
            assert sh["periods"] < 0.8 and sh["f_probe"] == 0.0 and changes == 1
            assert (np.arange(len(u)) @ u ** 2) / len(u) < 0.35     # effort early in the window
        if T == 0.020:
            assert sh["f_probe"] == pytest.approx(71.0, abs=0.2)
    assert [lam[T] for T in (0.005, 0.010, 0.020, 0.085)] == R([0.184, 0.396, 0.882, 2.017])


def test_crossover_energy(whole):
    expect = {None: (71.1, 2.017, 35.3, 1.73), 70.0: (71.1, 0.874, 81.4, 194),
              200.0: (71.1, 1.671, 42.6, 67.5), 1e3: (71.1, 5.174, 13.75, 10.4),
              3e3: (71.1, 6.685, 10.64, 3.22), 1e4: (71.1, 3.26, 21.8, 2.00),
              1e5: (71.1, 2.119, 33.6, 1.75)}
    for ks, (F0, lam, E, th) in expect.items():
        c = whole[ks]["cross"]
        assert (c["F0"], c["lam"], c["E_star"], c["thermal_units"]) == R((F0, lam, E, th))
        assert c["joules"] == R(th * 1e-4)


def test_crossover_by_part():
    expect = {(70.0, "rotor"): (0.0140, 0.00165, 8.5, 20.3), (70.0, "link"): (68.7, 0.751, 91.4, 220),
              (1e3, "rotor"): (3.34, 0.760, 4.40, 3.32), (1e3, "link"): (54.2, 2.398, 22.6, 17.4),
              (1e4, "rotor"): (48.1, 3.038, 15.8, 1.48), (1e4, "link"): (64.0, 3.152, 20.3, 1.87)}
    for (ks, part), (F0, lam, E, th) in expect.items():
        c = P.crossover_energy(P.leg_builder(ks), part)
        assert (c["F0"], c["lam"], c["E_star"], c["thermal_units"]) == R((F0, lam, E, th), 0.03)


def test_soft_rotor_needs_a_large_budget():
    c = P.crossover_energy(P.leg_builder(70.0), "rotor")
    assert (1 - c["F0"]) / c["lam"] == R(598)


def test_long_window():
    expect = {None: (283.6, 2.333, 121.5, 1.92), 1e3: (283.6, 9.204, 30.8, 11.9)}
    for ks, (F0, lam, E, th) in expect.items():
        c = P.crossover_energy(P.leg_builder(ks), "whole", P.T_LONG)
        assert (c["F0"], c["lam"], c["E_star"], c["thermal_units"]) == R((F0, lam, E, th))


def test_pareto_is_a_chord():
    expect = {None: (9.68, 2.017, 0.208, 0.189), 1e3: (24.9, 5.174, 0.208, 0.200)}
    for ks, (cost, gain, price, mu) in expect.items():
        b = P.leg_builder(ks)
        M, Qf = P.probe_matrix(b), P.task_matrix(b)
        r = P.pareto(M, Qf)
        assert r["probe"] == R((cost, gain)) and r["price"] == R(price)
        assert r["quiet"][0] < 1e-12 and r["quiet"][1] < 1e-9
        assert r["chord_gap"] < 3e-3
        # every weighted-sum optimum is at one of the two ends
        frac = r["gain"] / r["probe"][1]
        assert np.all((frac < 1e-9) | (frac > 0.95))
        m = P.information_per_cost(M, Qf)
        assert m == R(mu)
        assert r["probe"][1] <= m * (1 + r["probe"][0]) * (1 + 1e-9)
        assert r["probe"][1] / (1 + r["probe"][0]) > 0.99 * m


def test_break_even():
    expect = {None: (0.189, 0.0965, 139), 70.0: (0.168, 0.0103, 1457), 200.0: (0.184, 0.0391, 351),
              1e3: (0.200, 0.198, 63.9), 3e3: (0.202, 0.394, 31.8), 1e4: (0.196, 0.150, 86.4),
              1e5: (0.190, 0.0944, 141)}
    for ks, (mu, H, tmin) in expect.items():
        r = P.break_even(ks, horizon=600.0)
        assert (r["mu"], r["H"], r["t_min"]) == R((mu, H, tmin))
        if ks == 70.0:
            assert r["c_best"] == 0.0 and r["net_fraction"] == 0.0
        else:
            assert r["net_fraction"] > 0
        if ks in (None, 3e3):
            assert (r["F_best"], r["net_fraction"]) == R({None: (147.8, 0.269), 3e3: (309, 0.593)}[ks])
            # the stated optimum is a maximum of the net saving
            net = lambda c: 0.5 * r["H"] * 600.0 * (1 / r["F0"] - 1 / (r["F0"] + r["mu"] * c)) - c / P.FS
            assert net(r["c_best"]) > max(net(0.9 * r["c_best"]), net(1.1 * r["c_best"]))
    assert P.break_even(None, horizon=100.0)["c_best"] == 0.0


def test_proportional_rule():
    frac = {ks: P.proportional_fraction(P.probe_matrix(P.leg_builder(ks))) for ks in (None, 70.0, 1e3)}
    assert (frac[None], frac[70.0], frac[1e3]) == R((0.55, 0.73, 0.61))
    M = P.probe_matrix(P.leg_builder(None))
    u = P.proportional_probe(M, 5.0)
    assert u @ u == R(5.0, 1e-9) and u @ M @ u == R(5.0 * frac[None] * np.linalg.eigvalsh(M)[-1], 1e-9)


def test_two_parameters():
    expect = {None: (71.1, 78.3, -1.26, 70.9, 138.3, 113.5, 11.59, 10.86),
              1e3: (71.1, 88.1, -1.47, 71.0, 110.0, 101.8, 11.36, 10.85)}
    for ks, (fk, fb, off, e0, etop, eprop, ldtop, ldprop) in expect.items():
        r = P.two_parameter_study(ks)
        assert (r["F0"][0, 0], r["F0"][1, 1], r["F0"][0, 1], r["min_eig0"]) == R((fk, fb, off, e0))
        assert (r["top"]["min_eig"], r["proportional"]["min_eig"]) == R((etop, eprop))
        assert (r["top"]["logdet"], r["proportional"]["logdet"]) == R((ldtop, ldprop), 0.005)
        assert r["top"]["cosine"] < 0.02 and r["top"]["gain_b"] == R({None: 60.0, 1e3: 21.8}[ks])
        assert r["proportional"]["gain_b"] == R({None: 35.2, 1e3: 13.7}[ks])
        assert r["logdet0"] == R({None: 8.62, 1e3: 8.74}[ks], 0.005)
        assert r["top"]["gain_k"] == R(10 * r["F0"][0, 0], 1e-6)
    b = P.leg_builder(None)
    F = P.two_parameter_fisher(b, np.zeros(P.n_samples(P.T_SHORT)))
    assert np.allclose(F, P.two_parameter_fisher(b))


def test_mode_table_of_the_note(whole):
    """Both natural frequencies and the ground mode's share of strain energy (the note's
    table of designs)."""
    modes = {70.0: (13.3, 92.2), 200.0: (22.3, 92.9), 1e3: (47.2, 97.9), 3e3: (67.7, 118.3),
             1e4: (76.7, 190.6)}
    share = {70.0: 0.99, 200.0: 0.98, 1e3: 0.84, 3e3: 0.59, 1e4: 0.92}
    for ks, fm in modes.items():
        sh = whole[ks]["shape"]
        assert sorted(sh["f_modes"]) == pytest.approx(fm, abs=0.06)
        assert sh["ground_share"] == pytest.approx(share[ks], abs=0.006)
