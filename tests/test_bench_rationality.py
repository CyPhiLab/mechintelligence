"""Thread T9: a controller with a limited rate reading a body part, for a quadratic task."""
import numpy as np
import pytest

from mibook.bench import compare, make, rationality as ra, relevance as rv

LN2 = np.log(2.0)


def _example(seed=3, n=6, k=4, rows=3):
    rng = np.random.default_rng(seed)
    Zs = rng.standard_normal((n, k)) * rng.uniform(0.2, 2.5, size=(n, 1))
    M = rng.standard_normal((rows, k))
    return Zs, M


def _direct(Zs, M, K, noise_cov):
    """(I(X;A) in bits, E|A - M w|^2) for A = K x + e, x = Zs w + n, from covariances."""
    Sx = Zs @ Zs.T + np.eye(Zs.shape[0])
    Sa = K @ Sx @ K.T + noise_cov
    ld = lambda S: np.linalg.slogdet(S)[1]
    rate = 0.5 * (ld(Sa) - ld(noise_cov)) / LN2
    err = np.trace(Sa) - 2.0 * np.trace(K @ Zs @ M.T) + np.trace(M @ M.T)
    return rate, err


@pytest.fixture(scope="module")
def tables():
    return {task: ra.leg_table(task) for task in ("estimate", "slow")}


# -- the rate-utility curve ---------------------------------------------------------------

def test_gram_reproduces_mode_snr_and_bits():
    body = make("sea", ks=1e3)
    m = ra.task_modes(body, "rotor")
    assert np.allclose(m["s"], rv.mode_snr(body, "rotor"), rtol=1e-9, atol=1e-12)
    assert abs(m["bits"] - rv.held_bits(m["s"])) < 1e-9


def test_identity_task_agrees_with_relevance_distortion_rate():
    body = make("sea", ks=1e3)
    m = ra.task_modes(body, "rotor")
    R = np.array([0.0, 0.5, 3.0, 10.0, 20.0, 60.0])
    assert np.allclose(-ra.rate_utility(m, rates=R), rv.distortion_rate(m["s"], R), rtol=1e-9)
    # task modes of M = I are rho_i^2, and floor + sum(t) = k
    assert np.allclose(m["t"], m["s"] / (1 + m["s"]), rtol=1e-9)
    assert abs(m["floor"] + m["t"].sum() - m["prior"]) < 1e-9


def test_curve_end_points_and_shape():
    Zs, M = _example()
    m = ra.modes_from_gram(Zs.T @ Zs, M)
    assert abs(-ra.rate_utility(m, rates=[0.0])[0] - m["prior"]) < 1e-12
    assert abs(-ra.rate_utility(m, rates=[300.0])[0] - m["floor"]) < 1e-9
    R = np.linspace(0.0, 12.0, 61)
    U = ra.rate_utility(m, rates=R)
    d = np.diff(U)
    assert np.all(d > 0) and np.all(np.diff(d) < 1e-10)          # increasing and concave


def test_optimal_action_built_directly_attains_the_curve():
    """Build the reverse water-filling action in the original coordinates and compute its
    rate and error from covariance matrices, with no modes."""
    Zs, M = _example()
    G = Zs.T @ Zs
    m = ra.modes_from_gram(G, M)
    Sx = Zs @ Zs.T + np.eye(Zs.shape[0])
    P = Zs.T @ np.linalg.inv(Sx)                                 # what = P x
    T = M @ P @ Sx @ P.T @ M.T
    t, U = np.linalg.eigh(T)
    t, U = t[::-1], U[:, ::-1]
    assert np.allclose(t[: m["t"].size], m["t"], rtol=1e-9)
    for theta in (0.9 * t[0], 0.5 * (t[1] + t[2]), 0.3 * t[2]):
        on = t > theta
        gain = 1.0 - theta / t[on]
        K = U[:, on] @ np.diag(gain) @ U[:, on].T @ M @ P
        Kr = np.diag(gain) @ U[:, on].T @ M @ P                  # reduced coordinates
        rate, _ = _direct(Zs, M, Kr, np.diag(theta * gain))
        Sa = K @ Sx @ K.T + U[:, on] @ np.diag(theta * gain) @ U[:, on].T
        err = np.trace(Sa) - 2.0 * np.trace(K @ Zs @ M.T) + np.trace(M @ M.T)
        assert abs(-ra.rate_utility(m, rates=[rate])[0] - err) < 1e-9
        assert abs(ra.rate_for_error(m, err) - rate) < 1e-8


def test_no_random_linear_action_beats_the_curve():
    Zs, M = _example()
    m = ra.modes_from_gram(Zs.T @ Zs, M)
    rng = np.random.default_rng(0)
    for _ in range(3000):
        K = rng.standard_normal((M.shape[0], Zs.shape[0])) * 10 ** rng.uniform(-2, 0.5)
        noise = np.diag(10 ** rng.uniform(-3, 1, size=M.shape[0]))
        rate, err = _direct(Zs, M, K, noise)
        assert err >= -ra.rate_utility(m, rates=[rate])[0] - 1e-9


# -- the free-energy form -------------------------------------------------------------------

def test_slope_of_the_curve_is_one_over_beta():
    Zs, M = _example()
    m = ra.modes_from_gram(Zs.T @ Zs, M)
    for beta in (1.3 * ra.mode_thresholds(m)[0], 2.0 * ra.mode_thresholds(m)[-1]):
        R = ra.free_energy_curve(m, [beta])["rate_bits"][0]
        h = 1e-5
        slope = (ra.rate_utility(m, rates=[R + h])[0] - ra.rate_utility(m, rates=[R - h])[0]) / (2 * h * LN2)
        assert abs(slope * beta - 1.0) < 1e-6                    # utility per nat = 1/beta


def test_free_energy_optimum_is_not_beaten_on_the_curve():
    Zs, M = _example()
    m = ra.modes_from_gram(Zs.T @ Zs, M)
    R = np.linspace(0.0, 25.0, 501)
    U = ra.rate_utility(m, rates=R)
    for beta in (0.2, 1.0, 5.0, 40.0):
        best = ra.free_energy_curve(m, [beta])["free_energy"][0]
        assert np.all(U - R * LN2 / beta <= best + 1e-10)
        assert np.max(U - R * LN2 / beta) > best - 1e-3 * abs(best)


def test_modes_switch_on_one_at_a_time_at_the_thresholds():
    Zs, M = _example()
    m = ra.modes_from_gram(Zs.T @ Zs, M)
    th = ra.mode_thresholds(m)
    assert np.all(np.diff(th) > 0) and np.allclose(th, 1.0 / (2.0 * m["t"]))
    below = ra.free_energy_curve(m, th * (1 - 1e-6))
    above = ra.free_energy_curve(m, th * (1 + 1e-6))
    assert list(below["active"]) == list(range(th.size))
    assert list(above["active"]) == list(range(1, th.size + 1))
    assert below["rate_bits"][0] == 0.0                          # no mode: the controller ignores the body


def test_aligned_thresholds_closed_form():
    """M = diag(m_i) in the basis of the part's modes: beta_i = (1 + s_i) / (2 m_i^2 s_i)."""
    rng = np.random.default_rng(1)
    V, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    s = np.array([9.0, 2.0, 0.5, 0.1])
    w = np.array([0.3, 1.0, 2.0, 5.0])
    m = ra.modes_from_gram(V @ np.diag(s) @ V.T, np.diag(w) @ V.T)
    assert np.allclose(ra.mode_thresholds(m), np.sort(ra.aligned_thresholds(s, w)), rtol=1e-9)
    # no body switches on the identity task below beta2 = 1/2
    assert np.all(ra.aligned_thresholds(s, np.ones(4)) > 0.5)


# -- the price of the fixed channel, and bits saved ----------------------------------------

def test_price_for_identity_task_is_arithmetic_minus_geometric_mean():
    s = np.array([20.0, 6.0, 1.5, 0.2, 0.01])
    m = ra.modes_from_gram(np.diag(s))
    p = ra.body_price(m)
    e = 1.0 / (1.0 + s)
    assert abs(p["gap"] - s.size * (e.mean() - np.exp(np.log(e).mean()))) < 1e-10
    assert p["gap"] > 0 and p["wasted_bits"] > 0
    flat = ra.body_price(ra.modes_from_gram(3.0 * np.eye(5)))    # equal modes: no price
    assert abs(flat["gap"]) < 1e-10 and abs(flat["wasted_bits"]) < 1e-8


def test_two_channel_optimum_uses_the_smaller_budget():
    M = ra.low_pass(6, 2)
    assert ra.two_channel_error(M, 6, 5.0, 3.0) == ra.two_channel_error(M, 6, 3.0, 9.0)
    assert abs(ra.two_channel_error(M, 6, 3.0, 9.0) - 2 * 2.0 ** (-3.0)) < 1e-10
    assert abs(ra.two_channel_error(None, 6, 9.0, 3.0) - 6 * 2.0 ** (-1.0)) < 1e-10


def test_body_never_beats_the_free_channel(tables):
    """At equal I(W;X) the free channel has the smaller error; at an equal error target it
    needs the smaller controller rate."""
    for task, tab in tables.items():
        for label, r in tab.items():
            if label == "free":
                continue
            assert r["free_error"] <= r["floor"] + 1e-12 and r["wasted_bits"] >= -1e-9
            for part, need in r["need"].items():
                for f, R in need.items():
                    assert R >= tab["free"][f] - 1e-9


def test_leg_numbers_estimate_task(tables):
    t = tables["estimate"]
    assert abs(t["free"][0.5] - 8.5) < 1e-9
    pins = {  # bits, floor, error at 10 bits, error at 20 bits, wasted bits, first, last threshold
        "rigid": (37.69, 0.046, 0.468, 0.233, 0.01, 0.524, 0.527),
        "SEA 70": (2.27, 0.843, 0.891, 0.864, 0.18, 1.150, 14.00),
        "SEA 200": (5.59, 0.663, 0.793, 0.720, 0.56, 0.748, 3.339),
        "SEA 1000": (18.63, 0.242, 0.575, 0.389, 1.25, 0.553, 0.879),
        "SEA 3000": (29.04, 0.100, 0.498, 0.276, 0.76, 0.530, 0.638),
        "SEA 10000": (35.07, 0.059, 0.475, 0.243, 0.34, 0.525, 0.570),
        "SEA 100000": (37.24, 0.048, 0.469, 0.235, 0.09, 0.524, 0.539),
    }
    for label, (bits, floor, e10, e20, wasted, th0, th1) in pins.items():
        r = t[label]
        got = (r["bits"], r["floor"], r["error"][10.0], r["error"][20.0], r["wasted_bits"],
               r["first_threshold"], r["last_threshold"])
        assert np.allclose(got, (bits, floor, e10, e20, wasted, th0, th1), atol=6e-3), label
    need = {  # controller bits for 50% error: rotor, link
        "SEA 70": (np.inf, 9.14), "SEA 200": (np.inf, 9.19), "SEA 1000": (13.12, 9.38),
        "SEA 3000": (9.93, 9.54), "SEA 10000": (9.29, 9.14), "SEA 100000": (9.14, 9.12)}
    for label, (rotor, link) in need.items():
        n = t[label]["need"]
        assert (np.isinf(rotor) and np.isinf(n["rotor"][0.5])) or abs(n["rotor"][0.5] - rotor) < 6e-3
        assert abs(n["link"][0.5] - link) < 6e-3
        assert abs(n["whole"][0.5] - 9.11) < 6e-3
    assert abs(t["rigid"]["need"]["rotor"][0.5] - 9.11) < 6e-3
    assert abs(t["SEA 70"]["need"]["rotor"][0.9] - 8.16) < 6e-3
    assert abs(t["SEA 70"]["need"]["link"][0.9] - 1.36) < 6e-3
    assert abs(t["free"][0.9] - 1.29) < 6e-3


def test_leg_numbers_slow_task(tables):
    t = tables["slow"]
    assert abs(t["free"][0.5] - 2.0) < 1e-9
    pins = {  # floor, matched bits, wasted bits, controller bits for 50% error from the rotor
        "rigid": (0.046, 8.87, 28.82, 2.14),
        "SEA 70": (0.957, 0.13, 2.14, np.inf),
        "SEA 200": (0.837, 0.51, 5.08, np.inf),
        "SEA 1000": (0.350, 3.03, 15.60, 4.23),
        "SEA 3000": (0.130, 5.89, 23.15, 2.47),
        "SEA 10000": (0.064, 7.93, 27.14, 2.20),
        "SEA 100000": (0.048, 8.74, 28.50, 2.15),
    }
    for label, (floor, matched, wasted, rotor) in pins.items():
        r = t[label]
        assert abs(r["floor"] - floor) < 6e-4 + 1e-9, label
        assert abs(r["matched_bits"] - matched) < 6e-3 and abs(r["wasted_bits"] - wasted) < 6e-3
        got = r["need"]["rotor"][0.5]
        assert (np.isinf(rotor) and np.isinf(got)) or abs(got - rotor) < 6e-3
        if "link" in r["need"]:
            assert abs(r["need"]["link"][0.5] - 2.155) < 1.1e-2
    # the rotor of the SEA at ks = 1000 is worse on the slow task than on the whole profile
    assert t["SEA 1000"]["floor"] > tables["estimate"]["SEA 1000"]["floor"] + 0.1


def test_bits_saved_on_the_sea():
    body = make("sea", ks=1e3)
    rotor, link, whole = (ra.task_modes(body, p) for p in ("rotor", "link", "whole"))
    k = rotor["prior"]
    assert abs(ra.bits_saved(link, rotor, 0.5 * k) - 3.74) < 6e-3
    assert abs(ra.bits_saved(whole, rotor, 0.5 * k) - 4.01) < 6e-3
    assert abs(ra.bits_saved(link, rotor, 0.25 * k) - 36.55) < 6e-2
    assert np.isinf(ra.bits_saved(link, rotor, 0.2 * k))         # below the rotor's floor
    assert ra.bits_saved(rotor, rotor, 0.5 * k) == 0.0


# -- the Fisher side ----------------------------------------------------------------------

def test_kl_is_half_fisher_step_squared():
    r = ra.kl_vs_fisher(1e3, "link")
    assert abs(r["F"] - 54.25) < 0.01
    # one-sided: the relative error is first order in the step (halves with it)
    assert np.allclose(r["rel_up"], [0.5085, 0.2240, 0.1054, 0.0512, 0.0252], atol=2e-4)
    assert np.all(np.abs(r["rel_up"][1:] / r["rel_up"][:-1] - 0.5) < 0.07)
    assert np.all(r["rel_dn"] < 0)
    # two-sided mean: second order (falls by four when the step halves)
    assert np.allclose(r["rel_sym"], [0.0948, 0.0233, 0.0058, 0.0014, 0.0004], atol=1e-4)
    assert np.all(np.abs(r["rel_sym"][1:4] / r["rel_sym"][:3] - 0.25) < 0.01)


def test_kl_against_fisher_on_the_rotor():
    r = ra.kl_vs_fisher(1e3, "rotor")
    assert abs(r["F"] - 3.3456) < 1e-4
    assert np.allclose(r["rel_sym"], [-0.0923, -0.0241, -0.0061, -0.0015, -0.0004], atol=1e-4)
    # The error of the mean of the two sides is of second order: at small h it falls by four
    # as h halves.
    assert np.all(np.abs(r["rel_sym"][2:] / r["rel_sym"][1:-1] - 0.25) < 0.01)


def test_small_prior_kl_bound_is_sigma_squared_fisher():
    """E KL(theta || theta') -> 1/2 F E(theta - theta')^2 = sigma^2 F: twice the local value."""
    r = ra.fisher_information_bound(1e3, "rotor", sigma=0.02, n_quad=5, n_mc=2)
    assert abs(r["kl_bound"] / (0.02 ** 2 * r["F0"]) - 1.0) < 2e-3
    assert abs(r["kl_bound"] / (2 * r["local"]) - 1.0) < 2e-3


def test_wide_prior_information_falls_below_the_fisher_expressions():
    r = ra.fisher_information_bound(1e3, "rotor", sigma=1.0, n_quad=9, n_mc=300, seed=0)
    assert abs(r["mi"] - 0.487) < 2e-3 and abs(r["se"] - 0.020) < 2e-3
    assert abs(r["local"] - 0.735) < 1e-3 and abs(r["bound"] - 0.788) < 1e-3
    assert abs(r["kl_bound"] - 1.957) < 2e-3
    assert r["mi"] + 5 * r["se"] < r["local"] < r["bound"] < r["kl_bound"]


def test_moderate_prior_information_is_below_the_local_value():
    r = ra.fisher_information_bound(1e3, "rotor", sigma=0.3, n_quad=9, n_mc=300, seed=0)
    assert abs(r["mi"] - 0.101) < 1e-3 and abs(r["se"] - 0.011) < 1e-3
    assert abs(r["local"] - 0.132) < 1e-3 and abs(r["bound"] - 0.135) < 1e-3
    assert r["mi"] + 2.5 * r["se"] < r["local"] < r["bound"]


def test_modes_switch_on_gradually_on_a_soft_leg():
    m = ra.task_modes(make("sea", ks=1e3), "rotor")
    c = ra.free_energy_curve(m, [0.5, 0.56, 0.6, 0.7, 0.9])
    assert list(c["active"]) == [0, 2, 5, 10, 17]
    assert np.allclose(c["rate_bits"], [0.0, 0.016, 0.207, 1.056, 3.692], atol=1e-3)
    rigid = ra.free_energy_curve(ra.task_modes(make("rigid"), "rotor"), [0.52, 0.53])
    assert list(rigid["active"]) == [0, 17]
