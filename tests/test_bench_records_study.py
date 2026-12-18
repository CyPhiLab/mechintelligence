"""Pins every number of notes/2026-12-18-records-beyond-linear.qmd (module
mibook.bench.records_study). The tables are cached, so each is computed once."""
import numpy as np
import pytest

from mibook.bench import records_study as R

LAT_CASES = [(A, t) for A in R.LATTICE_AMPLITUDES for t in R.LATTICE_TIMES]

LAT_MEAN = {
    (0.2, 2.0, 'ksg_window'): [0.505, 0.374, 0.272, 0.198, 0.152, 0.128, 0.122, 0.102],
    (0.2, 2.0, 'lin_window'): [0.506, 0.379, 0.273, 0.193, 0.146, 0.113, 0.1, 0.101],
    (0.2, 2.0, 'ksg_instant'): [0.202, 0.1, 0.065, 0.018, -0.009, 0.012, 0.0, 0.0],
    (0.2, 2.0, 'r2'): [0.238, 0.132, 0.066, 0.016, 0.003, -0.001, -0.001, -0.001],
    (0.2, 2.0, 'ksg_step'): [0.225, 0.157, 0.111, 0.06, 0.036, 0.013, -0.003, -0.001],
    (0.2, 2.0, 'lin_step'): [0.222, 0.158, 0.106, 0.061, 0.029, 0.009, 0.001, -0.0],
    (0.2, 6.0, 'ksg_window'): [0.095, 0.073, 0.106, 0.145, 0.164, 0.223, 0.248, 0.273],
    (0.2, 6.0, 'lin_window'): [0.078, 0.081, 0.105, 0.137, 0.161, 0.219, 0.245, 0.27],
    (0.2, 6.0, 'ksg_instant'): [0.046, 0.034, 0.057, 0.07, 0.058, 0.072, 0.07, 0.049],
    (0.2, 6.0, 'r2'): [0.073, 0.06, 0.076, 0.075, 0.084, 0.084, 0.071, 0.07],
    (0.2, 6.0, 'ksg_step'): [0.015, 0.053, 0.052, 0.066, 0.084, 0.14, 0.162, 0.165],
    (0.2, 6.0, 'lin_step'): [0.024, 0.036, 0.051, 0.076, 0.096, 0.13, 0.159, 0.161],
    (3.0, 2.0, 'ksg_window'): [3.927, 3.662, 3.377, 3.05, 2.749, 2.515, 2.354, 2.271],
    (3.0, 2.0, 'lin_window'): [3.003, 2.663, 2.376, 2.082, 1.905, 1.797, 1.682, 1.697],
    (3.0, 2.0, 'ksg_instant'): [3.134, 2.655, 2.052, 1.287, 0.459, 0.071, 0.005, 0.001],
    (3.0, 2.0, 'r2'): [0.98, 0.967, 0.937, 0.826, 0.473, 0.082, 0.003, -0.001],
    (3.0, 2.0, 'ksg_step'): [0.668, 0.768, 0.856, 1.095, 1.21, 0.801, 0.204, 0.031],
    (3.0, 2.0, 'lin_step'): [0.101, 0.218, 0.491, 0.951, 1.187, 0.796, 0.214, 0.03],
    (3.0, 6.0, 'ksg_window'): [3.055, 3.161, 3.294, 3.449, 3.639, 3.751, 3.847, 3.884],
    (3.0, 6.0, 'lin_window'): [0.637, 0.67, 0.653, 0.708, 0.833, 1.009, 1.179, 1.271],
    (3.0, 6.0, 'ksg_instant'): [2.281, 2.286, 2.327, 2.411, 2.494, 2.528, 2.567, 2.588],
    (3.0, 6.0, 'r2'): [0.157, 0.172, 0.186, 0.19, 0.188, 0.191, 0.192, 0.196],
    (3.0, 6.0, 'ksg_step'): [0.35, 0.372, 0.579, 0.751, 0.878, 1.04, 1.141, 1.199],
    (3.0, 6.0, 'lin_step'): [0.121, 0.001, 0.142, 0.341, 0.502, 0.68, 0.784, 0.817],
}

HOP_MEAN = {
    (0.005, 'ksg_window'): [2.321, 3.059, 2.081, 2.577, 1.552, 2.384],
    (0.005, 'lin_window'): [2.384, 3.16, 2.128, 2.661, 1.573, 2.445],
    (0.005, 'ksg_instant'): [0.343, 2.917, 0.045, 2.317, 0.31, 2.004],
    (0.005, 'r2'): [0.356, 0.978, 0.019, 0.958, 0.337, 0.936],
    (0.005, 'ksg_step'): [0.048, 0.552, 0.236, 0.458, 0.055, 0.494],
    (0.005, 'lin_step'): [0.002, 0.548, 0.225, 0.477, 0.048, 0.499],
    (0.04, 'ksg_window'): [4.901, 5.537, 4.672, 5.184, 4.283, 5.015],
    (0.04, 'lin_window'): [2.26, 2.395, 1.789, 1.797, 2.554, 2.605],
    (0.04, 'ksg_instant'): [2.995, 4.912, 2.555, 4.843, 2.433, 4.595],
    (0.04, 'r2'): [0.012, 0.902, 0.147, 0.896, 0.24, 0.972],
    (0.04, 'ksg_step'): [1.061, 0.62, 0.978, 0.625, 0.812, 0.485],
    (0.04, 'lin_step'): [1.07, 0.186, 0.925, 0.094, 0.801, 0.023],
}

LAT_RANK = {
    (0.2, 2.0, 'ksg_window', 'lin_window'): (0.944, 0.023, 0.976),
    (0.2, 2.0, 'ksg_instant', 'r2'): (0.790, 0.034, 0.833),
    (0.2, 2.0, 'ksg_step', 'lin_step'): (0.940, 0.021, 0.976),
    (0.2, 2.0, 'ksg_window', 'ksg_instant'): (0.774, 0.029, 0.833),
    (0.2, 2.0, 'ksg_window', 'ksg_step'): (0.893, 0.032, 0.976),
    (0.2, 2.0, 'ksg_instant', 'ksg_step'): (0.782, 0.055, 0.857),
    (0.2, 2.0, 'lin_window', 'r2'): (0.964, 0.016, 0.976),
    (0.2, 2.0, 'lin_window', 'lin_step'): (0.960, 0.010, 0.976),
    (0.2, 2.0, 'r2', 'lin_step'): (0.976, 0.011, 1.000),
    (0.2, 2.0, 'ksg_window', 'exact'): (0.929, 0.031, 0.976),
    (0.2, 2.0, 'lin_window', 'exact'): (0.972, 0.014, 1.000),
    (0.2, 2.0, 'ksg_instant', 'exact'): (0.821, 0.017, 0.833),
    (0.2, 2.0, 'r2', 'exact'): (0.968, 0.013, 1.000),
    (0.2, 2.0, 'ksg_step', 'exact'): (0.937, 0.019, 0.976),
    (0.2, 2.0, 'lin_step', 'exact'): (0.996, 0.004, 1.000),
    (0.2, 6.0, 'ksg_window', 'lin_window'): (0.948, 0.010, 0.976),
    (0.2, 6.0, 'ksg_instant', 'r2'): (0.341, 0.124, 0.571),
    (0.2, 6.0, 'ksg_step', 'lin_step'): (0.913, 0.012, 0.976),
    (0.2, 6.0, 'ksg_window', 'ksg_instant'): (0.238, 0.177, 0.595),
    (0.2, 6.0, 'ksg_window', 'ksg_step'): (0.817, 0.015, 0.929),
    (0.2, 6.0, 'ksg_instant', 'ksg_step'): (0.115, 0.236, 0.500),
    (0.2, 6.0, 'lin_window', 'r2'): (0.123, 0.146, 0.024),
    (0.2, 6.0, 'lin_window', 'lin_step'): (0.964, 0.017, 1.000),
    (0.2, 6.0, 'r2', 'lin_step'): (0.147, 0.144, 0.024),
    (0.2, 6.0, 'ksg_window', 'exact'): (0.944, 0.012, 0.976),
    (0.2, 6.0, 'lin_window', 'exact'): (0.988, 0.008, 1.000),
    (0.2, 6.0, 'ksg_instant', 'exact'): (0.377, 0.129, 0.714),
    (0.2, 6.0, 'r2', 'exact'): (0.417, 0.097, 0.690),
    (0.2, 6.0, 'ksg_step', 'exact'): (0.901, 0.014, 0.976),
    (0.2, 6.0, 'lin_step', 'exact'): (0.980, 0.011, 1.000),
    (3.0, 2.0, 'ksg_window', 'lin_window'): (0.980, 0.004, 0.976),
    (3.0, 2.0, 'ksg_instant', 'r2'): (0.988, 0.005, 1.000),
    (3.0, 2.0, 'ksg_step', 'lin_step'): (0.917, 0.019, 0.952),
    (3.0, 2.0, 'ksg_window', 'ksg_instant'): (0.988, 0.005, 1.000),
    (3.0, 2.0, 'ksg_window', 'ksg_step'): (0.341, 0.020, 0.310),
    (3.0, 2.0, 'ksg_instant', 'ksg_step'): (0.329, 0.017, 0.310),
    (3.0, 2.0, 'lin_window', 'r2'): (0.980, 0.004, 0.976),
    (3.0, 2.0, 'lin_window', 'lin_step'): (0.012, 0.024, 0.048),
    (3.0, 2.0, 'r2', 'lin_step'): (0.056, 0.025, 0.095),
    (3.0, 2.0, 'ksg_window', 'exact'): (0.976, 0.000, 0.976),
    (3.0, 2.0, 'lin_window', 'exact'): (0.996, 0.004, 1.000),
    (3.0, 2.0, 'ksg_instant', 'exact'): (0.988, 0.005, 1.000),
    (3.0, 2.0, 'r2', 'exact'): (1.000, 0.000, 1.000),
    (3.0, 2.0, 'ksg_step', 'exact'): (0.992, 0.005, 1.000),
    (3.0, 2.0, 'lin_step', 'exact'): (0.937, 0.010, 0.952),
    (3.0, 6.0, 'ksg_window', 'lin_window'): (0.972, 0.010, 0.976),
    (3.0, 6.0, 'ksg_instant', 'r2'): (0.738, 0.115, 0.976),
    (3.0, 6.0, 'ksg_step', 'lin_step'): (0.972, 0.004, 0.976),
    (3.0, 6.0, 'ksg_window', 'ksg_instant'): (0.964, 0.005, 1.000),
    (3.0, 6.0, 'ksg_window', 'ksg_step'): (0.992, 0.005, 1.000),
    (3.0, 6.0, 'ksg_instant', 'ksg_step'): (0.964, 0.008, 1.000),
    (3.0, 6.0, 'lin_window', 'r2'): (0.726, 0.140, 0.952),
    (3.0, 6.0, 'lin_window', 'lin_step'): (0.929, 0.011, 0.929),
    (3.0, 6.0, 'r2', 'lin_step'): (0.746, 0.124, 0.952),
    (3.0, 6.0, 'ksg_window', 'exact'): (1.000, 0.000, 1.000),
    (3.0, 6.0, 'lin_window', 'exact'): (0.972, 0.010, 0.976),
    (3.0, 6.0, 'ksg_instant', 'exact'): (0.270, 0.015, 0.286),
    (3.0, 6.0, 'r2', 'exact'): (0.397, 0.093, 0.262),
    (3.0, 6.0, 'ksg_step', 'exact'): (0.992, 0.005, 1.000),
    (3.0, 6.0, 'lin_step', 'exact'): (0.968, 0.008, 0.976),
}

HOP_RANK = {
    (0.005, 'ksg_window', 'lin_window'): (1.000, 0.000, 1.000),
    (0.005, 'ksg_instant', 'r2'): (0.981, 0.012, 1.000),
    (0.005, 'ksg_step', 'lin_step'): (0.952, 0.018, 1.000),
    (0.005, 'ksg_window', 'ksg_instant'): (0.943, 0.000, 0.943),
    (0.005, 'ksg_window', 'ksg_step'): (0.829, 0.026, 0.771),
    (0.005, 'ksg_instant', 'ksg_step'): (0.743, 0.013, 0.714),
    (0.005, 'lin_window', 'r2'): (0.905, 0.024, 0.943),
    (0.005, 'lin_window', 'lin_step'): (0.790, 0.012, 0.771),
    (0.005, 'r2', 'lin_step'): (0.752, 0.019, 0.714),
    (0.04, 'ksg_window', 'lin_window'): (-0.029, 0.036, 0.029),
    (0.04, 'ksg_instant', 'r2'): (0.581, 0.012, 0.600),
    (0.04, 'ksg_step', 'lin_step'): (0.952, 0.027, 0.943),
    (0.04, 'ksg_window', 'ksg_instant'): (1.000, 0.000, 1.000),
    (0.04, 'ksg_window', 'ksg_step'): (-0.571, 0.013, -0.600),
    (0.04, 'ksg_instant', 'ksg_step'): (-0.571, 0.013, -0.600),
    (0.04, 'lin_window', 'r2'): (0.524, 0.024, 0.600),
    (0.04, 'lin_window', 'lin_step'): (-0.390, 0.043, -0.486),
    (0.04, 'r2', 'lin_step'): (-0.952, 0.010, -0.943),
}


def lat(case):
    return R.lattice_table(*case)


def lat_rank(case):
    return R.rank_table(lat(case))


def hop_rank(spread):
    return R.rank_table(R.hopper_table(spread))


def test_six_measures_on_a_gaussian_record():
    # x_i = W + n_i with unit variances: I(W; x1..xm) = 1/2 log2(1 + m).
    rng = np.random.default_rng(0)
    W = rng.standard_normal(4000)
    x = [W + rng.standard_normal(4000) for _ in range(4)]
    v = dict(zip(R.MEASURES, R._six(W, x[0], x[1], x[2], x[3], 4, 0)))
    assert v["ksg_window"] == pytest.approx(1.0, abs=0.06)
    assert v["lin_window"] == pytest.approx(1.0, abs=0.04)
    assert v["ksg_instant"] == pytest.approx(0.5, abs=0.04)
    assert v["r2"] == pytest.approx(0.5, abs=0.03)
    step = 0.5 * np.log2(3.0) - 0.5
    assert v["ksg_step"] == pytest.approx(step, abs=0.04)
    assert v["lin_step"] == pytest.approx(step, abs=0.03)


def test_rank_table_on_a_made_up_table():
    base = np.tile(np.arange(5.0), (5, 1))
    B = {m: base.copy() for m in R.MEASURES}
    B["ksg_step"] = -base
    rk = R.rank_table(dict(batches=B, mean={m: v.mean(0) for m, v in B.items()}))
    assert rk[("ksg_window", "lin_window")]["batch_mean"] == pytest.approx(1.0)
    assert rk[("ksg_window", "ksg_step")]["of_means"] == pytest.approx(-1.0)
    assert rk[("ksg_step", "lin_step")]["batch_se"] == pytest.approx(0.0)
    assert set(rk) == set(R.PAIRS)


def test_settings():
    t = lat(LAT_CASES[0])
    assert t["batches"]["ksg_window"].shape == (6, 8)
    assert R.hopper_table(0.005)["batches"]["r2"].shape == (6, 6)
    assert R.LATTICE_TIMES == (2.0, 6.0) and R.HOPPER_SPREADS == (0.005, 0.04)


@pytest.mark.parametrize("case", LAT_CASES)
def test_lattice_values(case):
    t = lat(case)
    for m in R.MEASURES:
        assert np.allclose(t["mean"][m], LAT_MEAN[case + (m,)], atol=0.01), m
        assert t["se"][m].max() < 0.022


def test_lattice_barrier_crossings():
    got = [lat(c)["crossed"] for c in LAT_CASES]
    assert got[0] == 0.0 and got[1] == 0.0
    assert got[2] == pytest.approx(0.258, abs=0.01)
    assert got[3] == pytest.approx(0.360, abs=0.01)


@pytest.mark.parametrize("case", LAT_CASES[:2])
def test_lattice_matches_exact_linear_theory_inside_the_linear_range(case):
    t = lat(case)
    for m in R.MEASURES:
        assert np.abs(t["mean"][m] - t["exact"][m]).max() < 0.025, m


def test_exact_linear_values_quoted():
    e = R.lattice_exact(0.2, 6.0)
    assert e["ksg_instant"].min() == pytest.approx(0.050, abs=0.002)
    assert e["ksg_instant"].max() == pytest.approx(0.066, abs=0.002)
    assert e["ksg_window"][[0, -1]] == pytest.approx([0.075, 0.261], abs=0.002)
    e3 = R.lattice_exact(3.0, 6.0)
    assert e3["ksg_instant"][[0, 4, 7]] == pytest.approx([2.06, 2.25, 2.07], abs=0.01)
    e2 = R.lattice_exact(3.0, 2.0)
    assert e2["ksg_step"][[0, 4, 7]] == pytest.approx([0.67, 1.18, 0.03], abs=0.01)


def test_exact_rank_correlations_between_records():
    want = {(0.2, 2.0): (0.98, 0.98, 1.00), (0.2, 6.0): (0.29, 1.00, 0.29),
            (3.0, 2.0): (0.98, 0.29, 0.31), (3.0, 6.0): (0.29, 1.00, 0.29)}
    for case, w in want.items():
        rk = lat_rank(case)
        got = [rk[("exact",) + p] for p in R.ACROSS_GENERAL]
        assert got == pytest.approx(w, abs=0.006)


@pytest.mark.parametrize("case", LAT_CASES)
def test_lattice_rank_table(case):
    rk = lat_rank(case)
    for key, (bm, bse, om) in LAT_RANK.items():
        if key[:2] != case:
            continue
        e = rk[key[2:]]
        assert e["batch_mean"] == pytest.approx(bm, abs=0.02), key
        assert e["batch_se"] == pytest.approx(bse, abs=0.01), key
        assert e["of_means"] == pytest.approx(om, abs=0.03), key


def test_lattice_statements():
    for case in LAT_CASES:
        rk = lat_rank(case)
        # the linear reader does not reorder the window or the one-step measure
        assert rk[("ksg_window", "lin_window")]["batch_mean"] > 0.94
        assert rk[("ksg_step", "lin_step")]["batch_mean"] > 0.9
    hard_late = lat((3.0, 6.0))
    ratio = hard_late["mean"]["lin_window"] / hard_late["mean"]["ksg_window"]
    assert 0.19 < ratio.min() < 0.21 and 0.32 < ratio.max() < 0.34       # it understates
    # early, hard: the step parts from window and instant, as the linear chain would
    rk = lat_rank((3.0, 2.0))
    assert rk[("ksg_window", "ksg_instant")]["batch_mean"] > 0.97
    assert rk[("ksg_window", "ksg_step")]["batch_mean"] == pytest.approx(0.34, abs=0.03)
    assert rk[("lin_window", "lin_step")]["batch_mean"] == pytest.approx(0.01, abs=0.03)
    # late, hard: the three general measures agree; the linear chain would not
    rk = lat_rank((3.0, 6.0))
    assert min(rk[p]["batch_mean"] for p in R.ACROSS_GENERAL) > 0.95
    assert rk[("ksg_instant", "exact")]["batch_mean"] == pytest.approx(0.27, abs=0.02)
    # late, gentle: the instant ranking is not resolved
    soft_late = lat((0.2, 6.0))
    assert np.ptp(soft_late["exact"]["ksg_instant"]) < 1.3 * soft_late["se"]["ksg_instant"].max()
    rk = lat_rank((0.2, 6.0))
    assert rk[("ksg_window", "ksg_instant")]["batch_se"] > 0.15
    assert rk[("ksg_window", "ksg_step")]["batch_mean"] == pytest.approx(0.82, abs=0.02)


@pytest.mark.parametrize("spread", R.HOPPER_SPREADS)
def test_hopper_values(spread):
    t = R.hopper_table(spread)
    assert t["items"][0] == "musfib length" and t["items"][5] == "spring velocity"
    for m in R.MEASURES:
        assert np.allclose(t["mean"][m], HOP_MEAN[(spread, m)], atol=0.01), m
        assert t["se"][m].max() < (0.02 if spread < 0.01 else 0.036)


def test_hopper_air_fractions():
    assert max(R.hopper_table(0.005)["air"].values()) == 0.0
    air = R.hopper_table(0.04)["air"]
    assert air["musfib"] == pytest.approx(0.12, abs=0.01)
    assert air["muslin"] == pytest.approx(0.18, abs=0.01)
    assert air["spring"] < 0.003


@pytest.mark.parametrize("spread", R.HOPPER_SPREADS)
def test_hopper_rank_table(spread):
    rk = hop_rank(spread)
    for key, (bm, bse, om) in HOP_RANK.items():
        if key[0] != spread:
            continue
        e = rk[key[1:]]
        assert e["batch_mean"] == pytest.approx(bm, abs=0.03), key
        assert e["batch_se"] == pytest.approx(bse, abs=0.015), key
        assert e["of_means"] == pytest.approx(om, abs=0.06), key


def test_hopper_statements():
    small, large = hop_rank(0.005), hop_rank(0.04)
    assert min(small[p]["batch_mean"] for p in R.SAME_RECORD) > 0.94
    assert min(small[p]["batch_mean"] for p in R.ACROSS_GENERAL) > 0.7
    # outside the linear range the linear reader reorders the window measure
    assert abs(large[("ksg_window", "lin_window")]["batch_mean"]) < 0.1
    assert large[("ksg_instant", "r2")]["batch_mean"] == pytest.approx(0.58, abs=0.03)
    assert large[("ksg_step", "lin_step")]["batch_mean"] > 0.9
    # and the one-step measure reverses against the other two records
    assert large[("ksg_window", "ksg_instant")]["batch_mean"] > 0.97
    assert large[("ksg_window", "ksg_step")]["batch_mean"] < -0.5
    assert large[("r2", "lin_step")]["batch_mean"] < -0.9
    t = R.hopper_table(0.04)["mean"]
    assert np.argmin(t["ksg_window"]) == 4 and np.argsort(t["lin_window"])[-2] == 4
