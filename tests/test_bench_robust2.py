"""Thread T16: two unknown ground properties (stiffness and damping) and two tasks."""
import numpy as np
import pytest

from mibook import robustness as rb
from mibook.bench import robust2 as r2

D = r2.DESIGNS                      # rigid, SEA 70, 200, 1e3, 3e3, 1e4, 1e5
STIFF = (None, 1e4, 1e5)


@pytest.fixture(scope="module")
def rows():
    return {(task, part, ks): r2.study(ks, task, part)
            for task in r2.TASKS for part in ("whole", "rotor") for ks in D}


def test_reduces_to_the_one_parameter_note():
    A, B, W = r2.leg_lq2(1e3, (0.3, 0.0))
    A1, B1, W1 = rb.leg_lq(1e3, 0.3)
    assert np.allclose(A, A1) and np.allclose(B, B1) and np.allclose(W, W1)
    J0, passive, regret = r2.regret_fn2(None, "hold")
    assert abs(regret(np.zeros(2))) < 1e-12 * J0
    r = rb.cost_of_ignorance(None, 71.2)
    assert r2.cost_hessian(None, "hold")[0, 0] == pytest.approx(r["H"], rel=1e-6)
    assert J0 == pytest.approx(r["J0"], rel=1e-10)


def test_hessian_is_positive_semidefinite_and_step_independent():
    for task in r2.TASKS:
        for ks in (None, 1e3):
            H = r2.cost_hessian(ks, task)
            assert np.linalg.eigvalsh(H)[0] > -1e-6 * np.trace(H)
            assert np.allclose(H, r2.cost_hessian(ks, task, h=5e-3), rtol=2e-3,
                               atol=2e-3 * np.trace(H))


def test_whole_body_fisher_stiffness_entry_is_shared_damping_entry_is_not(rows):
    F = [rows[("hold", "whole", ks)]["F"] for ks in D]
    kk = np.array([f[0, 0] for f in F])
    bb = np.array([f[1, 1] for f in F])
    assert np.ptp(kk) < 5e-4 * kk.mean() and kk.mean() == pytest.approx(71.13, abs=0.02)
    assert bb[0] == pytest.approx(78.3, abs=0.1)                # rigid
    assert np.all(bb[1:] > 87.5) and np.all(bb[1:] < 89.0)      # every SEA
    for f in F:                                                  # nearly isotropic
        lam = np.linalg.eigvalsh(f)
        assert lam[1] / lam[0] < 1.26


def test_fisher_grows_with_the_window():
    F1, F2 = r2.fisher_2x2(None, "whole"), r2.fisher_2x2(None, "whole", 1361)
    assert F2[0, 0] == pytest.approx(283.6, abs=0.1) and F2[1, 1] == pytest.approx(314.1, abs=0.1)
    assert np.all(np.diag(F2) / np.diag(F1) > 3.9)


def test_formula_matches_exact_regret_for_the_whole_body(rows):
    for task in r2.TASKS:
        for ks in D:
            r = rows[(task, "whole", ks)]
            assert r["ratio"] == pytest.approx(1.0, abs=0.04)
            assert r["formula"] == pytest.approx(0.5 * r["mu"].sum(), rel=1e-10)
    assert rows[("hold", "whole", None)]["formula"] == pytest.approx(8.57e-4, rel=5e-3)
    assert rows[("hold", "whole", 70.0)]["formula"] == pytest.approx(1.11e-4, rel=5e-3)
    assert rows[("hold", "whole", 3e3)]["formula"] == pytest.approx(3.12e-3, rel=5e-3)
    assert rows[("force", "whole", None)]["formula"] == pytest.approx(1.17e-3, rel=5e-3)
    assert rows[("force", "whole", 70.0)]["formula"] == pytest.approx(4.68e-5, rel=5e-3)
    assert rows[("force", "whole", 3e3)]["formula"] == pytest.approx(2.15e-3, rel=5e-3)


def test_longer_window_tightens_the_formula():
    for ks in (70.0, 1e3):
        a = r2.study(ks, "hold", "whole", r2.T_SHORT)["ratio"]
        b = r2.study(ks, "hold", "whole", r2.T_LONG)["ratio"]
        assert abs(b - 1) < 0.011 and abs(b - 1) < abs(a - 1)


def test_formula_fails_for_the_rotor_of_soft_designs(rows):
    for task in r2.TASKS:
        for ks in (70.0, 200.0, 1e3, 3e3):
            assert not np.isfinite(rows[(task, "rotor", ks)]["exact"])
        for ks in STIFF:
            assert rows[(task, "rotor", ks)]["ratio"] == pytest.approx(1.0, abs=0.08)
    assert rows[("hold", "rotor", 70.0)]["formula"] > 1.0       # more than the uncontrolled cost
    assert rows[("hold", "rotor", 1e4)]["ratio"] == pytest.approx(1.074, abs=0.005)
    # with 340 ms the rotor of SEA 1000 is enough for the hold task
    r = r2.study(1e3, "hold", "rotor", r2.T_LONG)
    assert r["ratio"] == pytest.approx(0.992, abs=0.005)


def test_whole_body_worst_direction_follows_the_task(rows):
    for task in r2.TASKS:
        for ks in D:
            r = rows[(task, "whole", ks)]
            assert r["cos_most_sensitive"] > 0.98
            assert r["share"] > 0.72
    # where the two candidates differ, the body's least-resolved direction loses
    for ks in (70.0, 200.0):
        assert rows[("force", "whole", ks)]["cos_least_resolved"] < 0.68


def test_rotor_worst_direction_follows_the_body_when_it_is_lopsided(rows):
    for task in r2.TASKS:
        for ks in (70.0, 200.0, 1e3):
            r = rows[(task, "rotor", ks)]
            assert r["anisotropy_F"] > 9.0
            assert r["cos_least_resolved"] > 0.97 and r["cos_most_sensitive"] < 0.83
            assert abs(r["direction"][1]) > 0.98                # the damping axis
    r = rows[("force", "rotor", 1e5)]                           # stiff SEA: the task wins
    assert r["cos_least_resolved"] < 0.4 and r["cos_most_sensitive"] > 0.95


def test_worst_direction_on_a_made_up_pair():
    H, F = np.diag([1.0, 4.0]), np.diag([1.0, 100.0])
    w = r2.worst_direction(H, F)
    assert np.allclose(w["mu"], [1.0, 0.04]) and np.allclose(np.abs(w["direction"]), [1, 0])
    assert w["cos_least_resolved"] == pytest.approx(1.0) and w["cos_most_sensitive"] < 1e-12
    assert r2.quadratic_regret(H, F) == pytest.approx(0.52)


def test_rankings():
    hold = [n for n, _ in r2.rank_designs("hold", "whole")]
    force = [n for n, _ in r2.rank_designs("force", "whole")]
    assert hold == ["SEA 70", "SEA 200", "SEA 100000", "rigid", "SEA 10000", "SEA 1000",
                    "SEA 3000"]
    assert force == ["SEA 70", "SEA 200", "SEA 10000", "SEA 100000", "rigid", "SEA 1000",
                     "SEA 3000"]
    stiff_first = ["rigid", "SEA 100000", "SEA 10000", "SEA 3000", "SEA 1000", "SEA 200",
                   "SEA 70"]
    for task in r2.TASKS:
        assert [n for n, _ in r2.rank_designs(task, "rotor")] == stiff_first


def test_force_task_changes_the_regret_by_design(rows):
    change = {ks: rows[("force", "whole", ks)]["formula"] / rows[("hold", "whole", ks)]["formula"]
              for ks in D}
    assert change[None] == pytest.approx(1.36, abs=0.01)
    assert change[1e5] == pytest.approx(1.34, abs=0.01)
    assert change[70.0] == pytest.approx(0.42, abs=0.01)
    assert change[1e4] == pytest.approx(0.59, abs=0.01)
    assert change[1e3] == pytest.approx(0.98, abs=0.01)
    assert rows[("hold", "whole", 70.0)]["J0"] > 0.99            # control barely helps there


def test_white_disturbance_costs_the_riccati_form():
    for ks in (None, 1e3):
        for task in r2.TASKS:
            d = r2.disturbance_identity(ks, task)
            assert d["riccati"] == pytest.approx(d["lyapunov"], rel=1e-8)
            assert d["thermal"] == pytest.approx(d["direct"], rel=1e-8)
    assert r2.disturbance_identity(None)["riccati"] == pytest.approx(3.29e-4, rel=5e-3)
    assert r2.disturbance_identity(1e3)["riccati"] == pytest.approx(5.91e-4, rel=5e-3)


def test_reading_gain_identity_and_bounds():
    want = {(None, "whole"): 0.0461, (None, "rotor"): 0.0462, (1e3, "whole"): 0.0461,
            (1e3, "rotor"): 0.220}
    for (ks, part), frac in want.items():
        g = r2.reading_gain(ks, part, n_mc=20000)
        assert np.allclose(g["snr"], g["snr_reference"], rtol=1e-8, atol=1e-10)
        assert g["read"] == pytest.approx(g["read_direct"], rel=1e-9)
        assert g["read_mc"] == pytest.approx(g["read"], rel=0.03)
        assert g["lower"] <= g["fraction"] <= g["upper"]
        assert g["fraction"] == pytest.approx(frac, abs=1e-3)
    g = r2.reading_gain(1e3, "rotor")
    assert g["lower"] == pytest.approx(0.096, abs=1e-3) and g["upper"] == pytest.approx(0.431, abs=1e-3)


def test_open_loop_curvature_peaks_at_the_ground_resonance():
    wn = r2.natural_frequencies(None)[0]
    assert wn == pytest.approx(500.0)
    w = np.linspace(100.0, 1000.0, 9001)
    H = r2.open_loop_curvature(None, w)
    assert w[H[:, 0, 0].argmax()] == pytest.approx(488.6, abs=0.2)
    assert H[:, 0, 0].max() == pytest.approx(22.7, abs=0.05)
    Hn = r2.open_loop_curvature(None, [wn, 0.25 * wn, 2 * wn])
    assert Hn[0, 0, 0] == pytest.approx(2 * (1e4 / (500.0 * 6.0)) ** 2, rel=1e-6)   # 22.2
    assert Hn[0, 1, 1] == pytest.approx(2.0, rel=1e-6)
    assert Hn[1, 0, 0] == pytest.approx(2.26, abs=0.01) and Hn[2, 0, 0] == pytest.approx(0.214, abs=1e-3)


def test_open_loop_stiffness_and_damping_errors_do_not_interact():
    b_over_k = 600.0 / 1e6
    for ks in (None, 70.0, 1e3):
        w = np.array([50.0, 300.0, 600.0, 1500.0])
        H = r2.open_loop_curvature(ks, w)
        assert np.all(np.abs(H[:, 0, 1]) < 1e-6 * H[:, 0, 0])
        assert np.allclose(H[:, 1, 1], (w * b_over_k) ** 2 * H[:, 0, 0], rtol=1e-6)


def test_open_loop_soft_sea_feels_the_ground_at_its_second_mode():
    wn = r2.natural_frequencies(70.0)
    assert wn == pytest.approx([83.4, 579.4], abs=0.1)
    H = r2.open_loop_curvature(70.0, wn)
    assert H[0, 0, 0] == pytest.approx(2.11, abs=0.01) and H[1, 0, 0] == pytest.approx(15.6, abs=0.1)


def test_open_loop_quadratic_form_against_exact():
    d = np.array([0.02, 0.05])
    for w in (200.0, 500.0):
        H = r2.open_loop_curvature(None, [w])[0]
        assert r2.open_loop_regret(None, w, d) == pytest.approx(0.5 * d @ H @ d, rel=0.08)


def test_tables_of_the_note(rows):
    table = {
        ("hold", "whole"): dict(
            formula=[8.572e-4, 1.113e-4, 4.385e-4, 2.044e-3, 3.124e-3, 1.175e-3, 8.125e-4],
            ratio=[1.000, 1.037, 1.023, 1.038, 0.992, 1.003, 0.999],
            share=[0.934, 0.891, 0.876, 0.724, 0.904, 0.904, 0.936],
            cos_least_resolved=[0.974, 0.901, 0.889, 0.931, 0.976, 1.000, 0.968],
            cos_most_sensitive=[1.000, 0.994, 0.994, 0.990, 0.998, 1.000, 0.998]),
        ("force", "whole"): dict(
            formula=[1.168e-3, 4.683e-5, 1.868e-4, 2.001e-3, 2.152e-3, 6.930e-4, 1.087e-3],
            ratio=[0.996, 1.035, 1.023, 0.996, 1.015, 1.014, 0.996],
            share=[0.982, 0.966, 0.976, 0.993, 0.983, 0.934, 0.977],
            cos_least_resolved=[0.952, 0.669, 0.645, 0.887, 0.959, 0.984, 0.978],
            cos_most_sensitive=[1.000, 0.994, 0.994, 0.995, 0.998, 0.999, 0.999]),
        ("hold", "rotor"): dict(
            formula=[8.572e-4, 2.631, 1.466, 0.2009, 2.594e-2, 4.064e-3, 1.661e-3],
            cos_least_resolved=[0.974, 0.994, 0.996, 0.999, 0.988, 0.984, 0.943],
            cos_most_sensitive=[1.000, 0.676, 0.703, 0.396, 0.252, 0.384, 0.743]),
        ("force", "rotor"): dict(
            formula=[1.168e-3, 1.632, 0.8683, 0.1181, 1.214e-2, 1.747e-3, 1.271e-3],
            cos_least_resolved=[0.952, 0.996, 0.997, 0.979, 0.900, 0.591, 0.355],
            cos_most_sensitive=[1.000, 0.816, 0.820, 0.589, 0.583, 0.815, 0.959]),
    }
    for (task, part), cols in table.items():
        for name, vals in cols.items():
            got = [rows[(task, part, ks)][name] for ks in D]
            if name == "formula":
                assert got == pytest.approx(vals, rel=2e-3)
            else:
                assert got == pytest.approx(vals, abs=2e-3)
    J0 = [rows[("hold", "whole", ks)]["J0"] for ks in D]
    assert J0 == pytest.approx([0.395, 0.992, 0.970, 0.808, 0.593, 0.421, 0.392], abs=1e-3)
    aF = [rows[("hold", "rotor", ks)]["anisotropy_F"] for ks in D]
    assert aF[1] == pytest.approx(9.6, abs=0.1) and aF[3] == pytest.approx(10.3, abs=0.1)
    aW = [rows[("hold", "whole", ks)]["anisotropy_F"] for ks in D]
    assert aW[0] == pytest.approx(1.11, abs=0.01) and max(aW) == pytest.approx(1.25, abs=0.01)
    aH = [rows[("hold", "whole", ks)]["anisotropy_H"] for ks in D]
    assert min(aH) > 2.2
