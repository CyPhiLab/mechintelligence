"""Checks for notes/2026-12-18-next-state.qmd: one table for the measures about the body's
own next state."""
import numpy as np
import pytest

from mibook.bench import approaches as ap
from mibook.bench import compare_all as ca
from mibook.bench import compare_state as cs
from mibook.bench import make


@pytest.fixture(scope="module")
def res():
    return cs.run()


@pytest.fixture(scope="module")
def ident(res):
    return cs.identities(res)


@pytest.fixture(scope="module")
def pairs(res):
    return ca.pair_summary(res)["pairs"]


@pytest.fixture(scope="module")
def sea_scaling():
    return cs.dt_scaling(make("sea", ks=1e3), [1 / 4000.0 / 4 ** n for n in range(6)])


def test_families_and_sizes(res):
    sizes = {f: len(r["rows"]) for f, r in res.items()}
    assert sizes == {"legs, rotor": 7, "legs, link": 6, "network": 14, "vibrissa": 7,
                     "gull states": 4, "gull wings": 6}


def test_matches_existing_functions_on_a_leg():
    """state_measures gives the numbers of information_leak and sv_coordinate_pairs."""
    body, fs = make("sea", ks=1e3), 4000.0
    m = cs.state_measures(body, fs, range(4))
    pr = ap.sv_coordinate_pairs(body, fs)
    for i in range(4):
        lk = ap.information_leak(body, [i], i, fs)
        assert m["total"][i] == pytest.approx(lk["total"], abs=1e-8)
        assert m["leak"][i] == pytest.approx(lk["leak"], abs=1e-8)
        assert m["te_in"][i] == pytest.approx(pr["cond_te"][pr["dst"] == i].sum(), abs=1e-8)
        assert m["sv_in"][i] == pytest.approx(pr["transfer"][pr["dst"] == i].sum(), abs=1e-8)
        assert m["te_out"][i] == pytest.approx(pr["cond_te"][pr["src"] == i].sum(), abs=1e-8)
        assert m["sv_out"][i] == pytest.approx(pr["transfer"][pr["src"] == i].sum(), abs=1e-8)


def test_vibrissa_needs_the_closed_form_covariance():
    v = make("vibrissa")
    import scipy.linalg as sla
    from dataclasses import replace
    P = sla.solve_continuous_lyapunov(v.A, -v.GG)   # the general solver, as used before
    s = v.discretize(1 / 4000.0)
    assert cs.stationarity_gap(replace(s, P=0.5 * (P + P.T))) > 0.5
    assert cs.stationarity_gap(s) < 1e-8             # the engine now uses the closed form
    assert cs.stationarity_gap(cs.sampled(v, 1 / 4000.0)) < 1e-8
    for body, fs in ((make("sea", ks=1e3), 4000.0), (make("hauser_linear"), 50.0)):
        assert cs.stationarity_gap(body.discretize(1 / fs)) < 1e-9


def test_table_values(res):
    g = res["gull states"]["rows"]
    assert g["speed"]["own"] == pytest.approx(3.44, abs=0.01)
    assert g["speed"]["leak"] == pytest.approx(0.0031, abs=1e-4)
    assert g["pitch"]["own"] == pytest.approx(5.25, abs=0.01)
    assert g["pitch"]["leak"] == pytest.approx(5.19, abs=0.01)
    assert g["pitch"]["total"] == pytest.approx(10.45, abs=0.01)
    assert g["angle_of_attack"]["total"] == pytest.approx(1.10, abs=0.01)
    assert g["angle_of_attack"]["bits"] == pytest.approx(191, abs=1)
    assert g["speed"]["bits"] == pytest.approx(84, abs=1)
    rot = res["legs, rotor"]["rows"]
    assert rot["SEA 70"]["mcw"] == pytest.approx(22.2, abs=0.05)
    assert rot["SEA 100000"]["mcw"] == pytest.approx(12.0, abs=0.05)
    assert rot["SEA 100000"]["sv_out"] == pytest.approx(-2.47, abs=0.01)
    assert rot["SEA 100000"]["te_out"] == pytest.approx(1.58, abs=0.01)
    vib = res["vibrissa"]["rows"]
    assert vib["dof15"]["te_in"] == pytest.approx(6.76, abs=0.01)
    assert vib["dof15"]["leak"] == pytest.approx(2.29, abs=0.01)
    assert vib["dof15"]["sv_in"] == pytest.approx(-0.32, abs=0.01)


# -- question 1: groups --------------------------------------------------------------------

def test_no_group_at_the_rule_of_the_input_table(res):
    assert cs.groups(res) == []
    assert cs.groups(res, 0.8) == [["own", "total", "ee", "mcw"]]


def test_closest_pairs(res, pairs):
    top = cs.closest_pairs(res, 3)
    assert top[0][:2] == ("ee", "mcw") and top[0][2] == pytest.approx(0.893, abs=1e-3)
    assert top[0][3] == 3
    v = pairs[("total", "ee")]
    assert len(v) == 6 and min(v.values()) == pytest.approx(0.829, abs=1e-3)
    assert min(v, key=v.get) == "gull wings"
    assert sorted(v.values())[1] == pytest.approx(0.974, abs=1e-3)


def test_leak_and_its_two_sums_agree_in_five_families_of_six(pairs):
    a = pairs[("leak", "te_in")]
    assert a["legs, link"] == pytest.approx(0.143, abs=1e-3)
    assert min(x for f, x in a.items() if f != "legs, link") == pytest.approx(0.987, abs=1e-3)
    b = pairs[("leak", "sv_in")]
    assert b["vibrissa"] == pytest.approx(-0.179, abs=1e-3)
    assert min(x for f, x in b.items() if f != "vibrissa") == pytest.approx(0.996, abs=1e-3)


def test_own_and_total_part_ways_on_the_network(pairs):
    assert pairs[("own", "total")]["network"] == pytest.approx(0.446, abs=1e-3)
    assert pairs[("own", "ee")]["network"] == pytest.approx(0.367, abs=1e-3)


def test_two_outgoing_sums_oppose_each_other(pairs):
    v = pairs[("te_out", "sv_out")]
    assert v["legs, link"] == pytest.approx(-1.0)
    assert v["network"] == pytest.approx(-0.842, abs=1e-3)
    assert v["gull wings"] == pytest.approx(0.829, abs=1e-3)


# -- question 2: identities ----------------------------------------------------------------

def test_chain_rule_total_is_own_plus_leak(ident):
    assert ident["chain"] < 1e-8


def test_leak_is_sinha_vaidya_transfer_from_all_others_at_once(ident):
    assert ident["leak_sv"] < 1e-8


def test_two_state_body_all_three_equal(ident):
    assert ident["two_state"] < 1e-9


def test_sums_of_pair_transfers_are_not_the_leak(ident):
    lo, hi = ident["te_minus_leak"]
    assert lo == pytest.approx(-0.083, abs=2e-3) and hi == pytest.approx(5.0, abs=0.01)
    lo, hi = ident["sv_minus_leak"]
    assert lo == pytest.approx(-4.67, abs=0.01)
    assert hi < 1e-9                      # checked numerically: never above the leak here


def test_mcw_is_sum_of_totals_minus_total_correlations(ident):
    assert ident["mcw_split"] < 1e-7
    p = cs.predictability(make("sea", ks=1e3), 1 / 4000.0)
    assert p["formula"] == pytest.approx(18.40, abs=0.01)
    assert p["sum_total"] == pytest.approx(16.38, abs=0.01)
    assert p["tc_state"] == pytest.approx(0.07, abs=0.01)
    assert p["tc_noise"] == pytest.approx(2.09, abs=0.01)


def test_mcw_three_ways(ident):
    a, b, c = ident["mcw_three"]
    assert a == pytest.approx(b, abs=1e-8) and a == pytest.approx(c, abs=1e-6)


def test_excess_entropy_relations(ident):
    assert ident["ee1_own"] < 1e-9
    assert ident["ee_minus_own"][0] > 0                       # a longer window holds more
    lo, hi = ident["ee_minus_total"]
    assert lo == pytest.approx(-2.0, abs=0.01) and hi == pytest.approx(3.29, abs=0.01)


# -- question 3: the limit of a small time step ---------------------------------------------

def test_predictability_formula_equals_direct_mutual_information():
    for body, fs in ((make("sea", ks=1e3), 4000.0), (make("gull_glider"), 100.0),
                     (make("rigid"), 4000.0)):
        p = cs.predictability(body, 1 / fs)
        assert p["formula"] == pytest.approx(p["direct"], abs=1e-7)


def test_slopes_on_the_leg(sea_scaling):
    """Coordinates 0, 1 are positions and 2, 3 velocities. Bits per doubling of the rate."""
    s = sea_scaling["slope"]
    np.testing.assert_allclose(s["mcw"], 4.0, atol=0.01)
    np.testing.assert_allclose(s["total"], [1.5, 1.5, 0.5, 0.5], atol=0.01)
    np.testing.assert_allclose(s["own"], [1.0, 1.0, 0.5, 0.5], atol=0.01)
    np.testing.assert_allclose(s["leak"], [0.5, 0.5, 0.0, 0.0], atol=0.01)
    np.testing.assert_allclose(s["te_in"], [0.5, 0.5, 0.0, 0.0], atol=0.01)
    np.testing.assert_allclose(s["sv_in"], [0.5, 0.5, 0.0, 0.0], atol=0.01)
    np.testing.assert_allclose(s["te_out"], [0.0, 0.0, 0.5, 0.5], atol=0.01)
    np.testing.assert_allclose(s["sv_out"], [0.0, 0.0, 0.5, 0.5], atol=0.01)
    np.testing.assert_allclose(s["ee"], [2.0, 2.0, 0.5, 0.5], atol=0.01)


def test_vanishing_measures_have_finite_rates(sea_scaling):
    r, rate, v, dts = (sea_scaling[k] for k in ("ratio", "rate", "values", "dts"))
    np.testing.assert_allclose(r["leak"][2:], 0.5, atol=0.005)
    np.testing.assert_allclose(r["te_in"][2:], 0.5, atol=0.005)
    np.testing.assert_allclose(r["sv_out"][:2], 0.5, atol=0.005)
    np.testing.assert_allclose(rate["leak"][2:], [600, 578], atol=1)
    np.testing.assert_allclose(rate["te_in"][2:], [655, 630], atol=1)
    np.testing.assert_allclose(rate["sv_in"][2:], [481, 464], atol=1)
    prev = v["leak"][-2] / dts[-2]
    np.testing.assert_allclose(prev[2:], rate["leak"][2:], rtol=1e-3)
    # the leak fraction of a position falls slowly towards 1/3 and has not arrived
    assert 0.33 < v["frac"][-1][0] < v["frac"][0][0] < 0.5


def test_gull_whole_state_slope_is_three():
    sc = cs.dt_scaling(make("gull_glider"), [1 / 100.0 / 4 ** n for n in range(4)], coords=[0, 3])
    assert sc["slope"]["mcw"][0] == pytest.approx(3.0, abs=0.01)
    np.testing.assert_allclose(sc["slope"]["total"], [0.5, 1.5], atol=0.01)
    assert np.linalg.matrix_rank(make("gull_glider").GG) == 3


def test_gap_between_bodies_with_the_same_noise_converges():
    dts = [1 / 4000.0 / 4 ** n for n in range(4)]
    soft, stiff = make("sea", ks=70.0), make("sea", ks=1e5)
    gap = cs.mcw_gap(soft, stiff, dts)
    np.testing.assert_allclose(gap, [10.26, 10.44, 10.47, 10.48], atol=0.01)
    assert cs.mcw_gap_limit(soft, stiff) == pytest.approx(10.48, abs=0.005)
    assert cs.mcw_gap_limit(soft, stiff) == pytest.approx(gap[-1], abs=0.01)
    other = cs.mcw_gap(soft, make("rigid"), dts)
    np.testing.assert_allclose(np.diff(other), 4.0, atol=0.02)   # 2 bits per doubling


# -- question 4: relation to the bits about the input ---------------------------------------

def test_no_next_state_measure_tracks_the_input_bits(res):
    t = cs.tracks_input(res)
    for m, v in t.items():
        if len(v) >= 2:
            assert min(v.values()) < 0.5, m
    assert t["own"]["vibrissa"] == pytest.approx(1.0)
    assert t["own"]["gull wings"] == pytest.approx(-1.0)
    assert t["own"]["legs, rotor"] == pytest.approx(-0.893, abs=1e-3)
    assert abs(t["own"]["network"]) < 0.05
    assert t["mcw"]["legs, rotor"] == pytest.approx(-1.0)
    assert max(t["mcw"].values()) == pytest.approx(-0.429, abs=1e-3)
    assert max(t["te_out"].values()) == pytest.approx(0.679, abs=1e-3)
    assert t["te_out"]["gull wings"] == pytest.approx(-0.829, abs=1e-3)
    assert set(t["fte"]) == {"legs, link", "network"}
    assert max(t["fte"].values()) == pytest.approx(0.429, abs=1e-3)


def test_table_of_correlations_with_the_input_bits(res):
    fams = ["legs, rotor", "legs, link", "network", "vibrissa", "gull states", "gull wings"]
    want = {
        "own": [-0.89, None, -0.03, 1.0, -0.4, -1.0],
        "total": [-0.89, -0.43, -0.29, 1.0, -0.2, -1.0],
        "leak": [-0.89, -0.43, -0.06, 0.96, 0.4, -0.37],
        "frac": [0.61, -0.43, -0.02, -1.0, 0.4, 1.0],
        "te_in": [-0.89, 0.43, -0.10, 0.96, 0.4, -0.37],
        "sv_in": [-0.89, -0.43, -0.07, -0.11, 0.4, -0.37],
        "te_out": [0.64, 0.43, 0.46, 0.68, 0.0, -0.83],
        "sv_out": [0.11, -0.43, -0.64, -1.0, 0.4, -1.0],
        "ee": [-0.89, -0.43, -0.30, 1.0, -0.2, -0.83],
        "mcw": [-1.0, -0.43, None, None, None, -0.83],
        "fte": [None, 0.43, 0.20, None, None, None],
    }
    t = cs.tracks_input(res)
    for m, row in want.items():
        for f, w in zip(fams, row):
            if w is None:
                assert f not in t[m], (m, f)
            else:
                assert t[m][f] == pytest.approx(w, abs=0.006), (m, f)
