"""Pins every number of notes/2026-12-18-contact-bodies.qmd (threads T12, T5).

The studies are cached in `contact_study`, so each is computed once per test session.
Seeds are fixed; tolerances allow for small platform differences only."""
import numpy as np
import pytest

from mibook.bench import contact_study as C
from mibook.bench import make

A = dict(abs=0.02)


def _row(s, i, key):
    return s[key][i]


# -- hopper --------------------------------------------------------------------------------

def test_hop_matches_the_registered_hopper_on_flat_ground():
    """The local integrator with ground height 0 is the registered model: same height at
    the two read times as `Hopper.simulate` (same step, same rule)."""
    for leg in ("musfib", "muslin"):
        ref = make("hopper", actuator=leg).simulate(T=0.31, dt=2e-4)
        out = C._hop(leg, np.zeros(1), 0.30, 2e-4, {"a": 1000, "b": 1500})
        # simulate stores y after the update of step k; _hop reads before it
        assert out["a"][0, 0] == pytest.approx(ref["y"][999, 0], abs=1e-9)
        assert out["b"][0, 0] == pytest.approx(ref["y"][1499, 0], abs=1e-9)
        assert out["a"][2, 0] == 1 and out["b"][2, 0] == 1             # both in stance


HOP = {
    "musfib": dict(ksg=[0.40, 1.49, 3.02, 3.94, 4.78, 4.84],
                   lmmse=[0.42, 1.52, 3.11, 3.35, 2.14, 0.89],
                   air=[0, 0, 0, 0.010, 0.122, 0.334]),
    "muslin": dict(ksg=[0.29, 1.25, 2.71, 3.66, 4.51, 4.63],
                   lmmse=[0.31, 1.27, 2.73, 2.65, 1.78, 1.16],
                   air=[0, 0, 0.001, 0.041, 0.184, 0.381]),
    "spring": dict(ksg=[0.14, 0.85, 2.31, 3.25, 4.17, 4.90],
                   lmmse=[0.16, 0.86, 2.34, 3.18, 2.54, 1.50],
                   air=[0, 0, 0, 0, 0.001, 0.095]),
}


@pytest.mark.parametrize("leg", C.LEGS)
def test_hopper_table(leg):
    s = C.hopper_study(leg)
    assert s["levels"].tolist() == [0.001, 0.003, 0.01, 0.02, 0.04, 0.08]
    np.testing.assert_allclose(s["ksg"], HOP[leg]["ksg"], atol=0.02)
    np.testing.assert_allclose(s["lmmse"], HOP[leg]["lmmse"], atol=0.02)
    np.testing.assert_allclose(s["air"], HOP[leg]["air"], atol=0.003)
    assert s["ksg_se"].max() < 0.035 and s["lmmse_se"].max() < 0.11
    # no gap beyond 0.1 bits up to a spread of 1 cm
    assert np.all(np.abs(s["gap"][:3]) < 0.1)
    # the linear estimate falls as the spread grows past 2 cm; the KSG estimate keeps rising
    assert s["lmmse"][5] < s["lmmse"][4] < s["lmmse"][3]
    assert np.all(np.diff(s["ksg"]) > 0)


def test_hopper_gaps_and_r2():
    mf, ml, sp = (C.hopper_study(leg) for leg in C.LEGS)
    assert mf["gap"][2:] == pytest.approx([-0.10, 0.59, 2.64, 3.95], **A)
    assert ml["gap"][2:] == pytest.approx([-0.02, 1.00, 2.73, 3.46], **A)
    assert sp["gap"][2:] == pytest.approx([-0.02, 0.07, 1.63, 3.40], **A)
    assert ml["gap"][:2] == pytest.approx([-0.015, -0.017], abs=0.004)
    assert sp["gap"][:2] == pytest.approx([-0.025, -0.012], abs=0.004)
    assert mf["gap_se"][3] == pytest.approx(0.11, abs=0.01)
    assert ml["gap_se"][3] == pytest.approx(0.07, abs=0.01)
    assert sp["gap_se"][3] == pytest.approx(0.05, abs=0.01)
    assert max(mf["gap_se"][4:].max(), ml["gap_se"][4:].max(), sp["gap_se"][4:].max()) < 0.08
    # the negative gap of the muscle-fibre leg at 1 cm is the estimator's bias at 3 bits
    assert mf["gap"][2] < -3 * mf["gap_se"][2]
    assert mf["r2"] == pytest.approx([0.44, 0.88, 0.987, 0.990, 0.948, 0.71], abs=0.006)
    assert mf["r2_ksg"] == pytest.approx([0.43, 0.87, 0.985, 0.996, 0.999, 0.999], abs=0.006)


def test_hopper_ranking_of_leg_models():
    rk = C.hopper_ranking()
    # nearest neighbour: muscle fibre > linearized muscle > spring up to 4 cm, spring first at 8 cm
    assert all(r == ["musfib", "muslin", "spring"] for r in rk["ksg"][:5])
    assert rk["ksg"][5] == ["spring", "musfib", "muslin"]
    # linear estimate: same order up to 1 cm, then it changes at every level
    assert all(r == ["musfib", "muslin", "spring"] for r in rk["lmmse"][:3])
    assert rk["lmmse"][3] == ["musfib", "spring", "muslin"]
    assert rk["lmmse"][4] == ["spring", "musfib", "muslin"]
    assert rk["lmmse"][5] == ["spring", "muslin", "musfib"]
    # the differences that the ranking statements rest on exceed 3 standard errors
    st = {leg: C.hopper_study(leg) for leg in C.LEGS}
    for i in range(5):
        for a, b in (("musfib", "muslin"), ("muslin", "spring")):
            d = st[a]["ksg"][i] - st[b]["ksg"][i]
            assert d > 3 * np.hypot(st[a]["ksg_se"][i], st[b]["ksg_se"][i])
    assert st["spring"]["ksg"][5] - st["musfib"]["ksg"][5] == pytest.approx(0.06, **A)


def test_hopper_morphological_computation():
    mc = {leg: C.hopper_mc(leg) for leg in C.LEGS}
    assert mc["musfib"]["mc"] == pytest.approx(2.13, **A)
    assert mc["muslin"]["mc"] == pytest.approx(1.26, **A)
    assert mc["spring"]["mc"] == pytest.approx(2.37, **A)
    assert mc["musfib"]["mi"] == pytest.approx(3.19, **A)
    assert mc["muslin"]["mi"] == pytest.approx(2.64, **A)
    assert mc["spring"]["mi"] == pytest.approx(2.95, **A)
    assert max(m[key] for m in mc.values() for key in ("mc_se", "mi_se")) < 0.035
    assert C.hopper_ranking()["mc"] == ["spring", "musfib", "muslin"]
    # conditioning on the action can only be estimated to remove information here
    assert all(m["mc"] < m["mi"] for m in mc.values())


# -- walker --------------------------------------------------------------------------------

def test_walker_stride_matches_the_reference_solver():
    w = make("walker", gamma=0.009)
    q0 = w.fixed_point()
    gs = np.array([0.0026, 0.009, 0.013, 0.0145, 0.0165])
    q = q0[:, None] * np.ones((1, len(gs)))
    for _ in range(9):
        q, tau = C.walker_stride(q, gs)
    for i, g in enumerate(gs):
        ref = make("walker", gamma=float(g)).walk(q0, 9)[-1]
        if np.isfinite(ref[0]):
            np.testing.assert_allclose(q[:, i], ref, atol=1e-6)
        else:
            assert not np.isfinite(q[0, i])
    assert not np.isfinite(q[0, 3]) and np.isfinite(q[0, 4])          # 0.0145 falls, 0.0165 walks
    np.testing.assert_allclose(q[:, 1], q0, atol=1e-7)                 # the gait is a fixed point


def test_walker_walk_range():
    r = C.walker_walk_range()
    assert r["fall_below"] == pytest.approx(0.0020, abs=1e-4)
    assert r["fall_above"] == pytest.approx(0.0144, abs=1e-4)
    assert r["fall_above"] < C.GAMMA_PD


def test_walker_table():
    s = C.walker_study()
    assert s["levels"].tolist() == [0.0001, 0.0003, 0.001, 0.002, 0.003]
    assert s["ksg"] == pytest.approx([0.05, 0.42, 1.66, 2.63, 3.09], **A)
    assert s["lmmse"] == pytest.approx([0.04, 0.41, 1.66, 2.18, 0.89], **A)
    assert s["gap"] == pytest.approx([0.00, 0.01, 0.00, 0.44, 2.20], **A)
    assert s["gap_se"].max() < 0.045 and s["ksg_se"].max() < 0.03
    assert s["fell"] == pytest.approx([0, 0, 0, 0.004, 0.046], abs=0.002)
    assert s["r2"] == pytest.approx([0.06, 0.43, 0.90, 0.95, 0.71], abs=0.01)
    assert s["r2_ksg"] == pytest.approx([0.06, 0.44, 0.90, 0.974, 0.986], abs=0.01)
    assert s["ksg_odd"] == pytest.approx([0.07, 0.49, 1.68, 2.59, 3.10], **A)
    assert s["lmmse_odd"] == pytest.approx([0.06, 0.47, 1.67, 2.11, 1.02], **A)


def test_walker_information_does_not_rise_near_the_bifurcation():
    s = C.walker_nominal_study()
    assert s["levels"].tolist() == [0.004, 0.009, 0.012, 0.014, 0.0148]
    assert s["eig"] == pytest.approx([0.23, -0.19, -0.42, -0.70, -0.93], abs=0.01)
    assert s["ksg"] == pytest.approx([0.88, 0.41, 0.38, 0.28, 0.43], **A)
    assert s["lmmse"] == pytest.approx([0.88, 0.43, 0.37, 0.25, 0.41], **A)
    assert s["ksg_odd"] == pytest.approx([0.93, 0.43, 0.32, 0.37, 0.25], **A)
    assert s["lmmse_odd"] == pytest.approx([0.91, 0.44, 0.31, 0.34, 0.26], **A)
    assert max(s["ksg_se"].max(), s["ksg_odd_se"].max(), s["lmmse_se"].max(),
               s["lmmse_odd_se"].max()) < 0.035
    # no rise: both steps hold less at 0.0148 than at 0.004, by many standard errors
    for key in ("ksg", "ksg_odd"):
        assert s[key][0] - s[key][4] > 10 * np.hypot(s[key + "_se"][0], s[key + "_se"][4])
    # the linear estimate stays accurate: no gap beyond 0.03 bits or 2 standard errors
    for g, se in ((s["gap"], s["gap_se"]), (s["gap_odd"], s["gap_odd_se"])):
        assert np.all(np.abs(g) < 0.035) and np.all(np.abs(g) < 2 * se)
    # near the threshold successive steps differ: step 8 above step 9 at 0.0148, below at 0.014
    assert s["ksg"][4] - s["ksg_odd"][4] > 5 * np.hypot(s["ksg_se"][4], s["ksg_odd_se"][4])
    assert s["ksg_odd"][3] - s["ksg"][3] > 3 * np.hypot(s["ksg_se"][3], s["ksg_odd_se"][3])
    assert np.all(s["fell"] == 0)


# -- all four ------------------------------------------------------------------------------

def test_side_by_side():
    t = C.side_by_side()
    exp = {"lattice": (0.5, 1.0, 0.64, 0.0, 0.015), "wheel": (0.0002, 0.0005, 0.14, 0.12, 0.17),
           "hopper": (0.01, 0.02, 0.59, 0.0, 0.010), "walker": (0.001, 0.002, 0.44, 0.0, 0.004)}
    for name, (lo, hi, gap, e0, e1) in exp.items():
        r = t[name]
        assert (r["below"], r["above"]) == (lo, hi)
        assert r["gap"] == pytest.approx(gap, **A)
        assert r["gap"] - 0.1 > r["gap_se"]
        assert r["event_below"] == pytest.approx(e0, abs=0.005)
        assert r["event_above"] == pytest.approx(e1, abs=0.005)
    assert t["wheel"]["gap_se"] == pytest.approx(0.03, abs=0.01)
