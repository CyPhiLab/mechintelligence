"""Thread T13: redundant, unique and synergistic information in a body."""
import numpy as np
import pytest

from mibook.bench import approaches as ap
from mibook.bench import compare, make
from mibook.bench import decomposition as dc


@pytest.fixture(scope="module")
def fams():
    return {f.name: f for f in compare.families()}


@pytest.fixture(scope="module")
def pids(fams):
    return {name: {r["label"]: r for r in dc.family_pid(f)} for name, f in fams.items()}


def _random_two_readings(rng):
    g1, g2 = rng.normal(size=2) * 2
    v1, v2 = rng.uniform(0.2, 3.0, size=2)
    c = rng.uniform(-0.95, 0.95)
    return g1, g2, v1, v2, c


# -- The decompositions side by side -------------------------------------------------------

def test_imin_equals_min_mi_and_surd_on_a_scalar_gaussian_target():
    """Scalar Gaussian target, two Gaussian sources (scalar or vector): Williams and Beer's
    I_min by quadrature equals min(I1, I2), and SURD's four terms equal the MMI terms."""
    rng = np.random.default_rng(0)
    for trial in range(40):
        n = 5
        M = rng.normal(size=(n, n))
        S = M @ M.T + 0.1 * np.eye(n)
        groups = ([0], [1], [2]) if trial % 2 else ([0], [1, 2], [3, 4])
        m = dc.mmi_pid(S, groups)
        q = dc.imin_gaussian_quadrature(S, groups)
        for k in ("I1", "I2", "I12", "R", "U1", "U2", "Syn"):
            assert q[k] == pytest.approx(m[k], abs=1e-10)
            if k[0] != "I":
                assert q["surd_" + k] == pytest.approx(m[k], abs=1e-10)
        assert m["R"] + m["U1"] + m["U2"] + m["Syn"] == pytest.approx(m["I12"], abs=1e-12)


def test_surd_equals_williams_beer_for_two_sources_and_any_target():
    """With two sources SURD's terms are Williams and Beer's with I_min, also for a vector
    target, because the pair's specific information is never below a single source's."""
    rng = np.random.default_rng(1)
    for _ in range(10):
        M = rng.normal(size=(5, 5))
        S = M @ M.T + 0.1 * np.eye(5)
        q = dc.imin_gaussian_quadrature(S, ([0, 1], [2], [3, 4]), n_q=40)
        for k in ("R", "U1", "U2", "Syn"):
            assert q["surd_" + k] == pytest.approx(q[k], abs=1e-9)
        assert q["I12"] == pytest.approx(dc.mmi_pid(S, ([0, 1], [2], [3, 4]))["I12"], abs=1e-8)


def test_vector_target_separates_imin_from_min_mi():
    """T = (T1, T2), A1 = T1 + noise, A2 = T2 + noise, all independent with unit variance.
    MMI gives redundancy 0.5 bit; I_min (and SURD) give 1/2 - 1/(2 pi ln 2) = 0.2704 bit."""
    S = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 2, 0], [0, 1, 0, 2.0]])
    g = ([0, 1], [2], [3])
    m, q = dc.mmi_pid(S, g), dc.imin_gaussian_quadrature(S, g)
    assert (m["R"], m["Syn"]) == pytest.approx((0.5, 0.5), abs=1e-12)
    # exact value: E min(u1^2, u2^2) = 1 - 2 / pi for two independent standard normals
    exact = 0.5 - 1 / (2 * np.pi * np.log(2))
    assert exact == pytest.approx(0.2704, abs=1e-4)
    q = dc.imin_gaussian_quadrature(S, g, n_q=180)         # the minimum has a kink: slow
    assert q["R"] == pytest.approx(exact, abs=2e-3)
    assert q["U1"] == pytest.approx(0.5 - exact, abs=2e-3)
    assert q["Syn"] == pytest.approx(exact, abs=2e-3)
    assert q["surd_R"] == pytest.approx(q["R"], abs=1e-10)
    assert q["surd_Syn"] == pytest.approx(q["Syn"], abs=1e-10)


def test_three_sources_surd_and_the_lattice_differ_in_the_unique_term():
    """Leg, sources link angle (0), rotor angle (1), link rate (2). The lattice has 18 atoms
    that add up to the total. SURD's unique information of the best source is
    I0 - I1; the lattice atom {0} is I0 - I(1,2), and the difference sits in the atom
    {0}{12}, which SURD does not have."""
    L = dc.leg_lattice(1e3)
    mi, wb = L["mi"], L["wb"]
    assert len(wb) == 18 and len(dc.williams_beer_lattice(mi, 2)) == 4
    assert sum(wb.values()) == pytest.approx(mi[(0, 1, 2)], abs=1e-10)
    assert all(v > -1e-12 for v in wb.values())
    assert mi[(0, 1, 2)] == pytest.approx(2.2221, abs=1e-4)
    assert L["surd_R"][(0,)] == pytest.approx(mi[(0,)] - mi[(1,)], abs=1e-10)
    assert L["surd_R"][(0,)] == pytest.approx(1.4616, abs=1e-4)
    assert wb[((0,),)] == pytest.approx(mi[(0,)] - mi[(1, 2)], abs=1e-10)
    assert wb[((0,),)] == pytest.approx(1.4058, abs=1e-4)
    assert wb[((0,), (1, 2))] == pytest.approx(0.0558, abs=1e-4)
    assert wb[((0,), (1,), (2,))] == pytest.approx(L["surd_R"][(0, 1, 2)], abs=1e-10)
    assert wb[((0,), (1,), (2,))] == pytest.approx(0.1804, abs=1e-4)
    assert wb[((0,), (1,))] == pytest.approx(L["surd_R"][(0, 1)], abs=1e-10)
    assert wb[((0,), (1,))] == pytest.approx(0.5699, abs=1e-4)
    # the two totals of synergy agree: everything above the best single source
    assert sum(L["surd_S"].values()) == pytest.approx(mi[(0, 1, 2)] - mi[(0,)], abs=1e-10)
    assert sum(L["surd_S"].values()) == pytest.approx(0.0101, abs=1e-4)
    above = sum(v for k, v in wb.items() if all(len(A) > 1 for A in k))
    assert above == pytest.approx(0.0101, abs=1e-4)


# -- Two scalar parts ----------------------------------------------------------------------

def test_two_part_closed_form_matches_the_numerical_decomposition():
    rng = np.random.default_rng(2)
    for _ in range(300):
        g1, g2, v1, v2, c = _random_two_readings(rng)
        s1, s2, rho = g1 ** 2 / v1, g2 ** 2 / v2, c * np.sign(g1 * g2)
        f = dc.two_part_closed_form(s1, s2, rho)
        m = dc.mmi_pid(dc.two_reading_cov(g1, g2, v1, v2, c), ([0], [1], [2]))
        for k in ("I1", "I2", "I12", "R", "U1", "U2", "Syn", "pair"):
            assert f[k] == pytest.approx(m[k], abs=1e-10)
        assert f["Syn_formula"] == pytest.approx(m["Syn"], abs=1e-10)
        assert m["Syn"] >= -1e-12
        # net synergy exactly outside [rho_minus, rho_plus]
        outside = rho > f["rho_plus"] or rho < f["rho_minus"]
        assert (m["pair"] > 0) == outside
        assert -1 < f["rho_minus"] < 0 < f["rho_zero"] <= f["rho_plus"] <= 1 + 1e-12


def test_synergy_vanishes_only_when_the_weaker_reading_is_a_noisy_copy():
    f = dc.two_part_closed_form(1.0, 4.0, 0.5)             # rho = sqrt(s_w / s_b)
    assert f["rho_zero"] == pytest.approx(0.5)
    assert f["Syn"] == pytest.approx(0.0, abs=1e-12)
    # independent noises: synergy 1/2 log2(1 + s_w / (1 + s_b)), below the redundancy
    f0 = dc.two_part_closed_form(1.0, 4.0, 0.0)
    assert f0["Syn"] == pytest.approx(0.5 * np.log2(1 + 1.0 / 5.0), abs=1e-12)
    assert f0["Syn"] == pytest.approx(0.1315, abs=1e-4) and f0["R"] == pytest.approx(0.5)
    assert f0["pair"] < 0
    assert f0["rho_plus"] == pytest.approx(0.9250, abs=1e-4)
    assert f0["rho_minus"] == pytest.approx(-0.4805, abs=1e-4)
    # shared noise beyond rho_plus, or noise of the opposite sign: net synergy
    assert dc.two_part_closed_form(1.0, 4.0, 0.95)["pair"] == pytest.approx(0.2061, abs=1e-4)
    assert dc.two_part_closed_form(1.0, 4.0, -0.6)["pair"] == pytest.approx(0.1646, abs=1e-4)
    # the noise-measuring part: s_w -> 0, Syn = 1/2 log2(1 + rho^2 s_b / ((1 - rho^2)(1 + s_b)))
    f1 = dc.two_part_closed_form(1e-12, 4.0, 0.9)
    assert f1["Syn"] == pytest.approx(0.5 * np.log2(1 + 0.81 * 4 / (0.19 * 5)), abs=1e-5)


def test_static_body_contact_coordinate_leaves_no_synergy():
    """Constant force at coordinate c, one snapshot in thermal equilibrium. The noise
    correlation of any coordinate j with c is exactly sqrt(s_j / s_c), so pairs with the
    contact coordinate have zero synergy; other pairs have some."""
    rng = np.random.default_rng(4)
    for _ in range(20):
        n, c = 5, 0
        M = rng.normal(size=(n, n))
        K = M @ M.T + 0.5 * np.eye(n)
        J = np.eye(n)[c]
        S = dc.static_snapshot_cov(K, J, sigma_f=2.0, sigma_T2=0.3)
        Ki = np.linalg.inv(K)
        for j in range(1, n):
            m = dc.mmi_pid(S, ([0], [1 + c], [1 + j]))
            assert m["Syn"] == pytest.approx(0.0, abs=1e-10)
            assert m["U2"] == pytest.approx(0.0, abs=1e-12)
            s_c, s_j = 2 ** (2 * m["I1"]) - 1, 2 ** (2 * m["I2"]) - 1
            rho = abs(Ki[c, j]) / np.sqrt(Ki[c, c] * Ki[j, j])
            assert rho == pytest.approx(np.sqrt(s_j / s_c), abs=1e-9)
        assert dc.mmi_pid(S, ([0], [2], [3]))["Syn"] > 1e-6
        assert dc.mmi_pid(S, ([0], [2], [3]))["I12"] < dc.mmi_pid(S, ([0], [1], [2]))["I1"] + 1e-12
        whole = dc.mmi_pid(S, ([0], [1], list(range(2, n + 1))))
        assert whole["I12"] == pytest.approx(whole["I1"], abs=1e-10)


# -- The three families --------------------------------------------------------------------

def test_leg_rotor_is_redundant_with_the_link(pids):
    rows = pids["legs"]
    labels = ["SEA 70", "SEA 200", "SEA 1000", "SEA 3000", "SEA 10000", "SEA 100000"]
    R = [rows[k]["R"] for k in labels]
    assert R == pytest.approx([0.0283, 0.1217, 0.7503, 1.4844, 2.0129, 2.2043], abs=1e-4)
    U = [rows[k]["U2"] for k in labels]                    # unique to the link
    assert U == pytest.approx([2.1845, 2.0901, 1.4616, 0.7288, 0.2018, 0.0128], abs=1e-4)
    assert all(rows[k]["U1"] == 0 for k in labels)
    syn = [rows[k]["Syn"] for k in labels]
    assert syn == pytest.approx([0.0082, 0.0093, 0.0091, 0.0079, 0.0064, 0.0039], abs=1e-4)
    assert all(rows[k]["I12"] == pytest.approx(2.2211, abs=1e-4) for k in labels)
    assert all(rows[k]["pair"] < 0 for k in labels)


def test_network_pairs(pids):
    rows = pids["network"]
    assert len(rows) == 10
    assert sum(r["pair"] > 0 for r in rows.values()) == 6
    r = rows["node2+node26"]
    assert (r["R"], r["U1"], r["Syn"], r["I12"]) == pytest.approx(
        (0.5465, 0.0330, 0.4613, 1.0408), abs=1e-4)
    r = rows["node1+node26"]
    assert (r["I1"], r["I2"], r["Syn"], r["pair"]) == pytest.approx(
        (0.0296, 0.5465, 0.2118, 0.1821), abs=1e-4)
    assert max(rows.values(), key=lambda r: r["pair"])["label"] == "node1+node26"
    assert all(r["Syn"] > 0 for r in rows.values())


def test_vibrissa_pairs(pids):
    rows = pids["vibrissa"]
    assert len(rows) == 21
    pos = sorted(k for k, r in rows.items() if r["pair"] > 0)
    assert pos == sorted(["dof0+dof3", "dof0+dof7", "dof0+dof11", "dof0+dof15", "dof0+dof19",
                          "dof3+dof7", "dof3+dof11", "dof3+dof15"])
    r = rows["dof0+dof11"]
    assert (r["I1"], r["I2"], r["I12"], r["Syn"]) == pytest.approx(
        (0.0003, 0.0310, 0.0428, 0.0118), abs=1e-4)
    assert r["Syn"] / r["R"] > 30
    r = rows["dof3+dof11"]
    assert (r["R"], r["Syn"]) == pytest.approx((0.0053, 0.0144), abs=1e-4)
    r = rows["dof15+dof19"]
    assert (r["R"], r["Syn"]) == pytest.approx((0.0311, 0.0004), abs=1e-4)


# -- Body against controller ---------------------------------------------------------------

def test_body_controller_terms_are_zahedi_and_ays_measures():
    from mibook import bridges
    body = make("sea", ks=1e3)
    for gain, sa in ((0.0, 10.0), (200.0, 0.1), (800.0, 0.01), (800.0, 100.0)):
        r = dc.body_controller_pid(body, gain, sa)
        z = bridges.zahedi_ay_linear(body, gain, sa)
        assert r["I_W"] >= r["I_A"]
        assert r["U_action"] == 0
        assert r["U_body"] == pytest.approx(z["MI_CA"] / np.log(2), abs=1e-9)
        assert r["Syn"] == pytest.approx(z["MC_A"] / np.log(2), abs=1e-9)
        assert r["Syn"] == pytest.approx(r["action_beyond_body"], abs=1e-9)
        assert r["body_beyond_action"] == pytest.approx(r["U_body"] + r["Syn"], abs=1e-6)
        assert r["R"] + r["U_body"] + r["Syn"] == pytest.approx(r["I_WA"], abs=1e-9)
        assert r["Syn"] == pytest.approx(dc.action_synergy_formula(body, gain, sa), abs=2e-4)


def test_body_controller_sweep_of_gain_and_action_noise():
    body = make("sea", ks=1e3)
    grid = {(g, sa): dc.body_controller_pid(body, g, sa)
            for g in (0.0, 50.0, 200.0, 800.0) for sa in (0.01, 0.1, 1.0, 10.0, 100.0)}
    # synergy is set by the action noise alone
    for sa, val in ((1.0, 0.0015), (10.0, 0.1365), (100.0, 2.2242)):
        for g in (0.0, 50.0, 200.0, 800.0):
            assert grid[(g, sa)]["Syn"] == pytest.approx(val, abs=1e-4)
    assert grid[(800.0, 0.01)]["Syn"] < 1e-5
    # redundancy grows with the gain and falls with the action noise (at small noise)
    red = [grid[(g, 0.01)]["R"] for g in (0.0, 50.0, 200.0, 800.0)]
    assert red == pytest.approx([0.0, 0.9534, 2.7443, 4.6993], abs=1e-3)
    assert [grid[(800.0, sa)]["R"] for sa in (0.01, 0.1, 1.0, 10.0, 100.0)] == pytest.approx(
        [4.6993, 1.5052, 0.0494, 0.0127, 0.0920], abs=1e-3)
    # the body's unique share
    assert grid[(0.0, 0.01)]["share_body"] == pytest.approx(1.0, abs=1e-6)
    assert grid[(800.0, 0.01)]["share_body"] == pytest.approx(0.7446, abs=1e-3)
    assert grid[(800.0, 100.0)]["share_body"] == pytest.approx(0.9055, abs=1e-3)
    assert grid[(800.0, 100.0)]["share_Syn"] == pytest.approx(0.0908, abs=1e-3)
    assert min(grid, key=lambda k: grid[k]["share_body"]) == (800.0, 0.01)
    assert grid[(800.0, 0.01)]["I_WA"] == pytest.approx(18.4018, abs=1e-3)
    assert all(r["I_W"] >= r["I_A"] for r in grid.values())
    assert [grid[(800.0, sa)]["U_body"] for sa in (0.01, 0.1, 1.0, 10.0, 100.0)] == pytest.approx(
        [13.703, 16.897, 18.354, 18.526, 22.182], abs=2e-3)
    assert grid[(0.0, 0.01)]["U_body"] == pytest.approx(18.397, abs=2e-3)
    assert [grid[(800.0, sa)]["share_body"] for sa in (0.1, 1.0, 10.0)] == pytest.approx(
        [0.918, 0.997, 0.992], abs=1e-3)
    for g in (0.0, 50.0, 200.0, 800.0):
        assert grid[(g, 100.0)]["share_body"] == pytest.approx(0.906, abs=1e-3)
        assert grid[(g, 100.0)]["share_Syn"] == pytest.approx(0.091, abs=1e-3)


def test_body_controller_across_the_stiffness_sweep():
    ks = (70.0, 200.0, 1e3, 3e3, 1e4, 1e5)
    rows = [dc.body_controller_pid(make("sea", ks=k), 800.0, 0.1) for k in ks]
    share = [r["share_body"] for r in rows]
    assert share == pytest.approx([0.8525, 0.8772, 0.9182, 0.9433, 0.9607, 0.9679], abs=1e-3)
    assert [r["R"] for r in rows] == pytest.approx(
        [3.2797, 2.5442, 1.5052, 0.9542, 0.5939, 0.3839], abs=1e-3)
    assert [r["I_W"] for r in rows] == pytest.approx(
        [22.2366, 20.7230, 18.4018, 16.8204, 15.1156, 11.9701], abs=1e-3)
    assert all(r["Syn"] < 1e-4 for r in rows)
