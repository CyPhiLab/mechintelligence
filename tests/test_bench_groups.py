"""Tests for `mibook.bench.groups`: the numbers of notes/2026-12-18-groups-that-govern.qmd."""
import numpy as np
import pytest

from mibook.bench import design as Dn
from mibook.bench import groups as G

PARTS3 = ("rotor", "link", "spring")
STIFF, SAMPLING = 0, 5          # columns of G.known_matrix()


@pytest.fixture(scope="module")
def cmp_rotor():
    return G.compare_methods("rotor", 1e3, 0.5, 12, 200, (0, 1, 2))


@pytest.fixture(scope="module")
def cmp_link():
    return G.compare_methods("link", 1e3, 0.5, 12, 200, (0,))


@pytest.fixture(scope="module")
def cmp_spring():
    return G.compare_methods("spring", 1e3, 0.5, 12, 200, (0,))


@pytest.fixture(scope="module")
def cheap():
    out = {}
    for ks in (200.0, 1e3, 1e4):
        for part in PARTS3:
            out[ks, part] = (G.gradient_metric(part, ks=ks), G.response_fisher(part, ks=ks),
                             G.posterior_metric(part, ks=ks))
    return out


# ------------------------------------------------------------------ setting

def test_bits_equal_the_earlier_module():
    th = Dn.theta_of(Dn.nominal())
    for part, value in zip(G.PARTS, (18.63, 34.18, 17.47, 37.74)):
        assert G.bits(G.theta0(), part) == pytest.approx(Dn.leg_information(th, part), abs=1e-9)
        assert G.bits(G.theta0(), part) == pytest.approx(value, abs=0.005)
    assert (G.N_T, G.N_K) == (341, 17)


def test_seven_known_groups_span_the_dimensionless_products():
    D, K = G.dimension_matrix(), G.known_matrix()
    assert np.linalg.matrix_rank(D) == 3 and D.shape == (3, 10)
    assert np.abs(D @ K).max() < 1e-12
    assert np.linalg.matrix_rank(K) == 7


# ------------------------------------------------------------------ counting

def test_predicted_counts():
    assert [G.governing_count(p)["count"] for p in G.PARTS] == [5, 4, 5, 1]
    assert all(G.governing_count(p)["buckingham"] == 7 for p in G.PARTS)
    assert [G.governing_count(p)["removed"] for p in G.PARTS] == [2, 3, 2, 6]


def test_lever_arm_and_force_noise_scaling_differ_by_a_change_of_units():
    D = G.dimension_matrix()
    s = G.vec(G.LEVER, False) + G.vec(G.FORCE_NOISE, False)
    assert np.allclose(s, D[1])                      # the change of the unit of length
    assert np.linalg.matrix_rank(np.vstack([D, G.vec(G.LEVER, False)])) == 4


@pytest.mark.parametrize("part,own_wide,own_narrow", [("rotor", 0.235, 1.5e-4), ("link", 0.226, 1.0e-3),
                                                      ("spring", 0.075, 2e-5), ("whole", 0.722, 4.4e-4)])
def test_null_directions_over_a_decade(part, own_wide, own_narrow):
    wide = G.null_test(part, n=8)
    assert wide["exact"] < 5e-5                      # units, lever arm, force against noise
    assert wide["bits_range"] > 20
    assert wide["own"] == pytest.approx(own_wide, abs=0.002)   # own elements: not exact
    narrow = G.null_test(part, n=8, spread=0.5)
    assert narrow["exact"] < 1e-6
    assert narrow["own"] < 1.05 * own_narrow and narrow["own"] > 0.5 * own_narrow


def test_whole_body_has_one_group():
    g = G.gradient(G.theta0(), "whole")
    one = G.vec(dict(sigma_a=2, dt=1, sigma_T2=-1, b_c=-1))
    assert abs(g @ one) / np.linalg.norm(g) > 1 - 1e-8
    assert g[G.EXT.index("b_c")] == pytest.approx(-11.70, abs=0.005)


def test_active_subspace_rank_matches_count(cmp_rotor, cmp_link, cmp_spring):
    for part, r in (("rotor", cmp_rotor), ("link", cmp_link), ("spring", cmp_spring)):
        gc = G.governing_count(part)
        b = r["b"]
        assert b["rank"] == gc["count"]
        assert np.trace(gc["null"].T @ b["F"] @ gc["null"]) / np.trace(b["F"]) < 1e-8
        assert b["unit_leak"] < 1e-10 and b["n99"] == 2
    assert cmp_rotor["b"]["share"][:2] == pytest.approx([0.871, 0.125], abs=0.002)
    assert cmp_link["b"]["share"][:2] == pytest.approx([0.968, 0.025], abs=0.002)
    assert cmp_spring["b"]["share"][:2] == pytest.approx([0.769, 0.226], abs=0.002)


# ------------------------------------------------------------------ the metrics

def test_gradient_is_dimensionless_and_matches_posterior_formula(cheap):
    D = G.dimension_matrix()
    for (ks, part), (a, c, d) in cheap.items():
        assert np.abs(D @ a["grad"]).max() < 2e-4
        assert np.abs(d["grad_from_M"] - a["grad"]).max() < 2e-4
        assert d["unit_leak"] < 1e-10 and a["unit_leak"] < 1e-10


def test_posterior_metric_bounds_the_gradient(cheap):
    a, c, d = cheap[1e3, "rotor"]
    U = np.random.default_rng(0).standard_normal((200, 10))
    bound = G.N_K / (2.0 * np.log(2.0) ** 2)
    assert all((a["grad"] @ u) ** 2 <= bound * u @ d["F"] @ u + 1e-6 for u in U)
    for part in PARTS3:                              # so its null directions are null for the bits
        gc = G.governing_count(part)
        Q = cheap[1e3, part][2]["F"]
        assert np.trace(gc["null"].T @ Q @ gc["null"]) / np.trace(Q) < 1e-8


def test_posterior_metric_table(cheap):
    # (ks, part): n99, share of leading, |cos| leading with gradient
    table = {(200.0, "rotor"): (3, 0.728, 0.962), (200.0, "link"): (2, 0.949, 1.000),
             (200.0, "spring"): (2, 0.750, 0.971), (1e3, "rotor"): (3, 0.805, 0.997),
             (1e3, "link"): (3, 0.649, 0.946), (1e3, "spring"): (2, 0.766, 0.954),
             (1e4, "rotor"): (3, 0.969, 1.000), (1e4, "link"): (2, 0.988, 1.000),
             (1e4, "spring"): (2, 0.764, 0.898)}
    for key, (n99, share, cos) in table.items():
        a, c, d = cheap[key]
        assert d["n99"] == n99
        assert d["share"][0] == pytest.approx(share, abs=0.002)
        assert abs(d["eigvecs"][:, 0] @ a["direction"]) == pytest.approx(cos, abs=0.002)
        assert G.subspace_cos(a["direction"], d["eigvecs"][:, :d["n99"]]) > 0.9995


def test_response_fisher_table(cheap):
    # (ks, part): n99, share of leading, cos leading with sampling group, |cos| with gradient
    table = {(200.0, "rotor"): (4, 0.734, 0.714, 0.306), (200.0, "link"): (3, 0.868, 0.638, 0.296),
             (200.0, "spring"): (3, 0.913, 0.658, 0.433), (1e3, "rotor"): (3, 0.783, 0.966, 0.124),
             (1e3, "link"): (4, 0.779, 0.744, 0.291), (1e3, "spring"): (3, 0.837, 0.858, 0.491),
             (1e4, "rotor"): (3, 0.932, 0.749, 0.233), (1e4, "link"): (3, 0.911, 0.754, 0.366),
             (1e4, "spring"): (2, 0.931, 0.794, 0.626)}
    for key, (n99, share, samp, cos) in table.items():
        a, c, d = cheap[key]
        assert c["n99"] == n99
        assert c["share"][0] == pytest.approx(share, abs=0.002)
        assert int(np.argmax(np.abs(c["cos"][0]))) == SAMPLING
        assert c["cos"][0, SAMPLING] == pytest.approx(samp, abs=0.002)
        assert abs(c["eigvecs"][:, 0] @ a["direction"]) == pytest.approx(cos, abs=0.002)
        assert abs(c["cos"][0, STIFF]) < 0.37


def test_gradient_and_stiffness_ratio(cheap):
    cos = {k: v[0]["cos"][0, STIFF] for k, v in cheap.items()}
    assert cos[200.0, "rotor"] == pytest.approx(0.732, abs=0.002)
    assert cos[1e3, "rotor"] == pytest.approx(0.693, abs=0.002)
    assert cos[1e4, "rotor"] == pytest.approx(0.192, abs=0.002)
    assert cos[1e3, "link"] == pytest.approx(-0.166, abs=0.002)
    assert cos[1e3, "spring"] == pytest.approx(0.396, abs=0.002)
    for ks in (200.0, 1e3):                          # closest known group for the rotor
        assert int(np.argmax(np.abs(cheap[ks, "rotor"][0]["cos"][0]))) == STIFF
    assert np.linalg.norm(cheap[1e3, "rotor"][0]["grad"]) == pytest.approx(33.98, abs=0.01)


def test_what_the_response_fisher_is_blind_to(cheap):
    D = G.dimension_matrix()
    for part in PARTS3:
        F = cheap[1e3, part][1]["F"]
        tr = np.trace(F)
        for a in ([1, -1, 0], [2, 0, 1]):            # changes of units that keep the unit of force
            u = D.T @ np.array(a, float)
            assert u @ F @ u / (u @ u) / tr < 1e-10
        u = D.T @ np.array([1.0, 1.0, -2.0])         # the change of the unit of force
        assert u @ F @ u / (u @ u) / tr > 5e-3
        assert np.abs(F[[7, 9]]).max() == 0.0        # sigma_T2 and sigma_a rows
    F = cheap[1e3, "rotor"][1]["F"]
    leak = cheap[1e3, "rotor"][1]["unit_leak"]
    assert leak == pytest.approx(0.0078, abs=2e-4)
    i = G.vec(dict(i_rot=1))
    lever = G.vec(G.LEVER)
    assert i @ F @ i / np.trace(F) == pytest.approx(0.113, abs=0.002)     # bits ignore I, (c) does not
    assert lever @ F @ lever / np.trace(F) == pytest.approx(0.0028, abs=2e-4)


# ------------------------------------------------------------------ comparison at ks = 1000

def test_rotor_comparison(cmp_rotor):
    r = cmp_rotor
    want_r2 = dict(a=0.928, b=0.953, c=0.104, d=0.897, itpi=0.922)
    want_cb = dict(a=0.970, c=0.317, d=0.950, itpi=0.970)
    for k, v in want_r2.items():
        assert r["r2"][k] == pytest.approx(v, abs=0.003)
    for k, v in want_cb.items():
        assert r["cos_b"][k] == pytest.approx(v, abs=0.003)
    assert r["r2_two"]["b"] == pytest.approx(0.991, abs=0.002)
    assert r["r2_two"]["d"] == pytest.approx(0.991, abs=0.002)
    assert r["r2_two"]["c"] == pytest.approx(0.319, abs=0.003)
    assert r["b"]["cos"][0, STIFF] == pytest.approx(0.663, abs=0.002)
    assert r["in_b"]["c"] == pytest.approx(0.822, abs=0.003)


def test_itpi_spread_over_seeds(cmp_rotor):
    r = cmp_rotor
    assert r["itpi_cos_b"] == pytest.approx([0.970, 0.965, 0.989], abs=0.004)
    assert r["itpi_r2"].ravel() == pytest.approx([0.922, 0.906, 0.970], abs=0.004)
    assert r["itpi_mi"].ravel() == pytest.approx([2.07, 1.95, 2.58], abs=0.02)
    stiff = [abs(i["cos_known"][0, STIFF]) for i in r["itpi"]]
    assert stiff == pytest.approx([0.719, 0.803, 0.687], abs=0.004)
    D = G.dimension_matrix()
    assert all(np.abs(D @ i["groups"]).max() < 1e-9 for i in r["itpi"])


def test_link_and_spring_comparison(cmp_link, cmp_spring):
    for r, want in ((cmp_link, dict(a=0.985, b=0.988, c=0.148, d=0.909, itpi=0.987)),
                    (cmp_spring, dict(a=0.918, b=0.921, c=0.256, d=0.822, itpi=0.771))):
        for k, v in want.items():
            assert r["r2"][k] == pytest.approx(v, abs=0.003)
    assert cmp_link["cos_b"]["itpi"] == pytest.approx(0.996, abs=0.003)
    assert cmp_spring["cos_b"]["itpi"] == pytest.approx(0.936, abs=0.003)
    assert cmp_link["cos_b"]["d"] == pytest.approx(0.972, abs=0.003)
    assert cmp_spring["cos_b"]["d"] == pytest.approx(0.926, abs=0.003)
    assert cmp_link["cos_b"]["c"] == pytest.approx(0.356, abs=0.003)
    assert cmp_spring["cos_b"]["c"] == pytest.approx(0.416, abs=0.003)
    assert cmp_link["r2_two"]["d"] == pytest.approx(0.995, abs=0.002)
    assert cmp_spring["r2_two"]["d"] == pytest.approx(0.989, abs=0.002)
    assert cmp_link["r2_two"]["b"] == pytest.approx(0.995, abs=0.002)
    assert cmp_spring["r2_two"]["b"] == pytest.approx(0.994, abs=0.002)


def test_two_group_search_does_not_find_the_second_active_direction(cmp_rotor):
    it = G.itpi_groups("rotor", 2, 200, 0)
    assert it["mi"] == pytest.approx([2.07, 2.05], abs=0.02)      # the estimate does not rise
    assert it["r2"] == pytest.approx([0.922, 0.957], abs=0.004)
    b = cmp_rotor["b"]["eigvecs"][:, :2]
    assert G.subspace_cos(it["groups"][:, 1], b) == pytest.approx(0.48, abs=0.01)
    assert it["r2"][1] < cmp_rotor["r2_two"]["b"]


def test_quoted_exponent_vectors(cheap):
    a, c, d = cheap[1e3, "rotor"]
    assert a["direction"] == pytest.approx(
        [0.12, -0.42, 0.00, 0.40, -0.46, -0.15, -0.19, -0.27, 0.09, 0.55], abs=0.006)
    assert d["eigvecs"][:, 0] == pytest.approx(
        [0.15, -0.41, 0.00, 0.39, -0.48, -0.15, -0.19, -0.27, 0.03, 0.54], abs=0.006)
    assert c["eigvecs"][:, 0] == pytest.approx(
        [-0.11, -0.02, -0.33, 0.27, 0.15, -0.06, 0.05, 0.01, 0.88, 0.02], abs=0.006)
    assert a["cos"][0] == pytest.approx([0.69, 0.29, 0.01, -0.32, -0.48, 0.24, 0.04], abs=0.006)


def test_remaining_note_numbers(cheap, cmp_link, cmp_spring):
    assert cmp_link["cos_b"]["a"] == pytest.approx(0.995, abs=0.003)
    assert cmp_spring["cos_b"]["a"] == pytest.approx(0.995, abs=0.003)
    assert int(np.argmax(np.abs(cheap[1e4, "rotor"][0]["cos"][0]))) == 6      # force group
