"""Design directions and dimensionless groups of the SEA leg (threads T14, T15)."""
import numpy as np
import pytest

from mibook import bench
from mibook.bench import design as d
from mibook.bench import linear as L

KS = (200.0, 1e3, 1e4)
I = {n: i for i, n in enumerate(d.MECH)}


def unit(v):
    return v / np.linalg.norm(v)


@pytest.fixture(scope="module")
def dirs():
    return {(ks, part): d.directions(ks, part) for ks in KS for part in ("rotor", "link", "spring")}


@pytest.fixture(scope="module")
def groups():
    return {part: d.group_report(1e3, part) for part in ("rotor", "link", "spring")}


@pytest.fixture(scope="module")
def learned():
    return d.output_direction()


# -- the leg and the finite differences --------------------------------------------------

@pytest.mark.parametrize("ks", KS)
def test_leg_reproduces_the_bench_leg(ks):
    b = bench.make("sea", ks=ks)
    mine = d.leg(**{k: v for k, v in d.nominal(ks).items() if k != "dt"})
    for name in ("H", "K", "D"):
        assert np.allclose(getattr(b, name), getattr(mine, name), rtol=1e-12, atol=1e-12)
    assert b.sigma_T2 == pytest.approx(mine.sigma_T2)
    bits = L.profile_bits(b, "rotor", **d.LEG_SETTINGS)
    assert d.leg_information(d.theta_of(d.nominal(ks)), "rotor", base=d.nominal(ks)) == pytest.approx(bits, rel=1e-9)


def test_finite_differences_on_a_known_function():
    A = np.array([[2.0, 0.5, 0.0], [0.5, -1.0, 0.3], [0.0, 0.3, 0.7]])
    b = np.array([1.0, -2.0, 0.5])
    f = lambda t: b @ t + 0.5 * t @ A @ t
    t0 = np.array([0.3, -0.2, 0.1])
    assert np.allclose(d.log_gradient(f, t0, 1e-3), b + A @ t0, atol=1e-9)
    assert np.allclose(d.log_hessian(f, t0, 2e-2), A, atol=1e-9)


# -- Part 1: design directions -----------------------------------------------------------

@pytest.mark.parametrize("ks", KS)
def test_whole_body_depends_on_contact_damping_only(ks):
    base = d.nominal(ks)
    f = lambda t: d.leg_information(t, "whole", base=base)
    th = d.theta_of(base)
    assert f(th) == pytest.approx(37.742, abs=2e-3)
    g = d.log_gradient(f, th)
    assert g[I["b_c"]] == pytest.approx(-11.698, abs=2e-3)
    assert np.abs(np.delete(g, I["b_c"])).max() < 1e-4
    if ks == 1e3:
        H = d.log_hessian(f, th)
        assert H[I["b_c"], I["b_c"]] == pytest.approx(0.539, abs=2e-3)
        H[I["b_c"], I["b_c"]] = 0.0
        assert np.abs(H).max() < 1e-4


def test_gradients_of_the_parts(dirs):
    want = {  # bits, gradient in bits per e-fold, order of d.MECH, at ks = 1000
        "rotor": (18.628, [4.218, -14.325, -0.000, 13.535, -15.499, -5.171, -6.373]),
        "link": (34.175, [-0.001, 5.157, -0.321, -1.645, 0.000, -8.890, -0.612]),
        "spring": (17.473, [1.557, -7.288, 6.769, 0.000, -7.246, -4.948, -3.125]),
    }
    for part, (bits, g) in want.items():
        r = dirs[1e3, part]
        assert r["bits"] == pytest.approx(bits, abs=2e-3)
        assert np.allclose(r["grad"], g, atol=2e-3)


def test_gradient_step_stability():
    base = d.nominal(1e3)
    th = d.theta_of(base)
    for part in ("rotor", "link", "spring"):
        f = lambda t: d.leg_information(t, part, base=base)
        assert np.allclose(d.log_gradient(f, th, 1e-2), d.log_gradient(f, th, 1e-4), atol=2e-3)


def test_hessian_step_stability(dirs):
    base = d.nominal(1e3)
    f = lambda t: d.leg_information(t, "rotor", base=base)
    H2 = d.log_hessian(f, d.theta_of(base), 5e-2)
    H = dirs[1e3, "rotor"]["hess"]
    assert np.abs(H2 - H).max() < 0.02 * np.abs(H).max()


def test_own_conservative_elements_do_not_matter(dirs):
    """A part's bits do not change with the inertia or stiffness whose force is a function
    of the part's own record: rotor inertia for the rotor, link mass and ground stiffness
    for the link, series stiffness for the spring deflection."""
    own = {"rotor": ["i_rot"], "link": ["m_l", "k_i"], "spring": ["ks"]}
    for (ks, part), r in dirs.items():
        idx = [I[n] for n in own[part]]
        assert np.abs(r["grad"][idx]).max() < 2e-3
        assert np.abs(r["hess"][idx]).max() < 5e-3          # whole rows: exact null directions


def test_only_reflected_rotor_side_quantities_matter(dirs):
    """Along (r, i_rot, ks, b_s) -> (c r, c^2 i_rot, c^2 ks, c^2 b_s) nothing changes: the
    lever arm acts as a transmission ratio and only i_rot/r^2, ks/r^2, b_s/r^2 enter."""
    t = unit(np.array([0.0, 1, 2, 2, 0, 0, 2]))
    for r in dirs.values():
        assert abs(r["grad"] @ t) < 2e-3
        assert np.abs(r["hess"] @ t).max() < 5e-3
    base = d.nominal(1e3)
    th = d.theta_of(base)
    for part in ("whole", "rotor", "link", "spring"):       # a finite step, not a derivative
        a = d.leg_information(th, part, base=base)
        assert d.leg_information(th + 0.5 * np.array([0.0, 1, 2, 2, 0, 0, 2]), part, base=base) == pytest.approx(a, abs=1e-4)


def test_hessian_spectra(dirs):
    r = dirs[1e3, "rotor"]
    assert np.allclose(r["eigvals"][:5], [-24.918, 5.088, -1.482, 1.455, -1.430], atol=5e-3)
    assert np.abs(r["eigvals"][5:]).max() < 5e-3
    v = r["eigvecs"][:, 0] * np.sign(r["eigvecs"][I["k_i"], 0])
    assert np.allclose(v, [-0.554, 0.053, 0.0, -0.044, 0.767, -0.316, 0.017], atol=2e-3)
    assert dirs[1e3, "link"]["eigvals"][0] == pytest.approx(-7.961, abs=5e-3)
    assert dirs[1e3, "spring"]["eigvals"][0] == pytest.approx(-12.723, abs=5e-3)
    # flat Hessian directions: the own conservative elements and the transmission direction
    for part, n_null in (("rotor", 2), ("link", 3), ("spring", 2)):
        for ks in KS:
            assert int(np.sum(np.abs(dirs[ks, part]["eigvals"]) < 5e-3)) == n_null


def test_stability_of_the_leading_direction(dirs):
    def cosines(part, key):
        v = [unit(dirs[ks, part]["grad"]) if key == "grad" else dirs[ks, part]["eigvecs"][:, 0] for ks in KS]
        return [abs(v[0] @ v[1]), abs(v[1] @ v[2]), abs(v[0] @ v[2])]

    assert np.allclose(cosines("spring", "grad"), [0.998, 0.994, 0.989], atol=2e-3)
    assert np.allclose(cosines("link", "grad"), [0.945, 0.874, 0.980], atol=2e-3)
    assert np.allclose(cosines("rotor", "grad"), [0.987, 0.690, 0.704], atol=2e-3)
    assert np.allclose(cosines("spring", "hess"), [0.978, 0.966, 0.891], atol=2e-3)
    assert np.allclose(cosines("rotor", "hess"), [0.340, 0.678, 0.863], atol=2e-3)
    assert np.allclose(cosines("link", "hess"), [0.997, 0.432, 0.386], atol=2e-3)
    # the rotor's gradient against the stiffness-ratio direction ks/(k_i r^2)
    sr = d.group_vector(d.KNOWN_GROUPS["stiffness ratio ks/(k_i r^2)"], d.MECH)
    got = [unit(dirs[ks, "rotor"]["grad"]) @ sr for ks in KS]
    assert np.allclose(got, [0.888, 0.881, 0.496], atol=2e-3)
    norms = [np.linalg.norm(dirs[ks, "rotor"]["grad"]) for ks in KS]
    assert np.allclose(norms, [13.62, 26.72, 11.83], atol=0.01)


# -- Part 2: dimensionless groups --------------------------------------------------------

def test_dimension_matrix_and_known_groups():
    D = d.dimension_matrix()
    assert D.shape == (3, 9) and np.linalg.matrix_rank(D) == 3
    N = d.dimensionless_basis(D)
    assert N.shape == (9, 6) and np.allclose(D @ N, 0.0, atol=1e-12)
    G = d.known_group_matrix()
    assert np.allclose(D @ G, 0.0, atol=1e-12) and np.linalg.matrix_rank(G) == 6
    D7 = d.dimension_matrix(d.MECH)
    assert d.dimensionless_basis(D7).shape == (7, 4)
    assert np.linalg.matrix_rank(d.known_group_matrix(d.MECH)) == 4


def test_fisher_matches_exact_window_fisher():
    b = d.leg()
    for p in ("ks", "b_s", "m_l"):
        exact = L.window_fisher(b, p, "rotor", n_t=48, fs=1000.0, eps=1e-5)
        assert d.fisher_metric(b, [p], "rotor")[0, 0] == pytest.approx(exact, rel=1e-5)


def test_fisher_step_stability(groups):
    F = groups["rotor"]["F"]
    for h in (1e-3, 1e-5):
        F2 = d.fisher_metric(d.nominal(1e3), d.ALL, "rotor", h=h)
        assert np.abs(F2 - F).max() < 1e-5 * np.abs(F).max()


@pytest.mark.parametrize("ks", KS)
def test_record_cannot_see_units_when_all_scales_are_parameters(ks):
    for part in ("rotor", "link", "spring"):
        g = d.group_report(ks, part)
        assert g["leak"] < 1e-9                      # F D^T = 0
        assert g["kept"] == pytest.approx(1.0, abs=1e-9)
        assert g["rank"] == 6                        # every dimensionless product is seen
    n99 = {200.0: (2, 3, 4), 1e3: (3, 3, 4), 1e4: (5, 4, 3)}[ks]
    assert tuple(d.group_report(ks, p)["n99"] for p in ("rotor", "link", "spring")) == n99


def test_fixed_scales_make_unit_changes_visible():
    g = d.group_report(1e3, "rotor", names=d.MECH)       # sigma_T2 and dt held fixed
    assert g["leak"] == pytest.approx(0.366, abs=2e-3)
    assert g["kept"] == pytest.approx(0.599, abs=2e-3)
    assert g["rank"] == 6
    w, V = np.linalg.eigh(g["F"])
    assert w[0] < 1e-8 * w[-1]
    v = V[:, 0] * np.sign(V[0, 0])
    # the one unit change still hidden: mass unit down by e^2 for each e-fold up in length
    assert np.allclose(v, unit(np.array([2.0, -1, 0, 0, 2, 2, 0])), atol=1e-5)
    assert np.allclose(v, unit(d.dimension_matrix(d.MECH).T @ np.array([2.0, -1.0, 0.0])), atol=1e-5)


def test_leading_groups(groups):
    g = groups["rotor"]
    share = g["eigvals"] / g["eigvals"].sum()
    assert np.allclose(share[:3], [0.914, 0.075, 0.006], atol=2e-3)
    names = list(d.KNOWN_GROUPS)
    assert names[int(np.argmax(np.abs(g["cos"][0])))].startswith("sampling")
    assert np.abs(g["cos"][0]).max() == pytest.approx(0.954, abs=2e-3)
    assert names[int(np.argmax(np.abs(g["cos"][1])))].startswith("thermal")
    assert np.abs(g["cos"][1]).max() == pytest.approx(0.872, abs=2e-3)
    assert np.allclose(g["in_known"][0], [-0.019, -0.005, 0.000, 0.146, 0.223, 1.021], atol=3e-3)
    assert g["residual"][:6].max() < 1e-9
    G = d.known_group_matrix()
    want = {"rotor": [0.006, 0.043, 0.000, 0.078, 0.059, 0.838],
            "link": [0.169, 0.262, 0.062, 0.000, 0.020, 0.338],
            "spring": [0.073, 0.092, 0.020, 0.029, 0.058, 0.624]}
    for part, w in want.items():
        F = groups[part]["F"]
        got = np.array([G[:, j] @ F @ G[:, j] for j in range(6)]) / np.trace(F)
        assert np.allclose(got, w, atol=2e-3)
    assert np.abs(groups["link"]["cos"][0]).max() == pytest.approx(0.628, abs=2e-3)
    assert np.abs(groups["spring"]["cos"][0]).max() == pytest.approx(0.826, abs=2e-3)


def test_output_based_direction_differs_from_fisher_direction(learned, dirs):
    o = learned
    assert o["r2"] == pytest.approx(0.991, abs=2e-3)
    assert o["r2_dimless"] == pytest.approx(0.951, abs=2e-3)
    assert o["dimless_share"] == pytest.approx(0.954, abs=2e-3)
    assert unit(dirs[1e3, "rotor"]["grad"]) @ o["w"] == pytest.approx(1.0, abs=1e-3)
    sr = d.group_vector(d.KNOWN_GROUPS["stiffness ratio ks/(k_i r^2)"], d.MECH)
    assert o["w_dimless"] @ sr == pytest.approx(0.903, abs=2e-3)
    g7 = d.group_report(1e3, "rotor", names=d.MECH)
    v1 = g7["eigvecs"][:, 0]
    assert abs(v1 @ o["w_dimless"]) == pytest.approx(0.180, abs=3e-3)
    assert abs(v1 @ sr) == pytest.approx(0.139, abs=3e-3)
    assert abs(v1[I["i_rot"]]) == pytest.approx(0.657, abs=3e-3)     # Fisher leans on i_rot
    assert abs(o["w"][I["i_rot"]]) < 5e-3                            # the output ignores it


def test_remaining_numbers_of_the_note(dirs):
    r = dirs[1e4, "rotor"]
    assert r["bits"] == pytest.approx(35.07, abs=0.01)
    assert int(np.argmax(np.abs(r["grad"]))) == I["b_c"]
    v = dirs[1e3, "rotor"]["eigvecs"][:, 0]
    contact_mode = unit(np.array([-1.0, 0, 0, 0, 1, 0, 0]))          # k_i / m_l
    assert abs(v @ contact_mode) == pytest.approx(0.934, abs=2e-3)


def test_group_table_of_the_note(groups):
    """Shares of the two leading eigenvectors, the count for 99% of the trace and the closest
    known group, for each part (the table in the note)."""
    names = list(d.KNOWN_GROUPS)
    want = {"rotor": (0.914, 0.075, 3, 0.954), "link": (0.826, 0.162, 3, 0.628),
            "spring": (0.878, 0.079, 4, 0.826)}
    for part, (s1, s2, k, cos) in want.items():
        g = groups[part]
        share = g["eigvals"] / g["eigvals"].sum()
        assert share[:2] == pytest.approx([s1, s2], abs=1e-3)
        assert int(np.searchsorted(np.cumsum(share), 0.99) + 1) == k
        assert names[int(np.argmax(np.abs(g["cos"][0])))].startswith("sampling")
        assert np.abs(g["cos"][0]).max() == pytest.approx(cos, abs=2e-3)
