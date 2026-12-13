"""Thread T13: other approaches computed on the book's linear bodies."""
import numpy as np
import pytest
from scipy.stats import spearmanr

from mibook.bench import approaches as ap
from mibook.bench import compare


@pytest.fixture(scope="module")
def fams():
    return {f.name: f for f in compare.families()}


@pytest.fixture(scope="module")
def legs(fams):
    return ap.compare_family(fams["legs"])


@pytest.fixture(scope="module")
def vibrissa(fams):
    return ap.compare_family(fams["vibrissa"])


# -- Geiger and Kubin (2013): information loss without noise --------------------------------

def test_every_part_is_lossless_without_noise(legs, vibrissa):
    """With no noise, the map from the input profile to any part's trajectory is injective,
    so Geiger and Kubin's loss is zero for every design and every part: it cannot rank them."""
    for rows in (legs, vibrissa):
        for r in rows.values():
            assert r["gk_lossless"] and r["gk_relative_loss"] == 0.0


def test_book_shares_vary_where_the_loss_does_not(legs, vibrissa):
    sea = [legs[k]["share"] for k in ("SEA 70", "SEA 1000", "SEA 100000")]
    assert sea[0] == pytest.approx(0.060, abs=1e-3)
    assert sea[1] == pytest.approx(0.494, abs=1e-3)
    assert sea[2] == pytest.approx(0.987, abs=1e-3)
    assert vibrissa["dof0"]["share"] == pytest.approx(0.016, abs=1e-3)
    assert vibrissa["dof15"]["share"] == pytest.approx(0.353, abs=1e-3)


def test_snapshot_loss_counts_coordinates_only(legs):
    """Reading one instant of the SEA rotor loses 3/4 of the information dimension at every
    stiffness; the loss counts coordinates and ignores masses, springs and dampers."""
    losses = {legs[k]["snapshot_loss"] for k in legs if k.startswith("SEA")}
    assert losses == {0.75}


def test_high_snr_split_into_counting_and_design_terms(fams):
    """bits(c) - k log2(1/c) tends to the design term as every noise scale c -> 0, with an
    error falling like c^2. The counting term is the same for every design."""
    f = fams["legs"]
    for label, body, part in f.items[:3]:
        for pt in ("whole", part):
            sp = ap.high_snr_split(body, pt, f.channel, f.t_window, f.fs, f.band_hz,
                                   f.sigma_a, f.eps)
            errs = []
            for c in (1e-2, 1e-3):
                b = ap.bits_at_noise_scale(body, c, pt, f.channel, f.t_window, f.fs,
                                           f.band_hz, f.sigma_a, f.eps)
                errs.append(abs(b - sp["k"] * np.log2(1.0 / c) - sp["design_bits"]))
            assert errs[1] < 2e-4
            assert errs[1] <= errs[0] / 50.0 + 1e-9


def test_design_term_ranks_parts_like_the_share_but_conditioning_does_not(legs, vibrissa):
    """The design term (the log-determinant that Geiger and Kubin's formula cancels) ranks
    parts as the book's share does. The noise-free condition number, a unit-dependent
    stand-in, agrees on the legs and reverses on the vibrissa."""
    def rho(rows, key, sign=1.0):
        return spearmanr([r["share"] for r in rows.values()],
                         [sign * r[key] for r in rows.values()])[0]
    assert rho(legs, "design_part") == pytest.approx(1.0)
    assert rho(vibrissa, "design_part") > 0.95
    assert rho(legs, "gk_condition", -1.0) == pytest.approx(1.0)
    assert rho(vibrissa, "gk_condition", -1.0) < -0.7


# -- Sinha and Vaidya (2018): information transfer by freezing ------------------------------

import scipy.linalg as sla  # noqa: E402

from mibook.bench import linear as L  # noqa: E402
from mibook.bench import make  # noqa: E402


@pytest.fixture(scope="module")
def sea_pairs():
    b = make("sea", ks=1e3)
    return {fs: ap.sv_coordinate_pairs(b, fs) for fs in (4e3, 16e3, 64e3)}


def test_sv_vanishes_without_coupling_in_their_example():
    """Their Example 1: x1 feeds neither x2 nor x3, so the transfer from x1 to each is zero."""
    Ad = np.array([[0, .5, .5], [0, 0, .5], [0, 1, 0]])
    Q = np.eye(3)
    S = sla.solve_discrete_lyapunov(Ad, Q)
    assert abs(ap.sv_transfer(Ad, Q, S, [0], [1])) < 1e-12
    assert abs(ap.sv_transfer(Ad, Q, S, [0], [2])) < 1e-12
    assert ap.sv_transfer(Ad, Q, S, [1], [0]) > 0.05


def test_sv_with_one_source_block_is_conditional_mi():
    """When the source is every coordinate but the target, freezing and conditioning agree:
    the transfer is I(y'; x | y), the one-step transfer entropy on the whole state."""
    s = make("sea", ks=1e3).discretize(1 / 4000.0)
    for j in range(4):
        rest = [k for k in range(4) if k != j]
        a = ap.sv_transfer(s.Ad, s.Qd, s.P, rest, [j])
        b = ap.one_step_cmi(s.Ad, s.Qd, s.P, rest, [j], [j])
        assert a == pytest.approx(b, rel=1e-8)


def test_sv_transfer_can_be_negative(sea_pairs):
    """Freezing is not conditioning. When the source and another input to the target are
    correlated, deleting the source's term can raise the target's uncertainty, and the
    transfer is negative even though the source drives the target directly."""
    a = 0.9                                                   # x2 copies x1; y' = x1 - x2
    Ad = np.array([[a, 0, 0], [a, 0, 0], [1, -1, 0]])
    Q = np.eye(3)
    S = sla.solve_discrete_lyapunov(Ad, Q)
    assert ap.sv_transfer(Ad, Q, S, [0], [2]) == pytest.approx(-0.4992, abs=1e-4)
    assert ap.one_step_cmi(Ad, Q, S, [0], [2], [1, 2]) == pytest.approx(0.7426, abs=1e-4)
    A0 = np.array([[0, 0, 0], [0, 0, 0], [1, -1, 0]])           # no copy: positive
    S0 = sla.solve_discrete_lyapunov(A0, Q)
    assert ap.sv_transfer(A0, Q, S0, [0], [2]) == pytest.approx(0.5 * np.log2(1.5), abs=1e-12)
    # The SEA leg (states: link angle, rotor angle, link rate, rotor rate). Across the
    # spring, each angle's transfer to the other end's rate is negative.
    r = sea_pairs[4e3]
    neg = {(int(i), int(j)) for i, j, t in zip(r["src"], r["dst"], r["transfer"]) if t < 0}
    assert neg == {(0, 3), (1, 2)}
    T = dict(zip(zip(r["src"], r["dst"]), r["transfer"]))
    assert T[(0, 3)] == pytest.approx(-0.01176, abs=1e-5)
    assert T[(1, 2)] == pytest.approx(-0.01227, abs=1e-5)
    assert np.all(r["cond_te"] > 0)                            # conditioning never is


def test_sv_negative_on_many_direct_couplings():
    """Negative transfer is common on larger bodies: about half the direct couplings."""
    for name, fs, n_neg, n_direct in (("hauser_linear", 50.0, 594, 1296),
                                      ("vibrissa", 4000.0, 749, 1250)):
        r = ap.sv_coordinate_pairs(make(name), fs)
        assert int(r["direct"].sum()) == n_direct
        assert int(np.sum(r["direct"] & (r["transfer"] < 0))) == n_neg


def test_sv_rate_separates_direct_from_chained_couplings(sea_pairs):
    """A sampled body has no zero entries in Ad, so every pair transfers something. As the
    step dt shrinks 4-fold, the transfer along a direct coupling falls 4-fold (a finite rate
    per second), while along a chain of two couplings it falls 16-fold (rate -> 0). The
    conditional transfer entropy falls 4-fold for both, so it does not separate them."""
    a, b = sea_pairs[16e3], sea_pairs[64e3]
    own = (a["src"] - a["dst"] == 2)                           # a rate into its own angle
    direct = a["direct"] & ~own
    chain = a["distance"] == 2
    rT = b["transfer"] / a["transfer"]
    rC = b["cond_te"] / a["cond_te"]
    assert np.all((rT[direct] > 0.23) & (rT[direct] < 0.27))
    assert np.all((rT[chain] > 0.058) & (rT[chain] < 0.066))
    assert np.all((rC[chain] > 0.23) & (rC[chain] < 0.27))
    assert np.all((rC[direct] > 0.23) & (rC[direct] < 0.27))


def test_sv_input_transfer_is_one_step_te_then_window_information():
    """From the input to a part: one step of Sinha and Vaidya's transfer is the one-step
    transfer entropy; the sum over n steps is the book's information about the input over
    the window; the per-step transfer climbs to the directed-information rate."""
    b, q = make("sea", ks=1e3), 1e4
    inc = ap.sv_input_transfer(b, "rotor", q=q, n=120)
    assert inc[0] == pytest.approx(L.one_step_te(b, "rotor", q=q), rel=1e-6)
    assert inc[0] == pytest.approx(9.16e-7, rel=1e-3)
    s = b.discretize(1 / 4000.0, "force")
    S0 = s.P + q * sla.solve_discrete_lyapunov(s.Ad, s.Bd @ s.Bd.T)
    assert inc.sum() == pytest.approx(L.white_input_bits(b, "rotor", q=q, n_t=121, prior=S0),
                                      abs=1e-6)
    assert inc[-1] == pytest.approx(L.di_rate(b, "rotor", q=q), rel=0.01)
    whole = ap.sv_input_transfer(b, "whole", q=q, n=5)
    assert np.allclose(whole, L.one_step_te(b, "whole", q=q), rtol=1e-8)


# -- Credit for single coordinates: alone, added last, Shapley ------------------------------

def _gauss_mi_bits(S, a, b):
    ld = lambda idx: np.linalg.slogdet(S[np.ix_(idx, idx)])[1]
    return 0.5 * (ld(a) + ld(b) - ld(a + b)) / np.log(2)


def test_no_synergy_without_shared_noise():
    """If two readings have independent noises once the input is fixed, the pair holds at most
    the sum of what each holds. With shared noise it can hold more: here Y2 is the noise
    alone, which is worth nothing by itself and removes the noise from Y1."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        g1, g2 = rng.normal(size=2)
        s1, s2 = rng.uniform(0.1, 2, size=2)
        S = np.array([[1, g1, g2], [g1, g1 * g1 + s1, g1 * g2], [g2, g1 * g2, g2 * g2 + s2]])
        syn = _gauss_mi_bits(S, [0], [1, 2]) - _gauss_mi_bits(S, [0], [1]) \
            - _gauss_mi_bits(S, [0], [2])
        assert syn <= 1e-12
    S = np.array([[1, 1, 0], [1, 2, 1], [0, 1, 1]])            # Y1 = W + N, Y2 = N
    assert _gauss_mi_bits(S, [0], [2]) == pytest.approx(0, abs=1e-12)
    assert _gauss_mi_bits(S, [0], [1, 2]) > 10


def test_leg_coordinates_overlap(fams):
    """On the SEA leg each coordinate's history holds most of what the whole body holds, so
    no coordinate adds anything once the others are known, and every pair overlaps."""
    b = make("sea", ks=1e3)
    fam = fams["legs"]
    kw = dict(channel=fam.channel, t_window=fam.t_window, fs=fam.fs, band_hz=fam.band_hz,
              sigma_a=fam.sigma_a, eps=fam.eps)
    r = ap.coordinate_credit(b, [np.eye(4)[i:i + 1] for i in range(4)], **kw)
    assert r["total"] == pytest.approx(37.74, abs=0.01)
    assert r["alone"] == pytest.approx([34.18, 18.63, 31.77, 17.91], abs=0.01)
    assert r["shapley"] == pytest.approx([14.39, 5.70, 12.29, 5.36], abs=0.01)
    assert r["shapley"].sum() == pytest.approx(r["total"], abs=1e-9)
    assert np.all(r["added_last"] < 1.9)
    assert all(v < 0 for v in r["pair"].values())


def test_whisker_base_is_worth_more_with_others(fams):
    """On the whisker the base angle holds 0.030 bits alone but adds 0.072 when every other
    coordinate is known, and every pair with the base is synergistic. Its Shapley credit is
    three times what it holds alone, and the Shapley ranking differs from the ranking by
    bits alone."""
    fam = fams["vibrissa"]
    body = fam.items[0][1]
    kw = dict(channel=fam.channel, t_window=fam.t_window, fs=fam.fs, band_hz=fam.band_hz,
              sigma_a=fam.sigma_a, eps=fam.eps)
    r = ap.coordinate_credit(body, [it[2] for it in fam.items], **kw)
    assert r["alone"][0] == pytest.approx(0.030, abs=1e-3)
    assert r["added_last"][0] == pytest.approx(0.072, abs=1e-3)
    assert r["shapley"][0] == pytest.approx(0.094, abs=1e-3)
    assert all(r["pair"][(0, j)] > 0.03 for j in range(1, 7))
    assert int(np.argmax(r["alone"])) == 4                     # dof15 holds most alone
    assert int(np.argmax(r["shapley"])) == 5                   # dof19 earns most credit


def test_network_nodes_mostly_overlap(fams):
    """Five nodes of the Hauser network: the Shapley ranking matches the ranking by bits
    alone, every pair overlaps except the two weakest nodes, which are slightly synergistic."""
    fam = fams["network"]
    pick = ["node1", "node2", "node11", "node23", "node26"]
    items = sorted([it for it in fam.items if it[0] in pick], key=lambda it: pick.index(it[0]))
    body = items[0][1]
    kw = dict(channel=fam.channel, t_window=fam.t_window, fs=fam.fs, band_hz=fam.band_hz,
              sigma_a=fam.sigma_a, eps=fam.eps)
    r = ap.coordinate_credit(body, [body.part(it[2]) for it in items], **kw)
    assert r["total"] == pytest.approx(69.06, abs=0.01)
    assert list(np.argsort(r["alone"])) == list(np.argsort(r["shapley"]))
    syn = {k for k, v in r["pair"].items() if v > 0}
    assert syn == {(0, 3)}                                     # node1 with node23
    assert r["pair"][(0, 3)] == pytest.approx(0.033, abs=1e-3)


# -- Fisher transfer entropy (Prokopenko et al. 2015) ---------------------------------------

def _rest(body, part):
    idx = set(np.flatnonzero(body.part(part).any(0)))
    n2 = 2 * body.n
    return np.eye(n2)[[i for i in range(n2) if i not in idx]]


def test_fisher_transfer_entropy_can_be_negative():
    """Unlike transfer entropy, the Fisher version can be negative. Toy case: the next value
    x' copies y, whose variance is theta. Alone, x' reveals theta; once y is known, x' adds
    nothing, so the gain from knowing y is -1/2 (about log theta)."""
    th, d = 1.0, 1e-8
    S = np.array([[th + d, 0, th], [0, 1, 0], [th, 0, th]])     # (x', x, y)
    dS = np.array([[th, 0, th], [0, 0, 0], [th, 0, th]])
    f = lambda idx: ap._gauss_fisher(S[np.ix_(idx, idx)], dS[np.ix_(idx, idx)])
    own = f([0, 1]) - f([1])
    ctx = f([0, 1, 2]) - f([1, 2])
    assert own == pytest.approx(0.5, abs=1e-6)
    assert ctx == pytest.approx(0.0, abs=1e-6)


def test_network_hold_stiffness_fte():
    """The Hauser network's hold stiffness, seen through thermal motion at 50 Hz. Knowing the
    rest of the body raises the one-step sensitivity of most nodes (node 2: 0.0073 to 0.063)
    and lowers it for a few (node 11: 0.00027 to 0.000052)."""
    b = make("hauser_linear")
    r2 = ap.fisher_transfer_entropy(b, "fixed_scale", "node2", _rest(b, "node2"), 50.0)
    r11 = ap.fisher_transfer_entropy(b, "fixed_scale", "node11", _rest(b, "node11"), 50.0)
    assert r2["own"] == pytest.approx(0.00730, rel=1e-3)
    assert r2["context"] == pytest.approx(0.06288, rel=1e-3)
    assert r11["own"] == pytest.approx(2.729e-4, rel=1e-3)
    assert r11["context"] == pytest.approx(5.160e-5, rel=1e-3)
    nodes = [p for p in b.parts if p.startswith("node")]
    gains = {p: ap.fisher_transfer_entropy(b, "fixed_scale", p, _rest(b, p), 50.0)["gain"]
             for p in nodes}
    assert len(nodes) == 28
    assert {p for p, g in gains.items() if g < -5e-6} == {"node11", "node20"}


def test_one_step_fisher_whole_state_is_the_record_rate():
    """For the whole state (a Markov chain), one step carries the Fisher information per
    sample of the whole record; for a part it falls short (network node 2: 0.0073 against
    0.069 per sample)."""
    s = make("sea", ks=1e3)
    a = L.window_fisher(s, "ks", "whole", n_t=200, fs=4000.0)
    c = L.window_fisher(s, "ks", "whole", n_t=400, fs=4000.0)
    assert ap.one_step_fisher(s, "ks", 4000.0) == pytest.approx((c - a) / 200, rel=1e-4)
    b = make("hauser_linear")
    a = L.window_fisher(b, "fixed_scale", "node2", n_t=100, fs=50.0)
    c = L.window_fisher(b, "fixed_scale", "node2", n_t=200, fs=50.0)
    assert (c - a) / 100 == pytest.approx(0.0687, abs=2e-4)
    assert ap.one_step_fisher(b, "fixed_scale", 50.0, "node2") == pytest.approx(0.00730, rel=1e-3)


# -- Lozano-Duran and coworkers: information leak (2022) and SURD (2024) -------------------

def test_leak_of_the_motor_side_grows_with_stiffness():
    """Observe only the motor side of the SEA leg (rotor angle and rate). The share of the
    rotor rate's next value that only the unobserved link explains grows with the spring
    stiffness, as the rotor's share of information about the contact force does."""
    fr = [ap.information_leak(make("sea", ks=ks), [1, 3], 3, 4000.0)["fraction"]
          for ks in (70.0, 200.0, 1e3, 3e3, 1e4, 1e5)]
    assert np.all(np.diff(fr) > 0)
    assert fr[0] == pytest.approx(2.14e-4, rel=1e-2)
    assert fr[-1] == pytest.approx(0.675, abs=1e-3)


def test_surd_on_a_gaussian_target_needs_only_mutual_information():
    """SURD's assignment, run on the exact specific information of a scalar Gaussian target
    (quadrature over the target value), equals the same assignment run on the mutual
    informations alone: the minimum-mutual-information decomposition."""
    import itertools
    rng = np.random.default_rng(3)
    for _ in range(100):
        n = 3
        g = rng.normal(size=n)
        M = rng.normal(size=(n, n))
        N = M @ M.T + 0.1 * np.eye(n)
        S = np.block([[np.ones((1, 1)), g[None]], [g[:, None], np.outer(g, g) + N]])
        mi, snr = {}, {}
        for r in range(1, n + 1):
            for c in itertools.combinations(range(n), r):
                idx = [i + 1 for i in c]
                mi[c] = _gauss_mi_bits(S, [0], idx)
                snr[c] = 2 ** (2 * mi[c]) - 1
        Rq, Sq = ap.surd_gaussian_quadrature(snr, n)
        Rc, Sc = ap.surd_gaussian(mi, n)
        for k in Rc:
            assert Rq[k] == pytest.approx(Rc[k], abs=1e-12)
        for k in Sc:
            assert Sq[k] == pytest.approx(Sc[k], abs=1e-12)
        assert sum(Rc.values()) + sum(Sc.values()) == pytest.approx(mi[(0, 1, 2)], abs=1e-12)


def test_surd_on_the_leg_gives_unique_information_to_one_coordinate(fams):
    """Target: the mean force over the window. Only the link angle holds unique information;
    the redundant parts form a chain, each shared by one coordinate fewer."""
    import itertools
    fam = fams["legs"]
    kw = dict(channel=fam.channel, t_window=fam.t_window, fs=fam.fs,
              band_hz=1 / (2 * fam.t_window), sigma_a=fam.sigma_a, eps=fam.eps)
    nu = ap.coordinate_game(make("sea", ks=1e3), [np.eye(4)[i:i + 1] for i in range(4)], **kw)
    mi = {c: nu(c) for r in range(1, 5) for c in itertools.combinations(range(4), r)}
    R, S = ap.surd_gaussian(mi, 4)
    assert mi[(0, 1, 2, 3)] == pytest.approx(2.2222, abs=1e-4)
    assert R[(0,)] == pytest.approx(1.4616, abs=1e-4)
    assert all(R[(i,)] == 0 for i in (1, 2, 3))
    assert R[(0, 1)] == pytest.approx(0.5699, abs=1e-4)
    assert R[(0, 1, 2)] == pytest.approx(0.1379, abs=1e-4)
    assert R[(0, 1, 2, 3)] == pytest.approx(0.0425, abs=1e-4)
    assert sum(S.values()) == pytest.approx(0.0103, abs=1e-4)
