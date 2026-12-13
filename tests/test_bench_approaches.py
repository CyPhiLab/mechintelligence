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
