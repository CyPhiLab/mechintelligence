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
