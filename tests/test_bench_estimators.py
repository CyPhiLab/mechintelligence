"""Nearest-neighbour estimators of information, checked on Gaussians and linear bodies, then
used on two nonlinear bodies (note 2026-12-18-beyond-linear; threads T12, T5)."""
import numpy as np
import pytest

from mibook.bench import estimators as E


# -- Part 1: the estimator ---------------------------------------------------------------

@pytest.fixture(scope="module")
def gauss():
    return E.gaussian_check()


def test_ksg_bias_on_gaussians_is_small_in_low_dimension(gauss):
    """Joint dimension 2 (one column each): bias within 0.06 bits at every size, and within
    0.02 bits from 2000 samples on."""
    assert np.abs(gauss["bias"][0]).max() < 0.06
    assert np.abs(gauss["bias"][0][:, 1:]).max() < 0.02
    np.testing.assert_allclose(gauss["exact"][:, :, 0], [[0.322, 1.198], [0.644, 2.396],
                                                         [0.966, 3.594]], atol=1e-3)


def test_ksg_bias_grows_with_dimension_and_information_and_is_downward(gauss):
    """Joint dimension 6 at 3.59 bits: the estimate is low by 0.75, 0.42 and 0.16 bits at
    500, 2000 and 8000 samples. Joint dimension 4 at 2.40 bits: low by 0.22 at 500 samples
    and within 0.06 from 2000 on."""
    np.testing.assert_allclose(gauss["bias"][2, 1], [-0.746, -0.422, -0.161], atol=0.03)
    np.testing.assert_allclose(gauss["bias"][1, 1], [-0.215, -0.056, 0.018], atol=0.03)
    np.testing.assert_allclose(gauss["bias"][2, 0], [-0.155, -0.066, -0.047], atol=0.03)
    assert gauss["sd"].max() < 0.1


def test_ksg_holds_at_high_information_in_two_dimensions():
    g = E.gaussian_check(dims=(1,), rhos=(0.99, 0.999), sizes=(2000,))
    np.testing.assert_allclose(g["exact"].ravel(), [2.826, 4.483], atol=1e-3)
    assert np.abs(g["bias"]).max() < 0.05 and g["sd"].max() < 0.05


def test_ksg_sees_a_record_that_a_linear_readout_cannot():
    """Y = W^2 + 0.3 n: exact 1.646 bits, KSG 1.61, LMMSE 0.00."""
    r = E.square_check()
    assert r["exact"] == pytest.approx(1.646, abs=2e-3)
    assert r["ksg"] == pytest.approx(1.608, abs=0.02)
    assert abs(r["ksg"] - r["exact"]) < 0.06
    assert abs(r["lmmse"]) < 0.01


def test_conditional_estimator_against_gaussian_closed_form():
    """I(X; Y | Z) for a Gaussian chain with known partial correlation."""
    rng = np.random.default_rng(3)
    Z = rng.standard_normal(4000)
    X = 0.8 * Z + 0.6 * rng.standard_normal(4000)
    Y = 0.5 * X + 0.7 * Z + 0.5 * rng.standard_normal(4000)
    exact = 0.5 * np.log2(1 + (0.5 * 0.6) ** 2 / 0.25)
    assert E.ksg_cmi_bits(X, Y, Z) == pytest.approx(exact, abs=0.04)
    # and no information when X and Y are independent given Z
    Y0 = 0.7 * Z + 0.5 * rng.standard_normal(4000)
    assert abs(E.ksg_cmi_bits(X, Y0, Z)) < 0.03


@pytest.mark.parametrize("case,level,exact,ksg,lmmse", [
    ("rigid leg", 0, 0.843, 0.827, 0.841),
    ("rigid leg", 1, 2.954, 2.885, 2.952),
    ("SEA leg, ks = 1000", 0, 1.053, 1.000, 1.034),
    ("SEA leg, ks = 1000", 1, 3.666, 3.481, 3.632),
])
def test_three_values_for_the_same_features_of_a_linear_body(case, level, exact, ksg, lmmse):
    """Exact Gaussian value, LMMSE and KSG for two force coefficients and the rotor angle
    at three times (joint dimension 5). LMMSE agrees within its error; KSG is low by 2 to
    5 percent."""
    r = E.linear_body_check(case, level)
    assert r["dim"] == 5
    assert r["exact"] == pytest.approx(exact, abs=2e-3)
    assert r["lmmse"] == pytest.approx(lmmse, abs=0.03)
    assert r["ksg"] == pytest.approx(ksg, abs=0.04)
    assert abs(r["lmmse"] - r["exact"]) < 3 * r["lmmse_se"] + 0.01
    assert -0.06 * r["exact"] - 0.03 < r["ksg"] - r["exact"] < 0.02


@pytest.mark.parametrize("q,exact,ksg", [(1e2, 0.102, 0.092), (1e4, 1.159, 1.120)])
def test_one_step_transfer_entropy_on_the_sea_leg(q, exact, ksg):
    r = E.transfer_entropy_check(q)
    assert r["exact"] == pytest.approx(exact, abs=2e-3)
    assert r["ksg"] == pytest.approx(ksg, abs=0.02)
    assert abs(r["ksg"] - r["exact"]) < 0.06


# -- Part 2a: bistable lattice -------------------------------------------------------------

@pytest.fixture(scope="module")
def lattice():
    return E.lattice_study()


def test_lattice_measures_agree_while_no_element_crosses(lattice):
    """Up to a force level of 0.5 no run crosses the barrier and KSG and LMMSE agree within
    0.05 bits; the tie I = -1/2 log2(1 - R^2) holds within 0.03 in R^2."""
    lo = lattice["levels"] <= 0.5
    assert np.all(lattice["switched"][lo] == 0)
    assert np.abs(lattice["gap"][lo]).max() < 0.06
    assert np.abs(lattice["r2_ksg"][lo] - lattice["r2"][lo]).max() < 0.03
    np.testing.assert_allclose(lattice["lmmse"][lo], [0.012, 0.044, 0.189, 0.452, 0.734], atol=0.03)
    np.testing.assert_allclose(lattice["ksg"][lo], [0.029, 0.038, 0.215, 0.464, 0.778], atol=0.04)


def test_lattice_linear_estimate_understates_once_elements_cross(lattice):
    """From level 1 (1.4% of runs cross) the gap opens: 0.65, 1.68, 2.69 bits at levels 1,
    2, 4. The linear estimate stays near 1 bit while KSG rises to 3.8."""
    hi = lattice["levels"] >= 1.0
    np.testing.assert_allclose(lattice["switched"][hi], [0.014, 0.088, 0.231], atol=0.01)
    np.testing.assert_allclose(lattice["gap"][hi], [0.650, 1.682, 2.689], atol=0.08)
    np.testing.assert_allclose(lattice["ksg"][hi], [1.548, 2.745, 3.815], atol=0.08)
    np.testing.assert_allclose(lattice["lmmse"][hi], [0.897, 1.063, 1.126], atol=0.05)
    assert np.all(lattice["gap"][hi] > 10 * lattice["gap_se"][hi])
    np.testing.assert_allclose(lattice["r2"][hi], [0.712, 0.771, 0.790], atol=0.02)
    np.testing.assert_allclose(lattice["r2_ksg"][hi], [0.883, 0.978, 0.995], atol=0.02)


def test_lattice_with_a_finer_reading_leaves_the_linear_range_earlier():
    """With no read noise (thermal motion only) the gap at level 0.5 is 0.66 bits, with no
    crossing: the softening of the well is visible to a finer reading."""
    r = E.lattice_study(levels=(0.5,), read_noise=0.0)
    assert r["switched"][0] == 0
    assert r["ksg"][0] == pytest.approx(3.417, abs=0.08)
    assert r["lmmse"][0] == pytest.approx(2.756, abs=0.08)
    assert r["gap"][0] > 0.5


def test_lattice_parts_keep_their_order_but_not_their_shares():
    p = E.lattice_parts()
    # small input: the three nodes hold under 0.1 bits each and the estimators agree
    assert np.abs(p["ksg"][0] - p["lmmse"][0]).max() < 0.04
    # large input: KSG gives 2.27, 2.25, 2.06; LMMSE gives 0.19, 0.10, 0.01
    np.testing.assert_allclose(p["ksg"][1], [2.270, 2.246, 2.056], atol=0.08)
    np.testing.assert_allclose(p["lmmse"][1], [0.187, 0.099, 0.007], atol=0.04)
    assert np.all(np.diff(p["lmmse"][1]) < 0)
    assert p["ksg"][1, 2] < min(p["ksg"][1, 0], p["ksg"][1, 1])
    assert p["ksg"][1, 2] / p["ksg"][1, 0] > 0.85 and p["lmmse"][1, 2] / p["lmmse"][1, 0] < 0.1


# -- Part 2b: rimless wheel ----------------------------------------------------------------

@pytest.fixture(scope="module")
def wheel():
    return E.wheel_study()


def test_wheel_gap_opens_when_the_distance_spreads_over_a_step(wheel):
    np.testing.assert_allclose(wheel["dist_sd"], [0.116, 0.168, 0.519, 1.466, 2.794, 4.482, 8.258],
                               rtol=0.06)
    np.testing.assert_allclose(wheel["gap"], [0.041, 0.139, 0.504, 1.708, 2.009, 2.137, 2.232],
                               atol=0.08)
    assert wheel["gap"][0] < 0.1 and np.all(wheel["gap"][2:] > 0.4)
    np.testing.assert_allclose(wheel["ksg_both"], [0.335, 0.996, 2.668, 3.759, 4.212, 4.346, 4.767],
                               atol=0.08)
    np.testing.assert_allclose(wheel["lmmse_both"], [0.294, 0.857, 2.164, 2.050, 2.202, 2.208, 2.536],
                               atol=0.06)
    np.testing.assert_allclose(wheel["r2"][2:], [0.950, 0.942, 0.953, 0.953, 0.970], atol=0.01)


def test_wheel_final_speed_is_nearly_invisible_to_a_linear_readout_at_half_a_step(wheel):
    """At level 0.002 the final speed holds 1.14 bits by KSG and 0.11 by LMMSE."""
    assert wheel["ksg_rate"][2] == pytest.approx(1.140, abs=0.05)
    assert wheel["lmmse_rate"][2] == pytest.approx(0.105, abs=0.03)
    np.testing.assert_allclose(wheel["ksg_dist"], [0.193, 0.662, 2.327, 3.575, 4.243, 4.523, 5.267],
                               atol=0.08)
    np.testing.assert_allclose(wheel["lmmse_dist"], [0.140, 0.638, 2.161, 2.045, 2.199, 2.186, 2.517],
                               atol=0.06)


def test_wheel_ranking_of_the_two_records(wheel):
    """Speed above distance at the smallest level by both estimators; distance above speed
    from level 0.002 on by both. At level 0.0005 they disagree, within about two standard
    errors."""
    for e in ("ksg", "lmmse"):
        assert wheel[f"{e}_rate"][0] > wheel[f"{e}_dist"][0]
        assert np.all(wheel[f"{e}_dist"][2:] > wheel[f"{e}_rate"][2:])
    assert wheel["ksg_rate"][1] > wheel["ksg_dist"][1]
    assert wheel["lmmse_rate"][1] < wheel["lmmse_dist"][1]
    assert wheel["ksg_rate"][1] - wheel["ksg_dist"][1] < 0.1


def test_ksg_understates_the_pair_at_high_information(wheel):
    """Adding the speed to the distance cannot lower the information, yet from level 0.01 on
    the KSG value for the pair is below the value for the distance alone (by 0.03, 0.18 and
    0.50 bits): the estimator's downward bias in three dimensions above about 4 bits."""
    d = wheel["ksg_dist"] - wheel["ksg_both"]
    np.testing.assert_allclose(d[4:], [0.031, 0.177, 0.500], atol=0.06)
    assert np.all(d[:4] < 0)


def test_numbers_quoted_in_the_note(lattice, wheel):
    """R^2 columns below the barrier, the wheel's implied R^2, and the ranking of the two
    wheel records at the two lowest slope spreads."""
    lo = lattice["levels"] <= 0.5
    np.testing.assert_allclose(lattice["r2"][lo], [0.02, 0.06, 0.23, 0.47, 0.64], atol=0.01)
    np.testing.assert_allclose(lattice["r2_ksg"][lo], [0.04, 0.05, 0.26, 0.48, 0.66], atol=0.01)
    np.testing.assert_allclose(wheel["r2_ksg"], [0.37, 0.75, 0.975, 0.995, 0.997, 0.998, 0.999],
                               atol=0.006)
    np.testing.assert_allclose([wheel["ksg_rate"][0], wheel["ksg_dist"][0],
                                wheel["lmmse_rate"][0], wheel["lmmse_dist"][0]],
                               [0.28, 0.19, 0.22, 0.14], atol=0.006)
    np.testing.assert_allclose([wheel["ksg_rate"][1], wheel["ksg_dist"][1],
                                wheel["lmmse_rate"][1], wheel["lmmse_dist"][1]],
                               [0.72, 0.66, 0.54, 0.64], atol=0.006)
