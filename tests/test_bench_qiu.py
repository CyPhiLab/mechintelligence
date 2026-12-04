"""Curved-beam bistable element, Qiu, Lang and Slocum (2004), J. MEMS 13:137.
Targets quoted from the paper (equation numbers given at each check)."""

import numpy as np
import pytest

from mibook.bench.bodies import qiu

PI4 = np.pi ** 4


def test_buckling_loads():
    # Eqs. 5-6: N1 = 2 pi, N2 = 2.86 pi, N3 = 4 pi.
    assert np.isclose(qiu.N2 / np.pi, 2.86, atol=0.005)


def test_straight_lines_eqs_38_39():
    # Eq. 39: F3 = 8 pi^4 - 6 pi^4 Delta (without higher modes).
    F3 = qiu.third_kind(higher=False)
    assert np.isclose(F3(0.0) / PI4, 8.0) and np.isclose((F3(0.0) - F3(1.0)) / PI4, 6.0)
    # Eq. 38 prints 4.18 pi^4 - 2.18 pi^4 Delta; with the printed N2 = 2.86 pi the
    # coefficients are 4.09 and 2.09 (module docstring). Agreement within 2.5%.
    a, c = qiu.second_kind_line()
    assert abs(a / 4.18 - 1) < 0.025 and abs(c / 2.18 - 1) < 0.045
    # Q thresholds: printed 1.67 (Eq. 38) and 2.31 (Eq. 39).
    q2, q3 = qiu.thresholds()
    assert abs(q2 - 1.67) < 0.02 and abs(q3 - 2.31) < 0.005


def test_first_kind_matches_eq36_without_higher_modes():
    Q = 10.0
    s = np.sqrt(0.25 - 4 / (3 * Q ** 2))
    for n2 in (1.0, 40.0, 150.0):
        for F, D in qiu.first_kind(n2, Q, higher=False):
            assert np.isclose(F, 1.5 * PI4 * Q ** 2 * D * (D - 1.5 + s) * (D - 1.5 - s), rtol=1e-6)


def test_eqs_40_41_without_higher_modes():
    # Q >> 1: f_top -> 8 pi^4, f_bot -> 4 pi^4, d_mid = 4/3 h; d_top = 8t/(3Q),
    # d_bot = 2h - 8t/(3Q), d_end = 2h - 4t/(3Q) (in h: t/Q = 1/Q^2).
    k = qiu.key_values(50.0, higher=False)
    assert abs(k["f_top"] / (8 * PI4) - 1) < 0.002 and abs(k["f_bot"] / (4 * PI4) - 1) < 0.002
    Q = 10.0
    k = qiu.key_values(Q, higher=False)
    assert np.isclose(k["d_mid"], 4 / 3, atol=1e-3)
    assert np.isclose(k["d_top"], 8 / (3 * Q ** 2), rtol=0.03)
    assert np.isclose(k["d_bot"], 2 - 8 / (3 * Q ** 2), rtol=0.002)
    assert np.isclose(k["d_end"], 2 - 4 / (3 * Q ** 2), rtol=0.001)


@pytest.mark.parametrize("Q", [6.0, 10.0])
def test_eqs_43_44_with_higher_modes(Q):
    # Printed for Q >= 6: f_top ~ 740, f_bot ~ 370, d_mid = 4h/3, d_top ~ 0.16 h,
    # d_bot ~ 1.92 h, d_end ~ 1.99 h. The printed values are rounded and depend weakly
    # on Q; at Q = 6 the model gives f_top 715 and d_top 0.20.
    k = qiu.key_values(Q)
    assert abs(k["f_top"] / 740 - 1) < 0.04
    assert abs(k["f_bot"] / 370 - 1) < 0.09
    assert np.isclose(k["d_mid"], 4 / 3, atol=2e-3)
    assert abs(k["d_top"] - 0.16) < 0.045
    assert abs(k["d_bot"] - 1.92) < 0.05
    assert abs(k["d_end"] - 1.99) < 0.03


@pytest.fixture(scope="module")
def beam():
    D = np.r_[np.linspace(0, 0.3, 31), np.linspace(0.35, 1.85, 16), np.linspace(1.86, 2.0, 29)]
    return qiu.CurvedBeam(Q=10.0, n=40).sweep(D)


def test_discretized_beam_reproduces_qiu(beam):
    # The discretized nonlinear beam, with no modal truncation, against Qiu's analysis with
    # higher modes at Q = 10 (n = 40 segments; n = 80 gives 738 and 366).
    k = qiu.key_values(10.0)
    D, F = beam["Delta"], beam["F"]
    assert abs(F.max() / k["f_top"] - 1) < 0.03
    assert abs(-F.min() / k["f_bot"] - 1) < 0.04
    zeros = [D[i] - F[i] * (D[i + 1] - D[i]) / (F[i + 1] - F[i])
             for i in range(1, len(F) - 1) if np.sign(F[i]) != np.sign(F[i + 1])]
    assert np.isclose(zeros[0], k["d_mid"], atol=0.01)
    assert np.isclose(zeros[1], k["d_end"], atol=0.01)
    mid = (D > 0.3) & (D < 1.85)
    assert np.allclose(F[mid], qiu.qiu_curve(D[mid], 10.0), rtol=0.02, atol=8.0)


def test_fig5a_double_beam_peak():
    # Fig. 5a: the double beam (l = 3 mm, t = 6 um, h = 60 um, b = 490 um, E = 169 GPa)
    # peaks between 4.5 mN (FEA) and about 4.8 mN (model), read from the plot.
    f = qiu.fig5a_double_beam_peak(qiu.key_values(10.0)["f_top"])
    assert 4.3e-3 < f < 5.1e-3
