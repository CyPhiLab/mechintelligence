"""Typical-section foil after Theodorsen (1935), NACA Report 496."""
import numpy as np

from mibook.bench.bodies.fluids import flutter_speed, flutter_speed_exact, jones_C, theodorsen

# NACA Report 496, Table II: k, F, -G.
TABLE_II = [(10, .5006, .0126), (6, .5018, .0207), (4, .5037, .0305), (2, .5129, .0577),
            (1, .5395, .1003), (.8, .5541, .1165), (.6, .5788, .1378), (.5, .6030, .151),
            (.4, .6245, .166), (.3, .6650, .180), (.2, .7276, .1886), (.1, .8457, .1626),
            (.05, .911, .132), (.025, .965, .090)]


def test_theodorsen_function_matches_table_ii():
    """The exact C(k) reproduces Theodorsen's Table II to the printed digits except three
    entries: F(0.5) (printed 0.6030; exact 0.5979), and k = 0.1 and 0.025, where the
    printed values (F 0.8457, -G 0.1626; F 0.965, -G 0.090) differ from the exact ones
    (0.8319, 0.1723; 0.9543, 0.0872)."""
    for k, F, mG in TABLE_II:
        C = theodorsen(k)
        if k in (0.1, 0.025):
            continue
        if k != 0.5:
            assert abs(C.real - F) < 2.5e-3, k
        assert abs(-C.imag - mG) < 1.5e-3, k
    assert abs(theodorsen(1e-6).real - 1) < 1e-3                 # k -> 0: C -> 1


def test_jones_approximation_used_by_the_model():
    """R. T. Jones's two-lag approximation, used in the state-space foil, stays within 0.015
    of Theodorsen's function over Table II's range."""
    k = np.array([t[0] for t in TABLE_II])
    assert np.max(np.abs(jones_C(k) - theodorsen(k))) < 0.015


def test_flutter_speed_close_to_exact_theodorsen():
    """The state-space foil (Jones lags) flutters within 2% of the speed found with
    Theodorsen's exact function (standard flutter determinant), default section."""
    ue, uj = flutter_speed_exact(), flutter_speed()
    assert abs(uj / ue - 1) < 0.02
