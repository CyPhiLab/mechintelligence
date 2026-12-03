"""Rimless wheel after McGeer (1990), "Passive dynamic walking", IJRR 9, Sect. 2.1."""
import numpy as np
import pytest

from mibook.bench import make
from mibook.bench.bodies.contact import mcgeer_steady, walk

G, L = 9.81, 0.5
SIGMA = 0.75
R_GYR = np.sqrt(1 / SIGMA ** 2 - 1)          # his Eq. 2


def test_mcgeer_worked_example():
    """'Take gamma = 0.02, l = 0.5 m, alpha0 = 0.3, and sigma = 0.75 (which implies
    eta ~ 0.90). The corresponding speed is 0.36 m/s.'"""
    m = mcgeer_steady(0.02, 0.3, R_GYR)
    assert round(m["eta"], 2) == 0.90
    assert round(m["v"] * np.sqrt(G * L), 2) == 0.36


@pytest.fixture(scope="module")
def runs():
    out = {}
    for lin in (True, False):
        w = make("rimless_wheel", gamma=0.02, alpha=0.3, r_gyr=R_GYR, l=L, g_over_l=G / L,
                 linear=lin, sigma_T2=0.0)
        out[lin] = walk(w, 1, 40.0, dt=2e-4, rng=np.random.default_rng(0), v0=0.5)
    return out


def test_simulation_converges_to_the_steady_cycle(runs):
    """Started at about twice the steady speed, the wheel with McGeer's linearized stance
    (Eq. 1) settles at Omega0 of Eq. 8; McGeer states the cycle is stable. Speed along the
    slope is the chord 2 l sin(alpha0) per step time tau0 (his Eq. 10 uses the arc,
    2 alpha0, for small alpha0)."""
    m = mcgeer_steady(0.02, 0.3, R_GYR)
    om = runs[True]["omega_after"][0] / np.sqrt(G / L)
    np.testing.assert_allclose(om, m["Omega0"], rtol=5e-3)
    v_chord = 2 * L * np.sin(0.3) / (m["tau0"] * np.sqrt(L / G))
    np.testing.assert_allclose(runs[True]["speed"][0], v_chord, rtol=1e-2)


def test_energy_balance_at_the_steady_cycle(runs):
    """Standard energy balance of the nonlinear wheel: per step, the drop in height,
    m g l 2 sin(alpha) sin(gamma), equals the kinetic energy lost at the support transfer,
    (1/2) m l^2 (1 + r_gyr^2) Omega-^2 (1 - eta^2)."""
    eta = mcgeer_steady(0.02, 0.3, R_GYR)["eta"]
    om_after = runs[False]["omega_after"][0] / np.sqrt(G / L)
    om_before = om_after / eta
    lost = 0.5 * (1 + R_GYR ** 2) * om_before ** 2 * (1 - eta ** 2)
    np.testing.assert_allclose(lost, 2 * np.sin(0.3) * np.sin(0.02), rtol=1e-2)


def test_nonlinear_wheel_is_close_to_the_linearized_one(runs):
    """At alpha0 = 0.3 the small-angle stance changes the speed by a few percent."""
    assert abs(runs[False]["speed"][0] / runs[True]["speed"][0] - 1) < 0.05
