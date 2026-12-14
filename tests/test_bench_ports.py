"""Thread T11: environmental inputs at a port."""
import numpy as np
import pytest

from mibook.bench import linear as L
from mibook.bench import make, ports

CASES = [("rigid", {}, "force"), ("sea", {"ks": 70.0}, "force"), ("sea", {"ks": 1e4}, "force"),
         ("sea", {"ks": 1e3}, "motor"), ("hauser_linear", {}, "force"),
         ("gull_glider", {}, "vertical_gust"), ("gull_glider", {}, "streamwise_gust"),
         ("gull_glider", {}, "pitch_moment")]


@pytest.mark.parametrize("name,kw,channel", CASES)
def test_whole_state_gain_tends_to_the_port_constant(name, kw, channel):
    """g / (dt kappa) never exceeds 1 and tends to 1 as the step shrinks."""
    b = make(name, **kw)
    k = ports.port_constant(b, channel)
    assert k["outside"] < 1e-10
    r = [ports.whole_state_gain(b, channel, dt) / (dt * k["kappa"]) for dt in (1e-3, 1e-4, 1e-5)]
    assert all(x <= 1 + 1e-9 for x in r)
    assert abs(1 - r[-1]) < 1e-5
    assert abs(1 - r[-1]) <= abs(1 - r[0])


def test_every_leg_has_the_same_force_port():
    """The contact force: kappa = J D^+ J^T / (2 sigma_T^2) is 8.333 for the rigid leg and for
    every SEA (the book's @prp-contact)."""
    ks = [ports.port_constant(make("rigid"), "force")["kappa"]] + [
        ports.port_constant(make("sea", ks=k), "force")["kappa"] for k in (70.0, 1e3, 1e5)]
    assert np.allclose(ks, 8.3333, atol=1e-3)


def test_bird_gust_port_is_the_air_damping():
    """With the air's damping c carrying its thermal noise and quasi-steady lift, the gust's
    port constant is c / (2 sigma_T^2) for every shoulder stiffness and damping. The whole
    body's bits about a white gust are then the same for every shoulder, while a part's
    bits change."""
    vals = []
    for ks, bs in [(5.0, 0.3), (50.0, 0.3), (500.0, 0.3), (50.0, 0.03), (50.0, 3.0)]:
        b = ports.bird_quasi_steady(k_s=ks, b_s=bs)
        c, s2 = b.params["c"], b.params["sigma_T2"]
        k = ports.port_constant(b, "gust")
        assert k["kappa"] == pytest.approx(c / (2 * s2), rel=1e-10)
        g = ports.whole_state_gain(b, "gust", 1e-5)
        assert g / (1e-5 * k["kappa"]) == pytest.approx(1.0, abs=1e-5)
        vals.append(k["kappa"])
    whole = [L.white_input_bits(ports.bird_quasi_steady(k_s=ks), "whole", "gust", q=1e-6,
                                n_t=400, fs=1000.0) for ks in (5.0, 50.0, 500.0)]
    part = [L.white_input_bits(ports.bird_quasi_steady(k_s=ks), "body_velocity", "gust",
                               q=1e-6, n_t=400, fs=1000.0) for ks in (5.0, 50.0, 500.0)]
    assert np.ptp(whole) < 1e-6 * whole[0]
    assert part[0] < part[1] < part[2]


def test_inputs_through_noise_free_states_have_no_finite_whole_state_answer():
    """In the shipped bird and foil the gust reaches the body through lag states of the air
    that carry no noise. The gust's column lies wholly outside the range of the noise, and
    Q_d is singular, so the whole state holds unbounded information about the gust."""
    for name, ch in [("bird", "gust"), ("bird", "turbulence"), ("foil", "gust")]:
        b = make(name)
        assert ports.port_constant(b, ch)["outside"] == pytest.approx(1.0, abs=1e-12)
        with pytest.raises(np.linalg.LinAlgError):
            ports.whole_state_gain(b, ch, 1e-4)


def test_gull_port_depends_on_the_wing_through_its_aerodynamics():
    """The gull's noise is declared on its three dynamic rows, so its gust port constant is
    the gust column in that metric. Morphing the wrist changes the aerodynamic derivatives
    at the port, and kappa with them."""
    k = [ports.port_constant(make("gull_glider", wrist=w), "vertical_gust")["kappa"]
         for w in (106.0, 126.0, 146.0)]
    assert k[0] > k[1] > k[2]
    assert k[1] == pytest.approx(1.774e11, rel=1e-3)


def test_whisker_approaches_its_port_constant_more_slowly():
    """The whisker's damping is proportional to its stiffness, so its stiffest modes are very
    fast and the ratio reaches 1 only at small steps: 0.873, 0.981 and 0.9997."""
    b = make("vibrissa")
    k = ports.port_constant(b, "force")["kappa"]
    r = [ports.whole_state_gain(b, "force", dt) / (dt * k) for dt in (1e-3, 1e-4, 1e-5)]
    assert r[0] < r[1] < r[2] <= 1 + 1e-9
    assert r[2] > 0.999
