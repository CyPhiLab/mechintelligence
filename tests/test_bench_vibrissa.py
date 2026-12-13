"""Rat vibrissa after Birdwell et al. (2007) and Quist and Hartmann (2012)."""
import numpy as np

from mibook.bench import make
from mibook.bench.bodies.vibrissa import (Vibrissa, birdwell_deflection, birdwell_distance,
                                          birdwell_moment, tapered_fe)

TH = np.radians(5)


def test_birdwell_e2_area_moment():
    """'we used the measured diameter (232 um) to calculate I = 1.42 x 10^-16 m^4'."""
    r = 232e-6 / 2
    assert round(np.pi * r ** 4 / 4 * 1e16, 2) == 1.42


def test_large_deflection_solver_matches_eq4_and_eq6_at_small_angles():
    """A straight cone pushed through 0.5 deg: the rigid-link model of Quist and Hartmann
    agrees with Birdwell's small-angle deflection (Eq. 4) and base moment (Eq. 6)."""
    v = Vibrissa(A=0.0, taper=np.inf, n=400)
    L, rb, E = v.length, v.d_base / 2, v.E
    th = np.radians(0.5)
    for frac in (0.3, 0.6):
        r = v.push(frac * L, th)
        assert r["ok"]
        np.testing.assert_allclose(abs(r["Mz"]), birdwell_moment(th, frac * L, E, rb, L), rtol=0.015)
        s = np.arange(len(r["shape"])) * v.ds
        R = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
        y = (r["shape"] @ R.T)[:, 1]
        k = s <= r["s"]
        np.testing.assert_allclose(np.abs(y[k]).max(),
                                   birdwell_deflection(s, r["s"], r["F"], E, rb, L)[k].max(), rtol=0.015)


def test_radial_distance_from_rate_of_moment():
    """Birdwell's model 2 (Eq. 8): the rate of change of base moment with angle gives the
    radial distance to the object."""
    v = Vibrissa(A=0.0, taper=np.inf, n=400)
    L, rb, E = v.length, v.d_base / 2, v.E
    th, dth = np.radians(0.5), np.radians(0.05)
    for frac in (0.3, 0.6):
        m1 = abs(v.push(frac * L, th)["Mz"])
        m2 = abs(v.push(frac * L, th + dth)["Mz"])
        np.testing.assert_allclose(birdwell_distance((m2 - m1) / dth, E, rb, L), frac * L, rtol=0.01)


def test_quist_more_curvature_more_axial_force():
    """'vibrissae with larger intrinsic curvatures will generate larger axial forces'."""
    fx = [abs(Vibrissa(A=A).push(0.6 * 0.035, TH)["Fx"]) for A in (0.0, 23.3, 50.0)]
    assert fx[0] < fx[1] < fx[2]


def test_quist_forces_span_three_orders_of_magnitude():
    """'the range of forces and moments at the vibrissal base vary over approximately three
    orders of magnitude, depending on the location along the vibrissa at which object
    contact is made'. C2 geometry, 5 deg push, contact at 5% and 95% of the length."""
    v = Vibrissa()
    F = [np.hypot(*(lambda r: (r["Fx"], r["Fy"]))(v.push(f * v.length, TH))) for f in (0.05, 0.95)]
    assert 10 ** 2.5 < F[0] / F[1] < 10 ** 3.5


def test_quist_concave_side_gives_larger_force():
    """'collisions in which the concave side of the vibrissa faces the object generate ...
    larger net forces than collisions with the convex side'."""
    v = Vibrissa()
    f = [np.hypot((r := v.push(0.6 * v.length, TH, side=s))["Fx"], r["Fy"]) for s in (+1, -1)]
    assert f[0] > f[1]


def test_linear_body_static_deflection_matches_eq4():
    """The tapered finite elements of the dynamic body (rigid follicle) reproduce Eq. 4."""
    L, d, E = 0.035, 163e-6, 3e9
    K, M, h = tapered_fe(40, L, d, np.inf, E, 1300.0)
    keep = np.arange(2, K.shape[0])               # clamped base
    a, F = 0.5 * L, 1e-5
    f = np.zeros(K.shape[0])
    f[2 * 20] = F                                 # node at a
    w = np.linalg.solve(K[np.ix_(keep, keep)], f[keep])
    np.testing.assert_allclose(w[2 * 20 - 2], birdwell_deflection(a, a, F, E, d / 2, L), rtol=2e-3)


def test_registered_body():
    b = make("vibrissa")
    assert np.all(np.linalg.eigvals(b.A).real < 0)
