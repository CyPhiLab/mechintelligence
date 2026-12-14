"""Test body (not from the literature): pendulum on a torsional spring; standard linear-oscillator results, named without a
source (inverted pendulum stiffness, damped eigenvalues, equipartition)."""
import numpy as np

from mibook.bench import make

G = 9.81


def test_stable_exactly_when_the_spring_beats_gravity():
    """Inverted pendulum on a torsional spring: upright is stable iff k > m g l."""
    m, l = 1.0, 1.0
    for k in (0.5 * m * G * l, 0.99 * m * G * l, 1.01 * m * G * l, 2 * m * G * l):
        lam = np.linalg.eigvals(make("pendulum", k=k, m=m, l=l, b=0.5).A)
        assert (np.max(lam.real) < 0) == (k > m * G * l)


def test_damped_eigenvalues():
    """m l^2 theta'' + b theta' + (k - m g l) theta = 0 has roots
    -b/(2 m l^2) +- sqrt((b/(2 m l^2))^2 - (k - m g l)/(m l^2))."""
    for k, m, l, b in ((15.0, 1.0, 1.0, 0.5), (4.0, 0.3, 0.7, 0.2), (5.0, 1.0, 1.0, 0.5)):
        I, kn = m * l * l, k - m * G * l
        disc = np.sqrt(complex((b / (2 * I)) ** 2 - kn / I))
        expect = np.sort_complex(np.array([-b / (2 * I) + disc, -b / (2 * I) - disc]))
        got = np.sort_complex(np.linalg.eigvals(make("pendulum", k=k, m=m, l=l, b=b).A))
        np.testing.assert_allclose(got, expect, atol=1e-10)


def test_equipartition():
    """Thermal forcing at temperature sigma_T2 gives <theta^2> = sigma_T2 / (k - m g l) and
    <(m l^2) theta'^2> = sigma_T2 (equipartition)."""
    k, m, l, b, s = 15.0, 1.0, 1.0, 0.5, 1e-4
    body = make("pendulum", k=k, m=m, l=l, b=b, sigma_T2=s)
    P = body.stationary_cov()
    np.testing.assert_allclose(P[0, 0], s / (k - m * G * l), rtol=1e-9)
    np.testing.assert_allclose(m * l * l * P[1, 1], s, rtol=1e-9)
