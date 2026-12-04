"""Chain of bistable spring elements after Nadkarni, Daraio and Kochmann (2014), Phys. Rev.
E 90: 023204, with their example parameters d = 1, K_r = 10, T = 1."""
import numpy as np
from scipy.integrate import quad

from mibook.bench import make
from mibook.bench.bodies.bistable_lattice import (NadkarniChain, dispersion, kink_energy,
                                                  kink_integral, kink_position,
                                                  nadkarni_energy, nadkarni_force, omega0_sq)

KR, D = 10.0, 1.0


def test_double_well_from_the_spring_geometry():
    """Eq. 8: stable states at u = 0 and u = 2, the unstable one at u = 1 (Fig. 4); the
    linear stiffness at u = 0 is omega_0^2 = 2 / (1 + d^2) (Eq. 16)."""
    for d in (0.5, 1.0, 2.0):
        assert abs(nadkarni_force(0.0, d)) < 1e-12 and abs(nadkarni_force(2.0, d)) < 1e-12
        assert abs(nadkarni_force(1.0, d)) < 1e-12
        h = 1e-6
        k0 = -(nadkarni_force(h, d) - nadkarni_force(-h, d)) / (2 * h)
        k1 = -(nadkarni_force(1 + h, d) - nadkarni_force(1 - h, d)) / (2 * h)
        assert abs(k0 - omega0_sq(d)) < 1e-6 and k1 < 0
        assert abs(nadkarni_energy(2.0, d)) < 1e-12               # equal wells


def test_discrete_dispersion_relation():
    """Eq. 20, omega(q) = sqrt(omega_0^2 + 2 K_r (1 - cos q)), against the normal modes of
    the linearized chain (periodic, 64 cells)."""
    n = 64
    K = np.diag(np.full(n, 2 * KR + omega0_sq(D)))
    for i in range(n):
        K[i, (i + 1) % n] = K[i, (i - 1) % n] = -KR
    w = np.sort(np.sqrt(np.linalg.eigvalsh(K)))
    q = 2 * np.pi * np.arange(n) / n
    np.testing.assert_allclose(w, np.sort(dispersion(q, KR, D)), rtol=1e-10)


def test_small_amplitude_waves_travel_at_the_dispersion_wavelength():
    """Sect. III A: the first node driven at u = 0.05 cos(2 t) (their example); the wave
    obeys the linear dispersion relation. Its wavelength in the chain matches q from Eq. 20."""
    ch = NadkarniChain(n=400, Kr=KR, d=D)
    w = 2.0
    t, U = ch.run(120, dt=0.005, drive=lambda t: (0.05 * np.cos(w * t), -0.05 * w * np.sin(w * t)),
                  every=100)
    u = U[-1][20:140]
    spec = np.abs(np.fft.rfft(u * np.hanning(len(u)), 8192))
    q_sim = 2 * np.pi * np.argmax(spec[1:]) / 8192 + 2 * np.pi / 8192
    q_th = np.arccos(1 - (w * w - omega0_sq(D)) / (2 * KR))
    assert abs(q_sim / q_th - 1) < 0.03


def test_kink_is_subsonic_and_follows_eq63():
    """Sect. III C: a kicked first node snaps and a kink travels down the chain at a speed
    below c0 = sqrt(K_r) ('the wave speed is subsonic'); its profile is the continuum
    solution (Eq. 63) at the measured speed, as in their Fig. 9 (where v = 2.812 for their
    unstated kick)."""
    ch = NadkarniChain(n=400, Kr=KR, d=D)
    v0 = np.zeros(400)
    v0[0] = 6.0
    t, U = ch.run(110, dt=0.005, v0=v0, every=20)
    lead = np.array([np.max(np.flatnonzero(u > 1.0), initial=-1) for u in U])
    k = (t > 20) & (t < 100)
    v = np.polyfit(t[k], lead[k], 1)[0]
    assert 0 < v < np.sqrt(KR)
    u = U[-1]
    j = lead[-1]
    x1 = j + (u[j] - 1) / (u[j] - u[j + 1])
    levels = np.linspace(1e-3, 2 - 1e-3, 4001)
    z = kink_position(levels, v, KR, D)
    win = slice(j - 12, j + 14)
    u_th = np.interp(np.arange(400.)[win] - x1, z[::-1], levels[::-1], left=2.0, right=0.0)
    assert np.sqrt(np.mean((u[win] - u_th) ** 2)) < 0.05


def test_printed_eq64_and_eq69_against_their_own_definitions():
    """Eq. 64 is -(2 / sqrt(1 + d^2)) times the integral in Eq. 63; the kink energy from their
    energy density (Eq. 68) is positive, while the printed bracket of Eq. 69 is negative."""
    for d in (0.5, 1.0, 2.0):
        uu, h = 0.6, 1e-6
        der = (kink_integral(uu + h, d) - kink_integral(uu - h, d)) / (2 * h)
        assert abs(der * np.sqrt(nadkarni_energy(uu, d)) + 2 / np.sqrt(1 + d * d)) < 1e-6
    v = 2.812
    num = KR * np.sqrt(2 / (KR - v * v)) * quad(lambda s: np.sqrt(nadkarni_energy(s, D)), 0, 2)[0]
    assert abs(kink_energy(v, KR, D) / num - 1) < 1e-9 and num > 0
    s = np.sqrt(1 + D * D)
    assert D * D * np.log((1 + s) / (s - 1)) - 2 * s < 0          # printed bracket


def test_registered_body():
    sim = make("bistable_lattice", n=10)
    assert sim.n == 10
