"""Thread T9: the information bottleneck and distortion-rate curves on linear Gaussian bodies."""
import numpy as np
import pytest

from mibook.bench import compare, relevance as rv

LN2 = np.log(2.0)


def _two_mode():
    rng = np.random.default_rng(3)
    Zs = rng.standard_normal((2, 2)) * np.array([[2.0], [0.5]])
    s = np.linalg.eigvalsh(Zs.T @ Zs)[::-1]
    return Zs, s


def test_curve_ends_at_held_bits():
    s = np.array([20.0, 3.0, 0.4, 0.01])
    big = rv.gaussian_bottleneck(s, [400.0])[0]
    assert abs(big - rv.held_bits(s)) < 1e-9
    assert rv.gaussian_bottleneck(s, [0.0])[0] == 0.0


def test_slope_at_zero_is_largest_squared_correlation():
    s = np.array([20.0, 3.0, 0.4])
    R = 1e-6
    slope = rv.gaussian_bottleneck(s, [R])[0] / R
    assert abs(slope - s[0] / (1 + s[0])) < 1e-5


def test_curve_is_concave_and_increasing():
    s = np.array([9.0, 2.0, 0.5, 0.1])
    R = np.linspace(0.0, 12.0, 61)
    I = rv.gaussian_bottleneck(s, R)
    d = np.diff(I)
    assert np.all(d > 0) and np.all(np.diff(d) < 1e-12)


def test_mode_formula_matches_direct_computation():
    """Build the optimal message in the original coordinates and compute its two
    informations from covariance matrices, with no modes."""
    Zs, s = _two_mode()
    U, sv, Vt = np.linalg.svd(Zs)
    for R in (0.3, 1.0, 3.0):
        Ib = rv.gaussian_bottleneck(s, [R])[0]
        # recover per-mode rates at that point
        lo, hi = 0.0, 1.0
        for _ in range(200):
            lam = 0.5 * (lo + hi)
            if rv._ib_at_slope(s, lam)[0] > R:
                lo = lam
            else:
                hi = lam
        r = rv._ib_at_slope(s, lam)[2] * LN2              # nats per mode
        # a mode kept at r nats: t_i = u_i^T x + e_i with var(e_i) = (1 + s_i)/(e^{2r} - 1)
        keep = r > 0
        A = U[:, keep].T
        noise = (1 + s[keep]) / np.expm1(2 * r[keep])
        ix, iw = rv.linear_message_bits(Zs, A, noise)
        assert abs(ix - R) < 1e-8 and abs(iw - Ib) < 1e-8


def test_no_linear_message_beats_the_curve():
    Zs, s = _two_mode()
    rng = np.random.default_rng(0)
    worst = -np.inf
    for _ in range(4000):
        m = rng.integers(1, 3)
        A = rng.standard_normal((m, 2))
        noise = np.exp(rng.uniform(-4, 3, m))
        ix, iw = rv.linear_message_bits(Zs, A, noise)
        worst = max(worst, iw - rv.gaussian_bottleneck(s, [ix])[0])
    assert worst < 1e-9


def test_weak_modes_cost_a_fixed_number_of_bits():
    for f in (0.5, 0.9):
        assert abs(rv.mode_rate_for_fraction(1e-6, f) - rv.weak_mode_cost(f)) < 1e-5
        # exact cost: f * held + 1/2 log2(rho^2 / (1 - (1 + s)^-(1 - f)))
        for s in (0.1, 3.0, 1e3):
            extra = 0.5 * np.log2(s / (1 + s) / (1 - (1 + s) ** (f - 1)))
            want = f * rv.held_bits([s]) + extra
            assert abs(rv.mode_rate_for_fraction(s, f) - want) < 1e-9
        # a strong mode costs about what it delivers: the extra falls toward zero
        assert rv.mode_rate_for_fraction(1e8, f) - f * rv.held_bits([1e8]) < 0.2
    # k equal weak modes: the controller needs k times the per-mode cost
    s = np.full(30, 1e-4)
    assert abs(rv.rate_for_fraction(s, 0.9) - 30 * rv.weak_mode_cost(0.9)) < 1e-2


def test_distortion_rate_end_points_and_one_mode():
    s = np.array([20.0, 3.0, 0.4])
    D = rv.distortion_rate(s, [0.0, 500.0], sigma_a=2.0)
    assert abs(D[0] - 4.0 * 3) < 1e-12
    assert abs(D[1] - 4.0 * np.sum(1 / (1 + s))) < 1e-9
    s1 = np.array([5.0])
    for R in (0.5, 2.0):
        want = 1 / 6 + (5 / 6) * 2 ** (-2 * R)
        assert abs(rv.distortion_rate(s1, [R])[0] - want) < 1e-10


def test_no_linear_message_has_lower_error():
    Zs, s = _two_mode()
    rng = np.random.default_rng(1)
    worst = -np.inf
    for _ in range(3000):
        m = rng.integers(1, 3)
        A = rng.standard_normal((m, 2))
        noise = np.exp(rng.uniform(-4, 3, m))
        ix, _ = rv.linear_message_bits(Zs, A, noise)
        # error of the best estimate of w from T = A (Zs w + n) + e
        Ctw = A @ Zs
        St = A @ (Zs @ Zs.T + np.eye(2)) @ A.T + np.diag(noise)
        err = 2.0 - np.trace(Ctw.T @ np.linalg.solve(St, Ctw))
        worst = max(worst, rv.distortion_rate(s, [ix])[0] - err)
    assert worst < 1e-9


@pytest.fixture(scope="module")
def legs():
    return {f.name: f for f in compare.families()}["legs"]


def _snr(fam, body, part):
    return rv.mode_snr(body, part, fam.channel, fam.t_window, fam.fs, fam.band_hz,
                       fam.sigma_a, fam.eps)


def test_mode_snr_reproduces_profile_bits(legs):
    from mibook.bench import linear as L
    for label, body, part in legs.items[:3]:
        s = _snr(legs, body, part)
        want = L.profile_bits(body, part, legs.channel, legs.t_window, legs.fs,
                              legs.band_hz, legs.sigma_a, legs.eps)
        assert abs(rv.held_bits(s) - want) < 1e-8 * max(1, want)


def test_compliant_leg_needs_more_controller_bits_per_useful_bit(legs):
    ratios = []
    for label, body, part in legs.items:
        s = _snr(legs, body, part)
        ratios.append(rv.rate_for_fraction(s, 0.9) / rv.held_bits(s))
    # rigid first, then SEA from soft to stiff: soft springs cost the most per useful bit
    assert ratios[1] > ratios[2] > ratios[3] > ratios[4] > ratios[0]
