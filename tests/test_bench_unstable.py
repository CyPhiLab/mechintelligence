"""General handling of unstable bodies (thread T12), on the gull glider; the nonlinear
wrapper on a test body (a nonlinear inverted pendulum)."""
import numpy as np
import pytest

from mibook import bench
from mibook.bench import linear as L, sampling as S


def gull(wrist):
    return bench.make("gull_glider", elbow=130, wrist=wrist, sweep=-15, dihedral=20)


FS = 3200.0
Q = 1e-6 * 200 / FS


def test_mirror_stabilization_reflects_unstable_poles_only():
    b = gull(166)
    ev = np.sort_complex(np.linalg.eigvals(b.A))
    cl = L.mirror_stabilize(b, "pitch_moment")
    evc = np.sort_complex(np.linalg.eigvals(cl.A))
    expect = np.sort_complex(np.where(ev.real > 0, -ev.conj(), ev))
    np.testing.assert_allclose(evc, expect, rtol=1e-8)
    assert cl.min_data_rate == pytest.approx(ev.real.max() / np.log(2), rel=1e-9)
    assert round(cl.min_data_rate, 1) == 16.4 and round(L.mirror_stabilize(gull(156), "pitch_moment").min_data_rate, 1) == 3.0
    stable = L.mirror_stabilize(gull(126), "pitch_moment")
    assert np.abs(stable.gain).max() < 1e-9 and stable.control_power < 1e-20


def test_unstable_body_needs_a_prior():
    with pytest.raises(ValueError):
        L.white_input_bits(gull(166), "whole", channel="vertical_gust", q=Q, n_t=50, fs=FS, eps=1e-9)


def test_steady_rate_matches_windows_for_stable_and_unstable_bodies():
    sea = bench.make("sea", ks=1e3)
    a = L.white_input_bits(sea, "rotor", q=1e4, n_t=200, eps=1e-9)
    c = L.white_input_bits(sea, "rotor", q=1e4, n_t=400, eps=1e-9)
    assert L.steady_white_rate(sea, "rotor", q=1e4) == pytest.approx((c - a) / 200, rel=1e-4)
    b = gull(166)
    w = [L.white_input_bits(b, "whole", channel="vertical_gust", q=Q, n_t=n, fs=FS, eps=1e-9,
                            prior=L.prior_rest(b)) for n in (400, 800)]
    r = L.steady_white_rate(b, "whole", "vertical_gust", q=Q, fs=FS)
    assert r == pytest.approx((w[1] - w[0]) / 400, rel=1e-6)
    assert round(r, 4) == 0.8037


def test_instability_does_not_change_what_the_body_holds_about_a_gust():
    """The unstable gull and the same gull under the canonical feedback hold the same
    information about a vertical gust (whole state), to the sampling step."""
    for wrist, tol in ((156, 1e-4), (166, 1e-3)):
        b = gull(wrist)
        cl = L.mirror_stabilize(b, "pitch_moment")
        r = [L.steady_white_rate(x, "whole", "vertical_gust", q=Q, fs=FS) for x in (b, cl)]
        assert abs(r[0] - r[1]) < tol * r[1]


def test_nonlinear_body_is_held_up_by_mirror_feedback():
    m, l, g, k, b = 1.0, 1.0, 9.81, 5.0, 0.5
    sim = S.MechSim(H=np.array([[m * l * l]]), D=np.array([[b]]),
                    force=lambda q, p: m * g * l * np.sin(q) - k * q,
                    J=lambda q: np.ones((q.shape[0], 1, 1)), sigma_T2=1e-2, params={})
    u, cl = S.mirror_feedback(sim, np.array([[1.0]]))
    rng = np.random.default_rng(0)
    z = np.zeros((100, 1))
    _, (q, _) = sim.simulate(10000, 1e-3, 100, rng=rng, parts=(), q_init=z, v_init=z)
    assert (np.abs(q) > 1).mean() > 0.9                                    # falls
    out, _ = sim.simulate(15000, 1e-3, 100, u=u, rng=rng, parts=("whole",), q_init=z, v_init=z)
    assert out["whole"][5000:, :, 0].var() == pytest.approx(cl.stationary_cov()[0, 0], rel=0.1)
