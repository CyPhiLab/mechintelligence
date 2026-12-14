"""Simplest walking model (Garcia, Chatterjee, Ruina and Coleman 1998, J. Biomech. Eng.
120: 281-288). Targets are quoted from the paper."""
import numpy as np
import pytest

from mibook.bench import make
from mibook.bench.bodies.walker import (SimplestWalker, long_period_tau0, stance_angle_asymptotic,
                                        z_step)


def test_step_period_roots_of_eq5():
    """'we refer to the first two nonzero solutions to this equation as short period
    (tau0 = pi) and long period (tau0 ~ 3.8121) gait cycles'."""
    assert abs(z_step(np.pi)) < 1e-9
    assert round(long_period_tau0(), 4) == 3.8121


def test_stable_period_one_gait_up_to_0_0151():
    """'We can find stable period-one gait cycles for slopes of 0 < gamma < 0.0151', and
    'this motion bifurcates into a stable period-two gait as the period-one eigenvalue
    passes through -1'."""
    for g in (0.0005, 0.005, 0.009, 0.015):
        assert SimplestWalker(g).cycle()["stable"], g
    lo, hi = 0.015, 0.0152
    for _ in range(12):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if SimplestWalker(m).cycle()["stable"] else (lo, m)
    assert round(hi, 4) == 0.0151
    lam = SimplestWalker(0.0152).cycle()["eig"]
    assert np.min(lam.real) < -1 and np.all(np.abs(lam.imag) < 1e-9)


def test_short_period_gait_is_unstable():
    """'The model exhibits two period-one gait cycles, one of which is stable'; the
    short-period one is the unstable one (Sect. 5.4, 'the short-period gait, although
    unstable')."""
    for g in (0.002, 0.009, 0.015):
        c = SimplestWalker(g).cycle("short")
        assert not c["stable"] and abs(c["tau"] - np.pi) < 0.1


@pytest.mark.parametrize("g", [0.0001, 0.0005, 0.002])
def test_stance_angle_follows_the_asymptotic_law(g):
    """Fig. 3: the long-period stance angle theta* ~ 0.970956 gamma^(1/3) - 0.270837 gamma,
    the agreement improving as gamma -> 0; theta* scales as gamma^(1/3) (Eq. 6) and the
    step period tends to tau0 (Eq. 7)."""
    c = SimplestWalker(g).cycle()
    assert abs(c["theta"] / stance_angle_asymptotic(g) - 1) < 2e-3
    assert abs(c["tau"] - long_period_tau0()) < 0.03


def test_limping_chaos_and_falling():
    """Sect. 5.2-5.3: a stable period-two ('limping') gait at gamma = 0.017; period
    doubling between 0.017 and 0.019; 'At slopes higher than gamma = 0.019, the walker falls
    down'."""
    def run(g, n):
        w = SimplestWalker(g)
        return w.walk(w.fixed_point() + [1e-4, 0.0], n)[:, 0]
    th = run(0.017, 300)
    tail = th[-20:]
    assert np.allclose(tail[2:], tail[:-2], atol=1e-6)            # period two ...
    assert abs(tail[1] - tail[0]) > 0.01                          # ... not period one
    th = run(0.0185, 300)
    assert np.all(np.isfinite(th)) and not np.allclose(th[-20:][2:], th[-20:][:-2], atol=1e-4)
    for g in (0.0195, 0.021):
        assert not np.all(np.isfinite(run(g, 300)))


def test_registered():
    w = make("walker", gamma=0.009)
    c = w.cycle()
    assert round(c["theta"], 2) == 0.20                           # Fig. 2, theta* at 0.009
