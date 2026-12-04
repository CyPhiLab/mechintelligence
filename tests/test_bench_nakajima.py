"""Task layer of Nakajima et al. (2013), Front. Comput. Neurosci. 7:91.

Targets quoted from the paper: Table 2 (linear-regressor MSE, mean +- SD over 20 trials)
and the Fig. 4C axis ranges of the target time series. The arm itself is not built yet
(it needs Kang et al. 2011, 2012)."""

import numpy as np
import pytest

from mibook.bench.bodies import nakajima as nk


@pytest.fixture(scope="module")
def lr():
    return nk.linear_regressor_mse(n_trials=20, seed=0)


@pytest.mark.parametrize("task", list(nk.TARGETS))
def test_linear_regressor_matches_table2(lr, task):
    # Table 2 prints 1.01e-6, 5.05e-4, 9.28e-4. The trial details the paper leaves open
    # (target history before the washout, the exact T_ini draw) move these by a few
    # percent; we accept 15%. The SD over trials is printed as 2-3% and we check it too.
    mean, sd = nk.TABLE2_LINEAR[task]
    got = lr[task]
    assert abs(got.mean() / mean - 1) < 0.15, (task, got.mean(), mean)
    assert got.std() / got.mean() < 0.05


def test_fig4_target_ranges():
    # Fig. 4C plots the 2nd order target within 0.18-0.20, the 10th order within
    # 0.16-0.28, and the Volterra target up to about 0.12-0.14.
    u = nk.input_signal(np.arange(20000))
    y2, y10, yv = nk.second_order(u)[5000:], nk.tenth_order(u)[5000:], nk.volterra(u)[5000:]
    assert 0.178 < y2.min() and y2.max() < 0.202
    assert 0.155 < y10.min() and y10.max() < 0.285
    assert 0.09 < yv.max() < 0.14


def test_printed_volterra_scale_is_inconsistent():
    # With the printed A = 0.0001 the Volterra target is ten times smaller than Fig. 4C
    # shows and the regressor's MSE is about 100 times below Table 2.
    u = nk.input_signal(np.arange(20000))
    assert nk.volterra(u, A=nk.VOLTERRA_A_PRINTED)[5000:].max() < 0.02


def test_volterra_double_sum():
    # The separable form equals the double sum of Eq. 22 at one time.
    u = nk.input_signal(np.arange(1000))
    y = nk.volterra(u)
    t = 600
    tau = np.arange(201)
    h = np.exp(-((tau[:, None] * nk.DT - 0.1) ** 2 + (tau[None, :] * nk.DT - 0.1) ** 2)
               / (2 * 0.05 ** 2))
    w = u[t - tau]
    assert np.isclose(y[t + 1], nk.VOLTERRA_A * w @ h @ w)


def test_limit_cycles_are_attracting():
    # Standard: Van der Pol's limit cycle has amplitude about 2 for mu = 1. The quadratic
    # system (Eq. 28) settles on a closed orbit from inside and outside.
    x = nk.limit_cycle(nk.van_der_pol, [0.1, 0.0], 5000)
    assert abs(np.abs(x[-1000:, 0]).max() - 2.0) < 0.02
    a = nk.limit_cycle(nk.quadratic_cycle, [0.01, 0.0], 5000)[-1000:]
    b = nk.limit_cycle(nk.quadratic_cycle, [2.0, 2.0], 5000)[-1000:]
    assert np.isclose(np.abs(a).max(), np.abs(b).max(), rtol=1e-3)


def test_arm_rest_and_drive():
    pytest.importorskip("mujoco")
    arm = nk.NakajimaArm()
    L = arm.run(np.zeros(50))
    # At rest the 80 springs sit at their rest lengths (about H = 0.02 m).
    assert L.shape == (50, 80)
    assert np.allclose(L, arm.model.tendon_lengthspring[:, 0], atol=1e-9)
    L = arm.run(15 / 0.2 * nk.input_signal(np.arange(1000)))
    assert np.all(np.isfinite(L)) and L.std(0).max() > 1e-5


@pytest.fixture(scope="module")
def arm_runs():
    pytest.importorskip("mujoco")
    u, ys, tr, ev = nk.trial(np.random.default_rng(1))
    lr = {k: nk.fit_readout(np.c_[u, np.ones_like(u)], y, tr, ev) for k, y in ys.items()}
    arm = nk.NakajimaArm()
    out = {}
    for R in (15, 60):
        L = arm.run(R / 0.2 * u)
        X = np.c_[L, np.ones(len(L))]
        out[R] = {k: nk.fit_readout(X, y, tr, ev) / lr[k] for k, y in ys.items()}
    return out


def test_arm_beats_linear_regressor(arm_runs):
    # Nakajima et al. 2013, Sect. 3.1 and Table 2: at R = 60 the arm's output has a lower
    # MSE than the linear regressor on all three tasks. The paper's margins (ratios 0.18,
    # 0.0075, 0.096) depend on unprinted masses and are not a target here.
    assert all(r < 0.8 for r in arm_runs[60].values()), arm_runs[60]


def test_arm_error_falls_with_rotation_range(arm_runs):
    # Fig. 5A: small R (around 15) gives the highest errors on every task.
    assert all(arm_runs[60][k] < arm_runs[15][k] for k in nk.TARGETS), arm_runs
