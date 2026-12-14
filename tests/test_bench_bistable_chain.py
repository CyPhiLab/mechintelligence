"""Test body (not from the literature): chain of bistable elements in series (hysterons), driven by a force at its end.
Standard results named without source: a quartic double well of barrier dE and wells at
+-a switches at the critical force 8 dE / (3 sqrt(3) a); in series every element carries
the same force, so elements switch in order of their critical forces. Bense and van Hecke
(2021, PNAS, 'Complex pathways and memory in compressed corrugated sheets'): without
interactions between hysterons, pathways show 'return point memory (RPM) ... to return to
a previous state when the driving revisits an extremum'."""
import numpy as np
import pytest

from mibook.bench import make
from mibook.bench.bodies.nonlinear import mesostate

RATE, DT = 0.02, 0.02


@pytest.fixture(scope="module")
def chain():
    sim = make("bistable_chain", n_el=6, barrier=8.0, spread=0.5, sigma_T2=1.0, seed=3)
    sim.sigma_T2 = 0.0           # barriers stay at 8 units; the ramps run without noise
    return sim


def ramp(sim, forces, q=None, v=None):
    """Quasi-static ramp through the listed force values (linear pieces at RATE); returns
    the force history, mesostates, and the final state."""
    path = [forces[0]]
    for f in forces[1:]:
        n = max(2, int(abs(f - path[-1]) / (RATE * DT)))
        path.extend(np.linspace(path[-1], f, n)[1:])
    u = np.array(path)[:, None, None]
    out, (q, v) = sim.simulate(len(path), DT, 1, u=u, rng=np.random.default_rng(0),
                               parts=("whole",), q_init=q, v_init=v)
    qs = out["whole"][:, 0, :sim.n]
    states = mesostate(sim, qs)
    return np.array(path), states, q, v


def test_single_element_switches_at_the_critical_force():
    """A slow force ramp snaps one element at 8 dE / (3 sqrt(3) a) (to the ramp lag)."""
    el = make("bistable_chain", n_el=1, barrier=8.0, spread=0.0, sigma_T2=1.0)
    el.sigma_T2 = 0.0
    F, S, _, _ = ramp(el, [0.0, 1.3 * el.critical_forces[0]], q=el.q0[None].copy(),
                      v=np.zeros((1, 1)))
    np.testing.assert_allclose(F[np.argmax(S[:, 0])], el.critical_forces[0], rtol=0.01)


def test_chain_switches_near_the_critical_forces(chain):
    """In the chain each element snaps near its own critical force, but not exactly: when
    one element snaps, the inertial overshoot can set off another early (an avalanche), so
    elements of a dynamic chain interact even in series."""
    F, S, _, _ = ramp(chain, [0.0, 1.3 * chain.critical_forces.max()],
                      q=chain.q0[None].copy(), v=np.zeros((1, chain.n)))
    first = np.array([F[np.argmax(S[:, e])] for e in range(chain.n)])
    assert np.all(S[-1]) and np.all(np.abs(first / chain.critical_forces - 1) < 0.2)


def test_return_point_memory(chain):
    fc = np.sort(chain.critical_forces)
    F1 = 0.5 * (fc[3] + fc[4])                 # four elements switched
    F2 = -0.5 * (fc[1] + fc[2])                # back down: some switch back
    q0 = chain.q0[None].copy()
    _, S1, q, v = ramp(chain, [0.0, F1], q=q0, v=np.zeros((1, chain.n)))
    state_F1 = S1[-1].copy()
    _, S2, q, v = ramp(chain, [F1, F2, F1], q=q, v=v)
    assert not np.array_equal(S2[len(S2) // 2], state_F1)       # the sub-loop changed it
    np.testing.assert_array_equal(S2[-1], state_F1)             # and returned to it
