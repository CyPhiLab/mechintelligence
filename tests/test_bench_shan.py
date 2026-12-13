"""Tilted-beam element of Shan et al. (2015), Adv. Mater. 27:4296 (work in progress).
These tests pin the printed data and the present state of the FE model; they are not yet
a reproduction (module docstring)."""

import numpy as np
import pytest

from mibook.bench.bodies import shan


def test_tables_transcribed():
    t = shan.tables()
    assert t["Ein"][(40.0, 0.12)] == pytest.approx(6.04e-2)
    assert t["Eout"][(40.0, 0.12)] == pytest.approx(5.00e-3)
    assert t["Ein"][(80.0, 0.10)] == "N" and t["Ein"][(15.0, 0.20)] == 0.0
    assert len(t["Ein"]) == len(t["Eout"]) == 18 * 11


def test_s4_peak_and_row_collapse_force():
    # SI Eq. S4 peaks at 0.371 N near u = 0.58 mm; eight beams in a row give 2.97 N,
    # against the measured row collapse force of about 3.1 N (SI, compression tests).
    u = np.linspace(0, 1.5, 15001)
    P = shan.s4(u)
    assert P.max() == pytest.approx(0.371, abs=1e-3) and u[np.argmax(P)] == pytest.approx(0.58, abs=0.01)
    assert abs(8 * P.max() / 3.1 - 1) < 0.05


def test_assembly_rows_collapse_in_sequence():
    # Rows in series (SI Eqs. S5-S9) with a model bistable beam curve P = u(1-u)(2-u)
    # (peak 0.385 at u = 0.42, negative between 1 and 2): the stack's force peaks four
    # times, at 8 alpha_i times the beam's peak, the weakest row (alpha = 0.94) first.
    u = np.linspace(0, 2.6, 2601)
    P = u * (1 - u) * (2 - u)
    run = shan.assembly_curve(u[1:], P[1:], np.linspace(0, 8.0, 1601))
    F = run["F"]
    drops = [i for i in range(1, len(F) - 1) if F[i] > F[i - 1] and F[i + 1] < F[i] - 0.05]
    assert len(drops) == 4
    expected = 8 * np.sort(shan.ALPHA) * P[:1000].max()
    assert np.allclose(F[drops], expected, rtol=0.01)


@pytest.mark.parametrize("theta,tL", [(25.0, 0.12)])
def test_fe_square_ends_present_state(theta, tL):
    pytest.importorskip("jax")
    r = shan.strip_energies(theta, tL, nx=40, ny=4, steps=100)
    table = shan.tables()["Ein"][(theta, tL)]
    assert r["bistable"]                              # as in Table I
    assert 0.7 < r["Ein"] / table < 0.9               # the known 20% gap (docstring)
