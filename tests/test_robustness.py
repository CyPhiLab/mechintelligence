"""Thread T16: the cost of not knowing the ground's stiffness, against the Cramer-Rao bound."""
import numpy as np
import pytest

from mibook import parameters as pm
from mibook import robustness as rb

DESIGNS = (None, 70.0, 1e3, 1e4)


@pytest.fixture(scope="module")
def rows():
    out = {}
    for ks in DESIGNS:
        F = pm.fisher_thermal(ks, "whole")
        out[ks] = rb.cost_of_ignorance(ks, F)
    return out


def test_regret_is_zero_at_the_truth_and_positive_nearby():
    J0, regret = rb.regret_fn(1e3)
    assert abs(regret(0.0)) < 1e-12 * J0
    assert regret(0.1) > 0 and regret(-0.1) > 0


def test_control_helps(rows):
    for ks, r in rows.items():
        assert r["J0"] < r["passive"]


def test_whole_body_fisher_is_the_same_for_every_design(rows):
    F = [r["fisher"] for r in rows.values()]
    assert max(F) - min(F) < 1e-4 * max(F)


def test_second_order_bound_at_the_book_window(rows):
    # 85 ms of whole-body motion: the quadratic formula is within 6% of the expected regret
    for ks, r in rows.items():
        assert r["exact"] == pytest.approx(r["bound"], rel=0.06)


def test_bound_becomes_exact_as_information_grows():
    gaps = []
    for F in (10.0, 100.0, 1000.0):
        r = rb.cost_of_ignorance(None, F)
        gaps.append(abs(r["exact"] / r["bound"] - 1))
    assert gaps[0] > gaps[1] > gaps[2] and gaps[2] < 2e-3


def test_value_of_knowing_the_ground_depends_on_the_design(rows):
    # same information, different curvature: the soft SEA's motor barely moves the foot
    H = {ks: r["H"] / r["J0"] for ks, r in rows.items()}
    assert H[70.0] < 0.1 * H[None]
    assert np.isfinite(list(H.values())).all()
