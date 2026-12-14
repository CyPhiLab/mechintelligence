"""Item 2: measures of different approaches on the same linear bodies (thread T12)."""
import numpy as np
import pytest

from mibook.bench import compare


@pytest.fixture(scope="module")
def res():
    return compare.run()


def test_leg_designs_force_measures_agree_and_mcw_reverses(res):
    names, rho = res["legs"]["names"], res["legs"]["rho"]
    force = [names.index(m) for m in ("bits", "di", "te1", "mc", "snap", "cap")]
    assert np.allclose(rho[np.ix_(force, force)], 1.0)
    assert np.allclose(rho[names.index("mcw"), force], -1.0)


def test_leg_empowerment_peaks_at_intermediate_stiffness(res):
    rows = res["legs"]["rows"]
    emp = {k: v["emp"] for k, v in rows.items()}
    assert emp["SEA 3000"] > emp["rigid"] > emp["SEA 70"]


def test_network_input_measures_agree_and_the_hold_is_read_at_its_springs(res):
    """Hauser network (linearized): window information and the DI rate rank the nodes alike;
    the Fisher information about the hold is only weakly related to them."""
    names, rho = res["network"]["names"], res["network"]["rho"]
    assert rho[names.index("bits"), names.index("di")] > 0.9
    assert rho[names.index("bits"), names.index("mc")] > 0.7
    assert abs(rho[names.index("bits"), names.index("fisher")]) < 0.4


def test_vibrissa_force_and_contact_point_are_held_in_different_places(res):
    names, rho = res["vibrissa"]["names"], res["vibrissa"]["rho"]
    assert rho[names.index("bits"), names.index("fisher")] < -0.3
    rows = res["vibrissa"]["rows"]
    bits = {k: v["bits"] for k, v in rows.items()}
    emp = {k: v["emp"] for k, v in rows.items()}
    assert min(bits, key=bits.get) == "dof0" and max(emp, key=emp.get) in ("dof0", "dof23")
