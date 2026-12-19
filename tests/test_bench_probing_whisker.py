"""Moving to learn on a second body: a whisker pressed against a spring (T12, T17)."""
import numpy as np
import pytest

from mibook.bench import probing as P
from mibook.bench import probing_whisker as W

# ratio k_o / k_w: best probe at 85 ms (Hz), object mode (Hz), its share of strain energy
SHORT = {0.1: (61.6, 62.4, 0.08), 0.3: (66.7, 67.2, 0.20), 1.0: (157.6, 80.2, 0.39),
         3.0: (172.3, 100.5, 0.38), 10.0: (219.2, 216.3, 0.42), 30.0: (604.1, 600.6, 0.39),
         100.0: (767.6, 761.9, 0.30)}


def test_whisker_stiffness_at_the_contact_point():
    assert W.whisker_stiffness() == pytest.approx(0.01391, rel=1e-3)


@pytest.mark.parametrize("ratio", sorted(SHORT))
def test_short_window_table(ratio):
    f_probe, f_obj, share = SHORT[ratio]
    s = W.study(ratio)
    assert s["f_probe"] == pytest.approx(f_probe, abs=0.5)
    assert s["f_object"] == pytest.approx(f_obj, abs=0.1)
    assert s["object_share"] == pytest.approx(share, abs=0.01)
    # the probe sits at one of the body's modes, within half the window's resolution
    assert abs(s["f_probe"] - s["probe_mode"]["f_hz"]) < 0.5 / P.T_SHORT
    # the long-window gain always peaks at the object mode: no other mode is nearer the peak
    f_modes = [m["f_hz"] for m in P.modes(W.builder(ratio))]
    assert min(f_modes, key=lambda f: abs(f - s["f_peak"])) == s["f_object"]


def test_object_mode_rule_fails_where_a_slow_object_mode_meets_a_competitor():
    """At ratios 1 and 3 the object mode needs about a second to ring up (zeta 0.002) and
    the probe takes the next mode, which is 3.5 times better damped; with 340 ms the probe
    returns to the object mode at ratio 1 but not at ratio 3."""
    for r in (1.0, 3.0):
        s = W.study(r)
        assert s["object_zeta"] == pytest.approx(0.0020, abs=1e-4)
        assert 0.75 < s["ringup"] < 1.0
        assert s["probe_mode"]["f_hz"] != s["f_object"]
        assert s["probe_mode"]["zeta"] / s["object_zeta"] == pytest.approx(3.55, abs=0.05)
    assert W.study(1.0, P.T_LONG)["f_probe"] == pytest.approx(80.3, abs=0.5)
    assert W.study(3.0, P.T_LONG)["f_probe"] == pytest.approx(171.0, abs=0.5)
    for r in (0.1, 0.3, 10.0, 30.0, 100.0):
        s = W.study(r)
        assert s["probe_mode"]["f_hz"] == s["f_object"]


def test_numbers_quoted_in_the_note():
    ring = {0.1: 0.96, 0.3: 0.97, 1.0: 0.98, 3.0: 0.78, 10.0: 0.08, 30.0: 0.02, 100.0: 0.01}
    for r, t in ring.items():
        assert W.study(r)["ringup"] == pytest.approx(t, abs=0.006)
    zeta = {10.0: 0.0093, 30.0: 0.0177, 100.0: 0.0276}
    for r, z in zeta.items():
        assert W.study(r)["object_zeta"] == pytest.approx(z, abs=1e-4)
    m1, m3 = W.study(1.0)["probe_mode"], W.study(3.0)["probe_mode"]
    assert m1["f_hz"] == pytest.approx(155.5, abs=0.1)
    assert m3["f_hz"] == pytest.approx(170.6, abs=0.1)
    assert m3["ground_share"] == pytest.approx(0.28, abs=0.005)
