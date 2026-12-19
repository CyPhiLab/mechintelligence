"""Every approach in one table on six families of linear benchmarks (threads T12, T13)."""
import numpy as np
import pytest

from mibook.bench import compare_all as ca

FAMILIES = ("legs", "network", "vibrissa", "gull parts", "gull wings", "foil")


@pytest.fixture(scope="module")
def res():
    return ca.run()


def _rho(res, fam, a, b):
    names, rho = res[fam]["names"], res[fam]["rho"]
    return rho[names.index(a), names.index(b)]


def test_six_families_and_the_old_table_is_unchanged(res):
    assert tuple(res) == FAMILIES
    row = res["legs"]["rows"]["rigid"]
    assert row["bits"] == pytest.approx(37.7, abs=0.05)
    assert row["emp"] == pytest.approx(8.17, abs=0.01)


def test_three_groups_rank_alike_in_every_family(res):
    groups = ca.clusters(res)
    assert sorted(map(sorted, groups)) == sorted(map(sorted, [
        ["bits", "design", "ib", "shap"], ["mc", "snap", "cap"], ["te1", "sv"]]))
    for fam in FAMILIES:
        assert _rho(res, fam, "bits", "design") >= 0.95
        assert _rho(res, fam, "te1", "sv") == pytest.approx(1.0)
        assert _rho(res, fam, "snap", "cap") >= 0.95


def test_transfer_by_freezing_is_the_one_step_transfer_entropy(res):
    """Sinha and Vaidya's one-step transfer from the input and the one-step transfer entropy
    are the same number, up to the readout noise the latter adds."""
    for fam in FAMILIES:
        for row in res[fam]["rows"].values():
            assert row["sv"] == pytest.approx(row["te1"], rel=0.1, abs=1e-12)


def test_one_step_measures_reverse_on_the_gull(res):
    """Across wrist angles the window bits fall while the one-step transfer entropy rises."""
    assert _rho(res, "gull wings", "bits", "te1") == pytest.approx(-1.0)
    assert _rho(res, "gull parts", "bits", "te1") == pytest.approx(-0.8)
    assert _rho(res, "foil", "bits", "te1") == pytest.approx(1.0)
    rows = res["gull parts"]["rows"]
    assert max(rows, key=lambda k: rows[k]["te1"]) == "speed"
    assert min(rows, key=lambda k: rows[k]["bits"]) == "speed"


def test_property_measures_stand_apart_from_input_measures(res):
    assert _rho(res, "network", "fisher", "fte") > 0.85
    for fam in ("network", "vibrissa"):
        assert _rho(res, fam, "bits", "fisher") < -0.2
    assert _rho(res, "network", "bits", "fte") < -0.2
    assert _rho(res, "legs", "bits", "mcw") == pytest.approx(-1.0)


def test_saturated_measures_are_left_out(res):
    """With the gull's small declared noise a one-bit message already carries a full bit, so
    that measure cannot rank anything there."""
    for fam in ("gull parts", "gull wings", "foil"):
        assert "ib" not in res[fam]["names"]
        assert all(r["ib"] > 0.99 for r in res[fam]["rows"].values())
    assert "mc" not in res["gull wings"]["names"]


def test_added_last_is_not_the_bits_held_alone(res):
    """A part can hold many bits alone and add almost none once the others are known."""
    rows = res["gull parts"]["rows"]
    assert rows["pitch_rate"]["bits"] > 100 and rows["pitch_rate"]["last"] < 0.1
    assert rows["angle_of_attack"]["last"] > 50
    assert _rho(res, "network", "bits", "last") < 0.8


def test_pair_summary_counts(res):
    ps = ca.pair_summary(res)
    assert ("te1", "sv") in ps["always"] and ("bits", "design") in ps["always"]
    assert ("bits", "te1") in ps["reversing"]
    assert ps["reversing"][("bits", "te1")]["gull wings"] == pytest.approx(-1.0)


def test_gull_one_step_measure_is_masked_by_unobserved_states(res):
    """With the whole state known, one gust sample would put 10.6 bits into the pitch rate
    in one step; knowing only the pitch rate's past leaves 1.4. For the speed the two are
    close (2.0 and 1.9)."""
    from mibook.bench import make
    g = make("gull_glider")
    rows = res["gull parts"]["rows"]
    d_rate = ca.direct_step_bits(g, "pitch_rate", "vertical_gust", 1e-2, 100.0)
    d_speed = ca.direct_step_bits(g, "speed", "vertical_gust", 1e-2, 100.0)
    assert d_rate == pytest.approx(10.60, abs=0.02)
    assert rows["pitch_rate"]["te1"] == pytest.approx(1.38, abs=0.01)
    assert d_speed == pytest.approx(1.99, abs=0.02)
    assert rows["speed"]["te1"] == pytest.approx(1.92, abs=0.01)


def test_gull_wings_hide_less_of_the_newest_gust_as_the_wrist_opens(res):
    """Across wrist angles the bits one gust sample would put into the pitch rate with the
    whole state known fall slightly (10.66 to 9.94), the one-step transfer entropy rises
    (0.98 to 1.97), so the bits hidden by the unobserved states fall (9.68 to 7.97)."""
    from mibook.bench import make
    rows = res["gull wings"]["rows"]
    hidden = []
    for w in (100.0, 145.0):
        d = ca.direct_step_bits(make("gull_glider", wrist=w), "pitch_rate", "vertical_gust",
                                1e-2, 100.0)
        hidden.append(d - rows[f"wrist {w:g}"]["te1"])
    assert hidden[0] == pytest.approx(9.68, abs=0.03)
    assert hidden[1] == pytest.approx(7.97, abs=0.03)


def test_next_state_measures_have_no_fixed_relation_to_the_input_bits():
    """What a coordinate's present says about its own next value ranks with the bits about
    the input on the vibrissa, against them on the legs and the gull's wrist angles."""
    r = ca.next_state_agreement()
    assert set(r) == {"legs", "vibrissa", "gull parts", "gull wings"}
    assert r["vibrissa"]["own"] == pytest.approx(1.0)
    assert r["legs"]["own"] == pytest.approx(-0.89, abs=0.01)
    assert r["gull wings"]["own"] == pytest.approx(-1.0)
    assert abs(r["gull parts"]["own"]) <= 0.4
    assert r["legs"]["leak"] == pytest.approx(-0.89, abs=0.01)


def test_numbers_quoted_in_the_note(res):
    """The lowest correlations inside the groups and the property-measure correlations."""
    assert _rho(res, "vibrissa", "bits", "shap") == pytest.approx(0.93, abs=5e-3)
    assert _rho(res, "network", "mc", "cap") == pytest.approx(0.96, abs=5e-3)
    assert min(_rho(res, f, "bits", "design") for f in FAMILIES) == pytest.approx(0.964, abs=1e-3)
    assert _rho(res, "network", "fisher", "fte") == pytest.approx(0.91, abs=5e-3)
    assert _rho(res, "network", "bits", "fisher") == pytest.approx(-0.24, abs=5e-3)
    assert _rho(res, "network", "bits", "fte") == pytest.approx(-0.26, abs=5e-3)
    assert _rho(res, "vibrissa", "bits", "fisher") == pytest.approx(-0.46, abs=5e-3)
