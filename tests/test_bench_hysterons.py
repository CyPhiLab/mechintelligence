"""Beam counter after Kwakernaak and van Hecke (2023), Phys. Rev. Lett. 130: 268204: the
printed update rule with the printed critical strains (0.073, 0.085, 0.092) and peak
strains (0.078, 0.089, 0.099), checked against the pathways and tables in print."""
from itertools import product
from math import log2

import pytest

from mibook import bench
from mibook.bench.bodies import hysterons  # noqa: F401  (registers "beam_counter")
from mibook.bench.bodies.hysterons import (EPS_DAGGER, EPS_PEAK, TABLE_II, Aggregate,
                                           BeamCounter, copy_prob, count_bits,
                                           half_loss_sigma, n_zeros, word_bits)

# Supplement Table III: key, metamaterial, unique state.
TABLE_III = """AA ba [2]; AB ac|ba [1 1]; AC ac|ba [0 1]; BB bb|ca [0 2]; BC ba|ca [0 1];
CA ab|ca [1 0]; CB ac|cb [1 0]; CC cc [0]"""
# Supplement Table IV.
TABLE_IV = """AAA baa [3]; AAB aac|baa [1 2]; AAC aac|baa [0 2];
ABA aab|aca|baa [1 2 1]; ABB aab|aca|baa [0 2 1]; ABC aca|baa [1 1];
ACA aaa|aca|bba [0 0 2]; ACB aaa|acb|bca [0 0 2]; ACC aca|bca [0 1];
BAA aba|baa|caa [2 0 3]; BAB aba|baa|caa [1 0 3]; BAC aba|baa|caa [1 0 2];
BBA aab|bba|caa [1 0 3]; BBB bbb|caa [0 3]; BBC bba|caa [0 2];
BCA bca|cba [0 2]; BCB bcb|cca [0 2]; BCC bac|caa [0 1];
CAA aba|caa [2 0]; CAB aba|cac [1 1]; CAC aba|cac [1 0];
CBA aab|aca|cba [1 2 0]; CBB aca|cbb [2 0]; CBC aca|cba [1 0];
CCA aab|cca [1 0]; CCB aac|ccb [1 0]; CCC ccc [0]"""


def _rows(table):
    for row in table.replace("\n", " ").split(";"):
        key, name, state = row.split(maxsplit=2)
        yield key, name, tuple(int(x) for x in state.strip("[] ").split())


def test_registered_default_is_the_fig2_counter():
    c = bench._REGISTRY["beam_counter"].factory()
    assert c.n == 11 and c.reset() == (1,) + (0,) * 10


def test_fig2b_counts_down_from_ten():
    """Fig. 2b: n = 11 cells cycled to eps_M = 0.099 evolve {100...0} -> {110...0} -> ...
    -> {111...1}, 'counting down from sigma = 10 to sigma = 0'."""
    c = BeamCounter.from_letters("b" * 10)
    path = c.pathway([0.099] * 12)
    assert path[1] == (1, 1) + (0,) * 9
    assert [n_zeros(s) for s in path] == [10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 0, 0]


def test_two_phases_of_one_cycle():
    """Fig. 3 and Supplement D: {10} -> {11}; {00}, {01}, {11} are unchanged. The copy
    happens on the way down, after the s-beam has snapped on the way up."""
    c = BeamCounter.from_letters("b")
    assert c.up((1, 0), 0.089) == (1,) and c.down((1, 0), (1,)) == (1, 1)
    assert c.cycle((1, 0), 0.089) == (1, 1)
    for s in ((0, 0), (0, 1), (1, 1)):
        assert c.cycle(s, 0.089) == s
    assert c.cycle((1, 0), 0.078) == (1, 0)                       # below eps†_b: no copy


def test_fig2c_transient_of_three_cycles():
    """Fig. 2c: the state {01000111010} reaches the absorbing state 'after only tau = 3
    cycles, as the largest number of 0s to the right of a 1 is equal to three'."""
    c = BeamCounter.from_letters("b" * 10)
    s0 = tuple(int(x) for x in "01000111010")
    assert c.transient(s0, 0.099) == 3
    assert c.pathway([0.099] * 3, s0) == [s0, tuple(int(x) for x in "01100111111"),
                                          tuple(int(x) for x in "01110111111"),
                                          tuple(int(x) for x in "01111111111")]


def test_fig4a_three_counters_count_three_amplitudes():
    """Sect. III: from {3,3,3} a single cycle A, B or C gives {2,3,3}, {2,2,3}, {2,2,2};
    the word BAC gives {3,3,3} -> {2,2,3} -> {1,2,3} -> {0,1,2}."""
    agg = Aggregate.from_name("aaa|bbb|ccc")
    assert [agg.sigmas(x) for x in "ABC"] == [(2, 3, 3), (2, 2, 3), (2, 2, 2)]
    assert agg.pathway("BAC") == [(3, 3, 3), (2, 2, 3), (1, 2, 3), (0, 1, 2)]


def test_fig4c_transition_graph_of_bac():
    """Fig. 4c: 3 -(B,C)-> 2 -(A,B,C)-> 1 -(C)-> 0; A leaves 3, and A, B leave 1, unchanged."""
    g = BeamCounter.from_letters("bac").transition_graph()
    by_sigma = {n_zeros(s): {a: n_zeros(t) for a, t in d.items()} for s, d in g.items()}
    assert by_sigma == {3: dict(A=3, B=2, C=2), 2: dict(A=1, B=1, C=1),
                        1: dict(A=1, B=1, C=0), 0: dict(A=0, B=0, C=0)}


def test_fig4e_bac_tells_the_order():
    """Fig. 4e: of the six orders of A, B, C only BAC brings the bac counter to 0; the
    others give 1. Sigma = 0 is also reached by BBC and CCC (text)."""
    bac = BeamCounter.from_letters("bac")
    out = {w: n_zeros(bac.run(w)) for w in ("ABC", "ACB", "BAC", "BCA", "CAB", "CBA")}
    assert out == dict(ABC=1, ACB=1, BAC=0, BCA=1, CAB=1, CBA=1)
    assert n_zeros(bac.run("BBC")) == 0 and n_zeros(bac.run("CCC")) == 0


def test_fig4f_lock_opens_only_for_BAC():
    """Fig. 4f: 'Out of all three-character strings, BAC is the only one that yields the
    collective state {0, 1, 2, 0}' in aaa|bbb|ccc|bac."""
    agg = Aggregate.from_name("aaa|bbb|ccc|bac")
    assert agg.sigmas("BAC") == (0, 1, 2, 0)
    assert agg.words_reaching((0, 1, 2, 0), 3) == ["BAC"]
    assert agg.words_reaching((0, 1, 2, 0), 4) == ["ABAC", "BAAC", "BACA"]


def test_longer_lock_state_differs_from_print():
    """The text says aaaa|bbb|ccc|bac 'only reaches state {0, 1, 2, 0} for input BAC'
    among all input sequences. With the printed rule, BAC leaves the four-step a counter
    at 1, so the state is {1, 1, 2, 0}; that state is reached by BAC alone (all words up
    to length 7 checked), while {0, 1, 2, 0} is reached by ABAC, BAAC, BACA and longer."""
    agg = Aggregate.from_name("aaaa|bbb|ccc|bac")
    assert agg.sigmas("BAC") == (1, 1, 2, 0)
    for length in range(8):
        hits = agg.words_reaching((1, 1, 2, 0), length)
        assert hits == (["BAC"] if length == 3 else [])
    assert agg.words_reaching((0, 1, 2, 0), 3) == []
    assert agg.words_reaching((0, 1, 2, 0), 4) == ["ABAC", "BAAC", "BACA"]


@pytest.mark.parametrize("table,n_rows", [(TABLE_III, 8), (TABLE_IV, 27)])
def test_supplement_tables_of_unique_states(table, n_rows):
    """Supplement Tables III and IV: each metamaterial reaches the printed state for its
    key, and for no other word of the same length."""
    rows = list(_rows(table))
    assert len(rows) == n_rows
    for key, name, state in rows:
        agg = Aggregate.from_name(name)
        assert agg.sigmas(key) == state, (key, name)
        assert agg.words_reaching(state, len(key)) == [key], (key, name)


def test_supplement_fig8_graph_of_aba_baa_caa():
    """Supplement E and Fig. 8, aggregate aba|baa|caa from {3,3,3}. The states reached by
    exactly one three-letter word are the nine printed ones (the text announces 'eight'
    and lists nine). The states reached by exactly one word of any length are the seven
    printed ones. The graph has 23 states, as drawn."""
    agg = Aggregate.from_name("aba|baa|caa")
    words3, words_all = {}, {}
    for length in range(8):                       # at most 3 x 3 changes: 7 is past the end
        for w in product("ABC", repeat=length):
            s = agg.sigmas(w)
            words_all.setdefault(s, []).append(w)
            if length == 3:
                words3.setdefault(s, []).append(w)
    assert {s for s, v in words3.items() if len(v) == 1} == {
        (1, 0, 2), (1, 2, 2), (0, 0, 2), (1, 2, 3), (1, 0, 3), (2, 3, 3), (0, 1, 2),
        (2, 0, 0), (2, 0, 3)}
    assert {s for s, v in words_all.items() if len(v) == 1} == {
        (3, 3, 3), (2, 1, 1), (2, 2, 3), (1, 1, 2), (1, 1, 3), (2, 1, 3), (2, 2, 2)}
    assert len(words_all) == 23


def test_measured_thresholds_of_table_II_give_the_same_pathways():
    """Supplement Table II: 'our driving amplitudes bracket all the measured values', so
    the measured critical strains give the same pathways as the nominal ones."""
    for word in product("ABC", repeat=3):
        for name, th in TABLE_II.items():
            assert BeamCounter(th).run(word) == BeamCounter.from_letters(name).run(word)
    margins = [abs(EPS_PEAK[p] - e) for th in TABLE_II.values() for e in th for p in "ABC"]
    assert min(margins) == pytest.approx(0.0005, abs=1e-9)        # A against the b cell of bac


def test_noise_free_limit_and_copy_probability():
    assert copy_prob(0.089, 0.085, 0.0) == 1.0 and copy_prob(0.078, 0.085, 0.0) == 0.0
    assert copy_prob(0.089, EPS_DAGGER["b"], 0.003) == pytest.approx(0.9088, abs=1e-4)
    c = BeamCounter.from_letters("bac")
    for w in ("BAC", "CCA", "AAB"):
        assert c.distribution(w, 0.0) == {c.run(w): 1.0}
    d = c.distribution("BAC", 0.004)
    assert sum(d.values()) == pytest.approx(1.0)


def test_baseline_bits_about_the_number_of_cycles():
    """Baseline 1: the n = 11 counter of b cells driven by K cycles of type B, K uniform
    on 0..10. Bits the final state holds about K, against the threshold noise."""
    assert count_bits(0.0) == pytest.approx(log2(11))
    vals = {s: count_bits(s) for s in (0.001, 0.002, 0.003, 0.004, 0.006, 0.01)}
    ref = {0.001: 3.457, 0.002: 2.968, 0.003: 2.294, 0.004: 1.910, 0.006: 1.542, 0.01: 1.274}
    for s in ref:
        assert vals[s] == pytest.approx(ref[s], abs=2e-3)
    assert list(vals.values()) == sorted(vals.values(), reverse=True)
    assert half_loss_sigma(count_bits) == pytest.approx(0.00476, abs=2e-5)
    # a larger margin (cycle C, margin 0.014 instead of 0.004) moves the loss to larger noise
    assert count_bits(0.003, cycle="C") == pytest.approx(log2(11), abs=1e-3)
    assert half_loss_sigma(lambda s: count_bits(s, cycle="C")) == pytest.approx(0.01666, abs=1e-4)
    # very large noise: every copy is a coin toss, and the count is still partly readable
    assert count_bits(1.0) == pytest.approx(0.921, abs=2e-3)


def test_baseline_bits_about_the_driving_word():
    """Baseline 2: aaa|bbb|ccc|bac driven by one of the 27 three-letter words. Without
    noise the 27 words reach 16 distinct states, 3.778 of the log2(27) = 4.755 bits."""
    agg = Aggregate.from_name("aaa|bbb|ccc|bac")
    states = [agg.sigmas(w) for w in product("ABC", repeat=3)]
    assert len(set(states)) == 16
    assert word_bits(0.0) == pytest.approx(3.778, abs=1e-3)
    ref = {0.001: 3.763, 0.002: 3.295, 0.003: 2.659, 0.004: 2.127, 0.006: 1.468, 0.01: 0.802}
    for s in ref:
        assert word_bits(s) == pytest.approx(ref[s], abs=2e-3)
    assert half_loss_sigma(word_bits) == pytest.approx(0.00459, abs=2e-5)
    assert word_bits(1.0) < 1e-3                                   # all margins swamped
