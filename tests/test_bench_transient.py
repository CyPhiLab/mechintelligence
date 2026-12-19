"""Thread T8: arrival, persistence and finite-horizon capacity on linear Gaussian bodies."""
import functools

import numpy as np
import pytest

from mibook import bench, chain as ch
from mibook.bench import linear as L, transient as tr

FS, Q = 4000.0, 1e4          # legs and chain: sampling rate and event variance


@functools.lru_cache(maxsize=None)
def _chain(b=0.5):
    return tr.uniform_chain(n=12, b=b)


@functools.lru_cache(maxsize=None)
def _chain_curves(b=0.5):
    c = _chain(b)
    return [tr.arrival_curve(c, f"node{j}", q=Q, fs=FS, n_steps=2000) for j in range(12)]


@functools.lru_cache(maxsize=None)
def _leg(name):
    return bench.make("rigid") if name == "rigid" else bench.make("sea", ks=float(name))


# -- arrival ---------------------------------------------------------------------------------

def test_arrival_curve_is_monotone_and_matches_direct_covariance():
    """The filter formula equals 1/2 log det from the stacked covariance of a short record."""
    body = _leg("1000.0")
    n_t, eps = 12, 1e-6
    curve = tr.arrival_curve(body, "rotor", q=Q, fs=FS, n_steps=n_t, eps=eps)
    assert np.all(np.diff(curve) >= -1e-12)
    s = body.discretize(1.0 / FS, "force")
    C = body.part("rotor")
    S = np.zeros((n_t, n_t))
    Apow = [np.linalg.matrix_power(s.Ad, k) for k in range(n_t)]
    for i in range(n_t):
        for j in range(i + 1):
            S[i, j] = S[j, i] = (C @ Apow[i - j] @ s.P @ C.T).item()
    S += eps ** 2 * np.eye(n_t)
    h = np.array([0.0] + [(C @ Apow[k - 1] @ s.Bd).item() for k in range(1, n_t)])
    for T in (3, 7, 11):
        hh, SS = h[:T + 1], S[:T + 1, :T + 1]
        direct = 0.5 * np.log2(1.0 + Q * hh @ np.linalg.solve(SS, hh))
        assert curve[T] == pytest.approx(direct, rel=1e-6)


def test_arrival_time_interpolates():
    curve = np.array([0.0, 1.0, 3.0, 4.0, 4.0])
    assert tr.arrival_time(curve, fs=10.0, frac=0.5) == pytest.approx(0.15)
    assert tr.arrival_time(curve, fs=10.0, frac=1.0) == pytest.approx(0.3)


def test_chain_arrival_grows_linearly_at_the_wave_speed():
    curves = _chain_curves()
    t50 = np.array([tr.arrival_time(c, FS) for c in curves])
    t10 = np.array([tr.arrival_time(c, FS, 0.1) for c in curves])
    assert np.all(np.diff(t50) > 0) and np.all(np.diff(t10) > 0)
    j = np.arange(12)
    slope, icpt = np.polyfit(j, t50, 1)
    resid = t50 - (slope * j + icpt)
    assert np.max(np.abs(resid)) < 2.0e-3                 # within 2 ms of a line over 35 ms
    wave = np.sqrt(1e4 / 0.1)                             # 316.2 links per second
    assert 1.0 / slope == pytest.approx(298.8, rel=5e-3)
    assert 0.9 < (1.0 / slope) / wave < 1.0
    assert 1.0 / np.polyfit(j, t10, 1)[0] == pytest.approx(344.3, rel=5e-3)
    assert t50[11] == pytest.approx(35.1e-3, rel=1e-2)
    for c in curves:                                      # levelled off within the record
        assert c[1000] / c[-1] > 0.998


def test_low_frequency_group_delay_does_not_grow_with_distance():
    c = _chain()
    gd = [tr.group_delay(c, f"node{j}", f_hz=1.0) for j in (0, 5, 11)]
    assert gd[0] == pytest.approx(0.507e-3, rel=1e-2)
    assert gd[2] == pytest.approx(0.511e-3, rel=1e-2)
    assert max(gd) - min(gd) < 1e-5                       # against 35 ms of arrival time


def test_chain_final_bits():
    fin = np.array([c[-1] for c in _chain_curves()])
    assert fin[0] == pytest.approx(4.887, abs=2e-3)
    assert fin[1] == pytest.approx(2.493, abs=2e-3)
    assert fin[11] == pytest.approx(2.397, abs=2e-3)
    assert fin[1:].max() - fin[1:].min() < 0.26
    t50 = np.array([tr.arrival_time(c, FS) for c in _chain_curves()]) * 1e3
    for j, bits, t in ((3, 2.37, 8.7), (5, 2.34, 16.3), (7, 2.33, 24.5), (9, 2.25, 29.1)):
        assert fin[j] == pytest.approx(bits, abs=0.006)
        assert t50[j] == pytest.approx(t, abs=0.06)
    assert t50[0] == pytest.approx(0.29, abs=0.005) and t50[1] == pytest.approx(1.4, abs=0.05)
    big = tr.arrival_curve(_chain(2.0), "node11", q=Q, fs=FS, n_steps=2000)
    assert big[-1] == pytest.approx(1.834, abs=2e-3)      # larger dampers, fewer final bits


@pytest.mark.parametrize("b,one_sample,slow", [(0.5, 0.0306, 0.4764), (2.0, 0.0172, 0.1853)])
def test_static_law_fails_for_one_sample_and_holds_for_a_slow_event(b, one_sample, slow):
    """Final signal-to-noise ratio of the far node over that of the contact node."""
    c = _chain(b)
    law = ch.static_law(1e4, 5.0, np.full(11, 1e4), np.full(11, b), 11)
    snr = lambda z: float(np.sum(z ** 2))
    kw = dict(fs=FS, n_steps=2000)
    r1 = snr(tr.event_innovations(c, "node11", **kw)) / snr(tr.event_innovations(c, "node0", **kw))
    assert r1 == pytest.approx(one_sample, rel=2e-2)
    assert r1 < 0.1 * law
    width = 0.5
    t = np.arange(int(6 * width * FS)) / FS
    prof = np.exp(-0.5 * ((t - 3 * width) / width) ** 2)
    kw = dict(fs=FS, n_steps=len(t) + 6000, profile=prof)
    r2 = snr(tr.event_innovations(c, "node11", **kw)) / snr(tr.event_innovations(c, "node0", **kw))
    assert r2 == pytest.approx(slow, rel=2e-3)
    assert r2 == pytest.approx(law, rel=2e-3)


# -- persistence -----------------------------------------------------------------------------

def test_single_mode_snapshot_decays_at_twice_zeta_omega():
    """Rigid leg: one mode with damping rate zeta*omega = 75 per second."""
    body = _leg("rigid")
    lam = np.linalg.eigvals(body.A)
    assert tr.visible_rates(body, "rotor")[0] == pytest.approx(-lam.real.max())
    p = tr.persistence(body, "rotor", q=Q, fs=FS, n_steps=2000)
    assert p["predicted_rate"] == pytest.approx(150.0, rel=1e-9)
    assert p["decay_rate"] == pytest.approx(150.0, rel=1e-3)
    # the envelope: snr at successive local maxima falls by exp(-2 zeta omega dt)
    snr = tr.snapshot_snr(body, "rotor", q=Q, fs=FS, n_steps=400)
    i = np.arange(1, 399)
    pk = i[(snr[i] > snr[i - 1]) & (snr[i] > snr[i + 1])]
    assert len(pk) >= 3
    rate = -np.log(snr[pk[2]] / snr[pk[1]]) / ((pk[2] - pk[1]) / FS)
    assert rate == pytest.approx(150.0, rel=0.03)


def test_chain_late_decay_is_twice_slowest_visible_rate():
    c = _chain()
    p = tr.persistence(c, "node11", q=Q, fs=FS, n_steps=100000)
    assert p["predicted_rate"] == pytest.approx(0.1919, rel=1e-3)
    assert p["decay_rate"] == pytest.approx(p["predicted_rate"], rel=1e-3)
    assert p["peak_time"] == pytest.approx(42.75e-3, abs=0.5e-3)


def test_record_never_forgets_but_snapshot_does():
    body = _leg("1000.0")
    curve = tr.arrival_curve(body, "rotor", q=Q, fs=FS, n_steps=2000)
    snap = tr.snapshot_curve(body, "rotor", q=Q, fs=FS, n_steps=2000)
    assert curve[-1] == pytest.approx(0.1996, rel=2e-3)
    assert np.all(np.diff(curve) >= -1e-12)
    assert snap.max() == pytest.approx(0.0541, rel=2e-3)
    assert snap[-1] < 1e-10
    assert np.all(snap <= curve + 1e-12)                  # a snapshot is part of the record


def test_snapshot_snr_sums_to_memory_capacity():
    """sum_t snr_t = lam, and lam / (1 + lam) is the linear memory capacity."""
    for name, part in (("rigid", "rotor"), ("1000.0", "rotor"), ("1000.0", "link")):
        body = _leg(name)
        p = tr.persistence(body, part, q=Q, fs=FS, n_steps=3000, eps=0.0)
        m = L.memory_capacity(body, part, "force", Q, FS)
        assert p["snr_sum"] == pytest.approx(m["lam"][0], rel=1e-6)
        assert p["snr_sum"] / (1 + p["snr_sum"]) == pytest.approx(m["mc"], rel=1e-6)


# -- capacity --------------------------------------------------------------------------------

def test_capacity_agrees_with_empowerment_at_one_step():
    body = _leg("1000.0")
    for part in ("rotor", "link"):
        mine = tr.capacity_curve(body, part, power=Q, fs=FS, horizons=(1,), eps=1e-9,
                                 prior=L.prior_rest(body))[0]
        ref = L.empowerment(body, "force", part, horizon=1, power=Q, fs=FS, eps=1e-9)
        assert mine == pytest.approx(ref, rel=1e-6)
        # the record holds at least what its last sample holds
        many = tr.capacity_curve(body, part, power=Q, fs=FS, horizons=(40,), eps=1e-9,
                                 prior=L.prior_rest(body))[0]
        assert many >= L.empowerment(body, "force", part, horizon=40, power=40 * Q, fs=FS,
                                     eps=1e-9)


def test_capacity_beats_white_input_and_any_random_input():
    body = _leg("200.0")
    T = 60
    cap = tr.capacity_curve(body, "rotor", power=Q, fs=FS, horizons=(T,))[0]
    white = L.white_input_bits(body, "rotor", "force", Q, T + 1, FS, eps=1e-9)
    assert cap > white
    assert L.di_rate(body, "rotor", "force", Q, eps=1e-9) == pytest.approx(0.0291, rel=5e-3)
    s = body.discretize(1.0 / FS, "force")
    C = body.part("rotor")
    U = np.zeros((T + 1, 1, T))
    U[np.arange(T), 0, np.arange(T)] = 1.0
    Z = L.Filter.build(s, C, T + 1, 1e-9).whiten(L.responses(s, C, U))
    rng = np.random.default_rng(0)
    for _ in range(50):
        M = rng.standard_normal((T, T))
        S = M @ M.T
        S *= Q * T / np.trace(S)
        assert L.bits_from_gram(Z @ S @ Z.T) <= cap + 1e-9


LEG_CAP = [  # design, part, rate (bits per sample), offset (bits), offset from rest (bits)
    ("rigid", "rotor", 1.775, -0.80, 0.01),
    ("200.0", "rotor", 0.1123, -0.54, -0.52),
    ("1000.0", "rotor", 0.2216, -0.80, None),
    ("10000.0", "rotor", 0.4239, -1.23, -0.35),
    ("200.0", "link", 1.745, -0.82, None),
    ("10000.0", "link", 1.558, -1.08, None),
]


@pytest.mark.parametrize("name,part,rate,offset,rest", LEG_CAP)
def test_capacity_is_linear_with_the_steady_rate_and_a_negative_offset(name, part, rate, offset,
                                                                       rest):
    body = _leg(name)
    c = tr.capacity_curve(body, part, power=Q, fs=FS, horizons=(100, 200, 400))
    s1, s2 = (c[1] - c[0]) / 100, (c[2] - c[1]) / 200
    assert s1 == pytest.approx(s2, rel=1e-4)              # a straight line at long T
    f = tr.capacity_fit(body, part, power=Q, fs=FS, n_w=2048)
    assert f["slope"] == pytest.approx(rate, rel=2e-3)
    assert f["slope"] == pytest.approx(f["rate"], rel=2e-3)   # the frequency-domain rate
    assert f["offset"] == pytest.approx(offset, abs=0.01)
    assert f["slope"] > L.di_rate(body, part, "force", Q, eps=1e-9)   # white input is not optimal
    if rest is not None:
        c = tr.capacity_curve(body, part, power=Q, fs=FS, horizons=(200, 400),
                              prior=L.prior_rest(body))
        sl = (c[1] - c[0]) / 200
        assert sl == pytest.approx(rate, rel=2e-3)
        assert c[0] - 200 * sl == pytest.approx(rest, abs=0.01)


# -- summary table ---------------------------------------------------------------------------

LEG_ROWS = [  # design, part, final bits, t50 (ms), peak (ms), hold (ms), decay rate (1/s)
    ("rigid", "rotor", 1.623, 0.357, 3.0, 4.75, 150.0),
    ("200.0", "rotor", 0.0402, 2.23, 8.0, 13.75, 27.35),
    ("200.0", "link", 1.594, 0.350, 2.5, 4.0, 27.35),
    ("1000.0", "rotor", 0.1996, 2.26, 6.5, 14.75, 55.23),
    ("1000.0", "link", 1.554, 0.349, 2.5, 4.0, 55.23),
    ("10000.0", "rotor", 0.549, 1.39, 3.75, 4.75, 132.0),
    ("10000.0", "link", 1.401, 0.351, 2.25, 10.25, 132.0),
]


@pytest.mark.parametrize("name,part,bits,t50,peak,hold,rate", LEG_ROWS)
def test_leg_rows(name, part, bits, t50, peak, hold, rate):
    r = tr.summary(_leg(name), part, q=Q, fs=FS, n_steps=2000, capacity=False)
    assert r["final_bits"] == pytest.approx(bits, rel=3e-3)
    assert r["t50"] * 1e3 == pytest.approx(t50, rel=5e-3)
    assert r["peak_time"] * 1e3 == pytest.approx(peak, abs=0.01)
    assert r["hold_time"] * 1e3 == pytest.approx(hold, abs=0.01)
    assert r["decay_rate"] == pytest.approx(rate, rel=2e-3)
    assert r["predicted_rate"] == pytest.approx(rate, rel=2e-3)
    assert r["settled"] > 0.9999


NET_ROWS = [  # node, final bits, t50 (s), peak (s), hold (s), capacity rate, offset
    ("node2", 0.8952, 0.0238, 0.12, 0.20, 1.060, -0.53),
    ("node0", 0.0825, 0.0240, 1.10, 1.76, 0.1727, -0.40),
    ("node3", 0.1282, 0.0461, 0.16, 0.22, 0.2178, -0.68),
    ("node16", 0.0066, 0.1413, 0.34, 0.50, 0.0459, -0.30),
]


@functools.lru_cache(maxsize=None)
def _net():
    return bench.make("hauser_linear")


@pytest.mark.parametrize("node,bits,t50,peak,hold,rate,offset", NET_ROWS)
def test_network_rows(node, bits, t50, peak, hold, rate, offset):
    r = tr.summary(_net(), node, q=1.0, fs=50.0, n_steps=1500, n_snap=3000, n_w=512)
    assert r["final_bits"] == pytest.approx(bits, rel=5e-3)
    assert r["t50"] == pytest.approx(t50, rel=5e-3)
    assert r["peak_time"] == pytest.approx(peak, abs=1e-6)
    assert r["hold_time"] == pytest.approx(hold, abs=1e-6)
    assert r["cap_slope"] == pytest.approx(rate, rel=5e-3)
    assert r["cap_rate"] == pytest.approx(rate, rel=5e-3)
    assert r["cap_offset"] == pytest.approx(offset, abs=0.01)
    assert r["settled"] > 0.999


def test_network_late_decay():
    net = _net()
    p = tr.persistence(net, "node0", q=1.0, fs=50.0, n_steps=40000)
    assert p["predicted_rate"] == pytest.approx(0.0551, rel=2e-3)
    assert p["decay_rate"] == pytest.approx(p["predicted_rate"], rel=1e-2)


WHISKER_ROWS = [  # coordinate, final bits, t50 (ms), peak (ms), hold (ms)
    (0, 0.5254, 3.43, 11.25, 55.5),
    (11, 0.7524, 0.823, 12.0, 213.2),
    (23, 0.6897, 2.337, 4.75, 129.2),
]


@pytest.mark.parametrize("dof,bits,t50,peak,hold", WHISKER_ROWS)
def test_whisker_rows(dof, bits, t50, peak, hold):
    v = bench.make("vibrissa")
    r = tr.summary(v, v.coordinate(dof), q=1e-12, fs=4000.0, n_steps=2000, n_snap=24000,
                   capacity=False)
    assert r["final_bits"] == pytest.approx(bits, rel=5e-3)
    assert r["t50"] * 1e3 == pytest.approx(t50, rel=1e-2)
    assert r["peak_time"] * 1e3 == pytest.approx(peak, abs=0.01)
    assert r["hold_time"] * 1e3 == pytest.approx(hold, rel=1e-2)
    assert r["decay_rate"] == pytest.approx(2.112, rel=2e-3)
    assert r["predicted_rate"] == pytest.approx(2.112, rel=2e-3)


def test_arrival_time_and_final_bits_do_not_always_rank_alike():
    net = _net()
    rows = {}
    for nm in ("node2", "node0", "node3", "node1", "node16"):
        c = tr.arrival_curve(net, nm, q=1.0, fs=50.0, n_steps=1500)
        rows[nm] = (c[-1], tr.arrival_time(c, 50.0))
    # agree: node2 arrives before node3 and holds more
    assert rows["node2"][1] < rows["node3"][1] and rows["node2"][0] > rows["node3"][0]
    # disagree: node0 arrives before node3 and holds less
    assert rows["node0"][1] < rows["node3"][1] and rows["node0"][0] < rows["node3"][0]
    # disagree with graph distance too: node16 is three springs from the input, node1 two
    assert rows["node16"][1] < rows["node1"][1] and rows["node16"][0] > rows["node1"][0]
    assert rows["node1"][0] == pytest.approx(0.0041, abs=1e-4)
    assert rows["node1"][1] == pytest.approx(0.207, rel=1e-2)


def test_chain_numbers_quoted_in_the_note():
    """The static law for the far node, the record levelling off by 0.25 s while the chain's
    slowest mode still rings, as quoted in the arrival note."""
    law = ch.static_law(1e4, 5.0, np.full(11, 1e4), np.full(11, 0.5), 11)
    assert law == pytest.approx(0.4762, abs=1e-4)
    assert min(-np.linalg.eigvals(_chain().A).real) == pytest.approx(0.096, abs=5e-4)
    n = int(0.25 * FS)                                   # samples in 0.25 s
    assert min(c[n - 1] / c[-1] for c in _chain_curves()) >= 0.998
