"""Contact bodies beyond the linear tier: the hopper and the simplest walker (T12, T5).

Sequel to `estimators.py`. The same two estimates of the information a short record X
holds about an environmental quantity W, the nearest-neighbour estimate `ksg_bits` and the
linear estimate `lmmse_bits`, are computed on two bodies with contact:

- the hopper of Haeufle et al. (2010) with the leg models of Ghazi-Zahedi et al. (2016)
  that the benchmark registers (muscle fibre `musfib`, linearized muscle `muslin`), plus a
  passive linear spring leg added here as a reference. W is the height of the ground under
  the next landing;
- the simplest walker of Garcia, Chatterjee, Ruina and Coleman (1998). W is the slope.

`hopper_mc` estimates Zahedi and Ay's conditional measure I(S'; S | action) on the hopper
with `ksg_cmi_bits`. `side_by_side` places the lattice and the wheel of the earlier study
beside these two bodies.

Every study returns a dict of arrays and is cached, so the note
`2026-12-18-contact-bodies` and `tests/test_bench_contact_study.py` share one computation
per process.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import make
from .estimators import (_mean_se, ksg_bits, ksg_cmi_bits, lattice_study, r2_from_bits,
                         wheel_study)
from .sampling import lmmse_bits

# ---------------------------------------------------------------------------------------
# Hopper
# ---------------------------------------------------------------------------------------

LEGS = ("musfib", "muslin", "spring")
HOPPER_LEVELS = (0.001, 0.003, 0.01, 0.02, 0.04, 0.08)       # spread of ground height, m
APEX, L0, MASS, GRAV = 1.070, 1.0, 80.0, 9.81
K_SPRING = 2.0e4                                              # N/m, the reference spring leg
READ_TIMES = (0.20, 0.30)                                     # s after the apex
MC_LEVEL, MC_WINDOW, MC_STEP = 0.02, (0.05, 0.45), 0.010
MC_NOISE = (0.002, 0.02, 0.005)                               # leg length, leg rate, activation


def _hop(leg: str, h: np.ndarray, T: float, dt: float, grab=None):
    """Integrate one landing for a batch of ground heights `h` (m), semi-implicit Euler as
    in `Hopper.simulate`. The hopper starts at rest at its apex 1.070 m with the muscle
    activation at its resting value. The ground under it is at height h, so the leg (rest
    length 1 m) touches when y - h <= 1. Returns the leg length min(y - h, 1) and the mass
    velocity at the step indices in `grab` (dict name -> int array (batch,) or int), plus
    the contact flag there; for the muscle legs also the stimulation u (zero for the
    spring leg)."""
    hp = make("hopper", actuator="musfib" if leg == "spring" else leg)
    B = len(h)
    y, v = np.full(B, APEX), np.zeros(B)
    q = np.full(B, hp.u0)
    lag = int(round(hp.delta / dt))
    Fh = np.zeros((lag + 1, B))
    grab = {} if grab is None else {key: np.broadcast_to(val, (B,)) for key, val in grab.items()}
    out = {key: np.full((4, B), np.nan) for key in grab}
    u = np.zeros(B)
    for k in range(int(round(T / dt)) + 1):
        length = y - h
        c = length <= L0
        if leg == "spring":
            F = np.where(c, K_SPRING * (L0 - length), 0.0)
        else:
            u = np.clip(hp.G * Fh[k % (lag + 1)] + hp.u0, 0.001, 1.0)
            q = q + dt * (u - q) / hp.tau
            lM, dlM = np.where(c, length, L0), np.where(c, v, 0.0)
            if leg == "musfib":
                F = q * hp.f_fib(lM, dlM)
            else:
                F = q * hp.F_MAX * np.maximum(1 - 0.25 * dlM, 0.0)
            F = np.where(c, F, 0.0)
            Fh[k % (lag + 1)] = F
        for key, idx in grab.items():
            m = idx == k
            if m.any():
                out[key][:, m] = np.stack([np.clip(length, 0.0, L0), v, c.astype(float), u])[:, m]
        v = v + dt * (-GRAV + F / MASS)
        y = y + dt * v
    return out


def hopper_records(leg: str, level: float, batch: int, rng, read_noise: float = 0.002,
                   dt: float = 2e-4):
    """One batch of the hopper experiment for one leg model (`musfib`, `muslin` or
    `spring`). The ground height under the next landing is W ~ N(0, level^2) metres
    (positive = a step up). Record X: the leg length, as a leg-length sensor would give it
    (equal to the rest length 1 m while the leg is in the air, and never below 0), at 0.20 s
    and 0.30 s after the apex, each read with Gaussian noise of standard deviation
    `read_noise` (2 mm). On flat ground both readings fall in stance for every leg model.
    Returns W (batch,), X (batch, 2), and the fraction of runs in which the leg is in the
    air at one of the two readings (a contact sequence different from flat ground)."""
    W = level * rng.standard_normal(batch)
    idx = {f"r{i}": int(round(t / dt)) for i, t in enumerate(READ_TIMES)}
    out = _hop(leg, W, READ_TIMES[-1], dt, idx)
    X = np.stack([out["r0"][0], out["r1"][0]], axis=1)
    air = float(np.mean((out["r0"][2] == 0) | (out["r1"][2] == 0)))
    return W, X + read_noise * rng.standard_normal(X.shape), air


def _info(W, X, k, r):
    return ksg_bits(W, X, k, seed=r), lmmse_bits(W[:, None], X)


def _finish(res: dict, levels) -> dict:
    res = {key: np.array(val) for key, val in res.items()}
    res["levels"] = np.array(levels)
    res["gap"] = res["ksg"] - res["lmmse"]
    res["gap_se"] = np.hypot(res["ksg_se"], res["lmmse_se"])
    res["r2"] = r2_from_bits(res["lmmse"])
    res["r2_ksg"] = r2_from_bits(res["ksg"])
    return res


@lru_cache(maxsize=None)
def hopper_study(leg: str = "musfib", levels=HOPPER_LEVELS, batch: int = 1000,
                 reps: int = 5, k: int = 4, seed: int = 0) -> dict:
    """Information two leg-length readings hold about the ground height, as its spread
    `level` rises, for one leg model. Arrays over levels: `ksg`, `lmmse` (bits, mean over
    `reps` batches) with `_se` standard errors, `gap` = ksg - lmmse with `gap_se`, the
    linear `r2`, the `r2_ksg` a Gaussian pair would need to hold the KSG bits, and `air`,
    the fraction of runs with a leg in the air at a reading. Every leg model sees the same
    ground heights and read noise (same seed)."""
    rng = np.random.default_rng(seed)
    res = {key: [] for key in ("ksg", "ksg_se", "lmmse", "lmmse_se", "air")}
    for lev in levels:
        a_, b_, c_ = [], [], []
        for r in range(reps):
            W, X, air = hopper_records(leg, lev, batch, rng)
            a, b = _info(W, X, k, r)
            a_.append(a), b_.append(b), c_.append(air)
        for key, val in zip(("ksg", "ksg_se"), _mean_se(a_)):
            res[key].append(val)
        for key, val in zip(("lmmse", "lmmse_se"), _mean_se(b_)):
            res[key].append(val)
        res["air"].append(float(np.mean(c_)))
    return _finish(res, levels)


@lru_cache(maxsize=None)
def hopper_mc(leg: str = "musfib", level: float = MC_LEVEL, batch: int = 2000,
              reps: int = 5, k: int = 4, seed: int = 1, dt: float = 2e-4) -> dict:
    """Zahedi and Ay's conditional measure MC_W = I(S'; S | action) on the hopper, by the
    conditional nearest-neighbour estimator. Each run lands on ground of height
    N(0, level^2) and is sampled once, at a time drawn uniformly from 0.05 to 0.45 s after
    the apex (the end of the fall and the stance). S = (leg length, velocity of the mass)
    at that time, S' = leg length 10 ms later, action = the muscle stimulation u at that
    time (a constant for the spring leg, which has no actuator). Read noise: 2 mm on
    lengths, 0.02 m/s on the velocity, 0.005 on u. The joint dimension is 4. Also returns
    `mi` = I(S'; S) without conditioning. Means and standard errors over `reps` batches."""
    rng = np.random.default_rng(seed)
    mc, mi = [], []
    n_step = int(round(MC_STEP / dt))
    for r in range(reps):
        W = level * rng.standard_normal(batch)
        k1 = rng.integers(int(MC_WINDOW[0] / dt), int(MC_WINDOW[1] / dt), batch)
        out = _hop(leg, W, MC_WINDOW[1] + MC_STEP, dt, {"s": k1, "n": k1 + n_step})
        S = out["s"][:2].T + np.array(MC_NOISE[:2]) * rng.standard_normal((batch, 2))
        S1 = out["n"][0] + MC_NOISE[0] * rng.standard_normal(batch)
        U = out["s"][3] + MC_NOISE[2] * rng.standard_normal(batch)
        mc.append(ksg_cmi_bits(S1, S, U, k, seed=r))
        mi.append(ksg_bits(S1, S, k, seed=r))
    (a, b), (c, d) = _mean_se(mc), _mean_se(mi)
    return dict(mc=a, mc_se=b, mi=c, mi_se=d)


def hopper_ranking(levels=HOPPER_LEVELS) -> dict:
    """The leg models ordered by information held about the ground, at each level and by
    each estimator (lists of leg names, most informative first), and ordered by MC_W."""
    st = {leg: hopper_study(leg, levels) for leg in LEGS}
    order = lambda key, i: sorted(LEGS, key=lambda leg: -st[leg][key][i])
    mc = {leg: hopper_mc(leg)["mc"] for leg in LEGS}
    return dict(ksg=[order("ksg", i) for i in range(len(levels))],
                lmmse=[order("lmmse", i) for i in range(len(levels))],
                mc=sorted(LEGS, key=lambda leg: -mc[leg]))


# ---------------------------------------------------------------------------------------
# Simplest walker
# ---------------------------------------------------------------------------------------

WALKER_LEVELS = (0.0001, 0.0003, 0.001, 0.002, 0.003)        # spread of slopes, rad
WALKER_NOMINALS = (0.004, 0.009, 0.012, 0.014, 0.0148)       # nominal slopes, rad
GAMMA_PD = 0.0151                                            # period doubling (Garcia 1998)


def _rhs(x, g):
    th, thd, ph, phd = x
    a = np.sin(th - g)
    return np.stack([thd, a, phd, a + thd ** 2 * np.sin(ph) - np.cos(th - g) * np.sin(ph)])


def _rk4(x, g, dt):
    k1 = _rhs(x, g)
    k2 = _rhs(x + 0.5 * dt * k1, g)
    k3 = _rhs(x + 0.5 * dt * k2, g)
    k4 = _rhs(x + dt * k3, g)
    return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def walker_stride(q: np.ndarray, gamma: np.ndarray, dt: float = 0.02, t_max: float = 8.0):
    """One step of the simplest walker for a batch, with a fixed-step fourth-order
    Runge-Kutta rule in place of the adaptive solver of `SimplestWalker.step` (same
    equations, same heelstrike rule). q = (theta, theta') just after heelstrike, shape
    (2, batch); gamma (batch,). Heelstrike is the upward zero of phi - 2 theta that follows
    the swing leg passing the stance leg; its time is refined by three Newton steps.
    Returns q after the next heelstrike and the step period; NaN for a walker that falls
    or does not strike within t_max."""
    th, thd = q
    x = np.stack([th, thd, 2 * th, (1 - np.cos(2 * th)) * thd])
    B = x.shape[1]
    t = np.zeros(B)
    done = ~np.all(np.isfinite(x), axis=0)
    neg = np.zeros(B, bool)
    xe, te = np.full_like(x, np.nan), np.full(B, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        for _ in range(int(t_max / dt)):
            xn = _rk4(x, gamma, dt)
            g0, g1 = x[2] - 2 * x[0], xn[2] - 2 * xn[0]
            hit = neg & (g0 < 0) & (g1 >= 0) & ~done
            if hit.any():
                s = g0 / (g0 - g1)
                for _i in range(3):
                    xs = _rk4(x, gamma, s * dt)
                    s = s - (xs[2] - 2 * xs[0]) / ((xs[3] - 2 * xs[1]) * dt)
                xs = _rk4(x, gamma, s * dt)
                xe[:, hit], te[hit] = xs[:, hit], (t + s * dt)[hit]
                done |= hit
            neg |= g1 < 0
            done |= ~(np.abs(xn[0]) < np.pi / 2)
            x = np.where(done, x, xn)
            t = t + dt
            if done.all():
                break
    c = np.cos(2 * xe[0])
    return np.stack([-xe[0], c * xe[1]]), te


@lru_cache(maxsize=None)
def _fixed_point(gamma0: float):
    c = make("walker", gamma=gamma0).cycle()
    return (c["theta"], c["thetadot"]), float(np.min(c["eig"].real)), float(np.max(np.abs(c["eig"])))


def walker_records(gamma0: float, level: float, batch: int, rng, n_steps=(8, 9),
                   read_noise=(0.005, 0.005)):
    """One batch of the walker experiment. Each walker starts just after a heelstrike in
    the period-one gait of the nominal slope `gamma0` and then walks on a slope
    W ~ N(gamma0, level^2). Record, for each n in `n_steps`: the period of step n (in units
    of sqrt(l/g)) and the length of step n (2 sin theta at its heelstrike, in leg lengths),
    read with Gaussian noise of standard deviations `read_noise`. A walker that has fallen
    by step n gives the reading 0 for both. Returns W (batch,), X (len(n_steps), batch, 2)
    and the fraction fallen by the last step."""
    W = gamma0 + level * rng.standard_normal(batch)
    q = np.array(_fixed_point(gamma0)[0])[:, None] * np.ones((1, batch))
    X = []
    for n in range(1, max(n_steps) + 1):
        q, tau = walker_stride(q, W)
        if n in n_steps:
            X.append(np.nan_to_num(np.stack([tau, 2 * np.sin(q[0])], axis=1)))
    X = np.array(X)
    fell = float(np.mean(~np.isfinite(q[0])))
    return W, X + np.array(read_noise) * rng.standard_normal(X.shape), fell


def _walker_rows(cases, batch, reps, k, seed):
    rng = np.random.default_rng(seed)
    keys = [f"{e}{n}{s}" for e in ("ksg", "lmmse") for n in ("", "_odd") for s in ("", "_se")]
    res = {key: [] for key in keys + ["fell"]}
    for g0, lev in cases:
        acc = {key: [] for key in res}
        for r in range(reps):
            W, X, fell = walker_records(g0, lev, batch, rng)
            for n, name in enumerate(("", "_odd")):
                a, b = _info(W, X[n], k, r)
                acc[f"ksg{name}"].append(a), acc[f"lmmse{name}"].append(b)
            acc["fell"].append(fell)
        for e in ("ksg", "lmmse"):
            for name in ("", "_odd"):
                m, se = _mean_se(acc[f"{e}{name}"])
                res[f"{e}{name}"].append(m), res[f"{e}{name}_se"].append(se)
        res["fell"].append(float(np.mean(acc["fell"])))
    return res


@lru_cache(maxsize=None)
def walker_study(gamma0: float = 0.009, levels=WALKER_LEVELS, batch: int = 800,
                 reps: int = 5, k: int = 4, seed: int = 0) -> dict:
    """Information the period and length of step 8 hold about the slope, as the spread of
    slopes `level` around `gamma0` rises. Arrays over levels as in `hopper_study`
    (`ksg`, `lmmse`, `gap`, `r2`, `r2_ksg`, with `_se`), the same for step 9 under
    `ksg_odd`, `lmmse_odd`, and `fell`, the fraction of walkers that fall."""
    res = _walker_rows([(gamma0, lev) for lev in levels], batch, reps, k, seed)
    return _finish(res, levels)


@lru_cache(maxsize=None)
def walker_nominal_study(nominals=WALKER_NOMINALS, level: float = 0.0003, batch: int = 800,
                         reps: int = 5, k: int = 4, seed: int = 2) -> dict:
    """The same record at a fixed small spread of slopes, as the nominal slope approaches
    the period-doubling threshold 0.0151. Arrays over nominal slopes as in `walker_study`
    (the entry `levels` holds the nominal slopes), plus `eig`, the most negative eigenvalue
    of the step-to-step map at the nominal slope."""
    res = _walker_rows([(g0, level) for g0 in nominals], batch, reps, k, seed)
    res["eig"] = [_fixed_point(g0)[1] for g0 in nominals]
    res = _finish(res, nominals)
    res["gap_odd"] = res["ksg_odd"] - res["lmmse_odd"]
    res["gap_odd_se"] = np.hypot(res["ksg_odd_se"], res["lmmse_odd_se"])
    return res


# ---------------------------------------------------------------------------------------
# All four nonlinear bodies
# ---------------------------------------------------------------------------------------

def _first_miss(levels, gap, threshold):
    """(last level with gap <= threshold before the first miss, first level with a gap
    above the threshold); NaN where there is none."""
    over = np.nonzero(np.asarray(gap) > threshold)[0]
    if len(over) == 0:
        return float(levels[-1]), float("nan")
    i = int(over[0])
    return (float(levels[i - 1]) if i > 0 else float("nan")), float(levels[i])


@lru_cache(maxsize=None)
def side_by_side(threshold: float = 0.1) -> dict:
    """For each of the four nonlinear bodies, the input levels that bracket the point where
    the linear estimate first falls more than `threshold` bits below the nearest-neighbour
    estimate: `below` (largest tested level still within the threshold), `above` (first
    tested level beyond it, NaN if never), the gap at `above` (or at the top level) with
    its standard error, and the value of the body's event indicator at both levels. The
    lattice and the wheel are recomputed with `estimators.lattice_study` and `wheel_study`
    at the two bracketing levels of the earlier study (3 batches of 1500); the hopper
    (muscle-fibre leg) and the walker use the studies of this module (5 batches)."""
    lat = lattice_study(levels=(0.5, 1.0))
    wh = wheel_study(levels=(0.0002, 0.0005))
    hop = hopper_study("musfib")
    wk = walker_study()
    rows = {
        "lattice": (lat["levels"], lat["gap"], lat["gap_se"], lat["switched"]),
        "wheel": (wh["levels"], wh["gap"], wh["gap_se"], wh["dist_sd"]),
        "hopper": (hop["levels"], hop["gap"], hop["gap_se"], hop["air"]),
        "walker": (wk["levels"], wk["gap"], wk["gap_se"], wk["fell"]),
    }
    out = {}
    for name, (lev, gap, se, ind) in rows.items():
        lo, hi = _first_miss(lev, gap, threshold)
        j = int(np.argmax(lev == hi)) if np.isfinite(hi) else len(lev) - 1
        i = max(j - 1, 0) if np.isfinite(hi) else j
        out[name] = dict(below=lo, above=hi, gap=float(gap[j]), gap_se=float(se[j]),
                         event_below=float(ind[i]), event_above=float(ind[j]))
    return out


@lru_cache(maxsize=None)
def walker_walk_range(gamma0: float = 0.009, n_steps: int = 9, lo: float = 0.001,
                      hi: float = 0.018, n_grid: int = 137) -> dict:
    """Which slopes a walker started in the gait of `gamma0` survives for `n_steps` steps,
    on a grid of `n_grid` slopes from `lo` to `hi`: `fall_below`, the highest slope under
    gamma0 at which it falls, and `fall_above`, the lowest slope over gamma0 at which it
    falls."""
    g = np.linspace(lo, hi, n_grid)
    q = np.array(_fixed_point(gamma0)[0])[:, None] * np.ones((1, n_grid))
    for _ in range(n_steps):
        q, _tau = walker_stride(q, g)
    bad = ~np.isfinite(q[0])
    return dict(fall_below=float(g[bad & (g < gamma0)].max()),
                fall_above=float(g[bad & (g > gamma0)].min()))
