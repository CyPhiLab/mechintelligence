"""Other approaches computed on the book's linear bodies (thread T13).

Each function here takes a measure from another line of work, computes it on a
`LinearBody` from the benchmark library, and puts it next to the book's own measure on
the same body, so that the two can be compared number for number.

Geiger and Kubin (2013) measure what a deterministic map loses, with no noise at all. Their
information loss is L(X -> Y) = H(X | Y), the uncertainty about the input that is left after
the output is seen. For a linear map Y = G X of a continuous input:
  - if G is injective (full column rank), the input can be recovered exactly and L = 0;
  - otherwise L is infinite, and the finite quantity is the relative loss
    l = (dimension lost) / (input dimension) = (k - rank G) / k.
For a map that is a bijection on its range, their formula
L = h(X) - h(Y) + E log|det J| has the entropy change h(Y) - h(X) = log|det J| cancel the
Jacobian term exactly. The book, by contrast, adds noise of a declared size to the output.
Its bits at high signal-to-noise ratio split into a part that is the same for every design
and a design part that is this same log-determinant, measured in the noise metric.

Sinha and Vaidya (2018) define the information transfer from a coordinate x1 to a
coordinate y over one step as H(y' | y) - H_{x1 frozen}(y' | y): the uncertainty of y's next
value given its present, minus the same uncertainty when x1 is held fixed (its term removed
from the dynamics). Their Theorem 7 gives it in closed form for x' = A x + sigma xi; here the
noise is the sampled body's own Q_d. Their n-step version, summed, is the entropy of a
stretch of y minus its entropy with x1 frozen over that stretch.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import scipy.linalg as sla

from . import linear as L


def _setup(body, part, channel, t_window, fs, band_hz):
    C = body.part(part) if isinstance(part, str) else np.atleast_2d(part)
    s = body.discretize(1.0 / fs, channel)
    n_t = int(round(t_window * fs)) + 1
    k = max(1, int(round(2.0 * band_hz * t_window)))
    Phi = L.dct_basis(n_t, k)
    Y = L.responses(s, C, Phi[:, None, :])          # (n_t, m, k), noise-free
    return C, s, n_t, k, Y


def noise_free_response(body, part="whole", channel: str = "force", t_window: float = 0.085,
                        fs: float = 4000.0, band_hz: float = 100.0) -> np.ndarray:
    """The map G from the k input-profile coefficients to the part's sampled trajectory,
    with no noise: shape (n_t * m, k). Same inputs and sampling as `profile_bits`."""
    _, _, n_t, k, Y = _setup(body, part, channel, t_window, fs, band_hz)
    return Y.reshape(-1, k)


def geiger_kubin_loss(body, part="whole", channel: str = "force", t_window: float = 0.085,
                      fs: float = 4000.0, band_hz: float = 100.0, rtol: float = 1e-10) -> dict:
    """Geiger and Kubin's information loss of the noise-free map from the input profile to a
    part's trajectory.

    Returns the input dimension k, the numerical rank of G at relative tolerance `rtol`,
    the relative loss (k - rank) / k, whether the absolute loss L is zero (G injective),
    and the condition number of G. The rank needs a tolerance, and that tolerance is a
    resolution in disguise: with rtol -> 0 every generic part is injective.
    """
    G = noise_free_response(body, part, channel, t_window, fs, band_hz)
    sv = np.linalg.svd(G, compute_uv=False)
    k = G.shape[1]
    rank = int(np.sum(sv > rtol * sv[0]))
    return dict(k=k, rank=rank, relative_loss=(k - rank) / k, lossless=rank == k,
                condition=float(sv[0] / sv[-1]) if sv[-1] > 0 else np.inf,
                singular_values=sv)


def snapshot_relative_loss(body, part) -> float:
    """Relative loss of reading one instant of a part instead of the whole state.

    The map x -> C x of an absolutely continuous state loses the fraction
    1 - rank(C) / (2n) of the information dimension (Geiger and Kubin, Prop. 4). It counts
    coordinates and does not depend on any mass, stiffness or damping.
    """
    C = body.part(part) if isinstance(part, str) else np.atleast_2d(part)
    return 1.0 - np.linalg.matrix_rank(C) / C.shape[1]


def _scaled(body, c2: float):
    """The same body with every noise variance multiplied by c2."""
    if body.noise_intensity is not None:
        return dataclasses.replace(body, noise_intensity=c2 * body.noise_intensity)
    return dataclasses.replace(body, sigma_T2=c2 * body.sigma_T2)


def high_snr_split(body, part="whole", channel: str = "force", t_window: float = 0.085,
                   fs: float = 4000.0, band_hz: float = 100.0, sigma_a: float = 100.0,
                   eps: float = 1e-9) -> dict:
    """The book's bits about the input profile, split into a counting term and a design term.

    With the noise whitened, the response is Z = W G, and the bits are
    1/2 log2 det(I + sigma_a^2 Z^T Z). When every noise variance is multiplied by c^2
    (readout noise eps included), Z becomes Z / c, and as c -> 0
        bits = k log2(1 / c) + 1/2 log2 det(sigma_a^2 Z^T Z) + o(1).
    The first term grows without bound and is the same for every design with the same
    number of input modes: it is the infinite information that Geiger and Kubin's loss is
    built to avoid. The second, `design_bits`, is finite, depends on the body, and is the
    log-determinant that their formula cancels.

    Returns k, the design term, and the bits at the body's own noise.
    """
    C, s, n_t, k, Y = _setup(body, part, channel, t_window, fs, band_hz)
    Z = L.Filter.build(s, C, n_t, eps).whiten(Y)
    gram = sigma_a ** 2 * (Z.T @ Z)
    design = 0.5 * np.linalg.slogdet(gram)[1] / L.LOG2
    return dict(k=k, design_bits=float(design), bits=L.bits_from_gram(gram))


def bits_at_noise_scale(body, c: float, part="whole", channel: str = "force",
                        t_window: float = 0.085, fs: float = 4000.0, band_hz: float = 100.0,
                        sigma_a: float = 100.0, eps: float = 1e-9) -> float:
    """The book's bits with every noise standard deviation multiplied by c."""
    return L.profile_bits(_scaled(body, c * c), part, channel, t_window=t_window, fs=fs,
                          band_hz=band_hz, sigma_a=sigma_a, eps=c * eps)


def compare_family(fam) -> dict:
    """Geiger and Kubin's measures next to the book's on one family of `bench.compare`."""
    rows = {}
    for label, body, part in fam.items:
        gk = geiger_kubin_loss(body, part, fam.channel, fam.t_window, fam.fs, fam.band_hz)
        whole = high_snr_split(body, "whole", fam.channel, fam.t_window, fam.fs, fam.band_hz,
                               fam.sigma_a, fam.eps)
        split = high_snr_split(body, part, fam.channel, fam.t_window, fam.fs, fam.band_hz,
                               fam.sigma_a, fam.eps)
        rows[label] = dict(
            gk_lossless=gk["lossless"], gk_relative_loss=gk["relative_loss"],
            gk_condition=gk["condition"], snapshot_loss=snapshot_relative_loss(body, part),
            bits_part=split["bits"], bits_whole=whole["bits"],
            share=split["bits"] / whole["bits"], k=split["k"],
            design_part=split["design_bits"], design_whole=whole["design_bits"])
    return rows


# -- Sinha and Vaidya: information transfer by freezing ----------------------------------

def _cond_cov(S: np.ndarray, a, b) -> np.ndarray:
    """Covariance of the coordinates a given the coordinates b, for a Gaussian with
    covariance S (the Schur complement)."""
    Saa = S[np.ix_(a, a)]
    if not len(b):
        return Saa
    return Saa - S[np.ix_(a, b)] @ np.linalg.solve(S[np.ix_(b, b)], S[np.ix_(b, a)])


def sv_transfer(Ad: np.ndarray, Qd: np.ndarray, S: np.ndarray, src, dst) -> float:
    """Sinha and Vaidya's one-step information transfer from the state coordinates `src` to
    the coordinates `dst`, in bits, for x' = Ad x + w, w ~ N(0, Qd), with x ~ N(0, S).

    Their Eq. 16 with the noise covariance Qd in place of sigma^2 I:
        T = 1/2 log det(A_yx S_{x|y} A_yx^T + Q_yy) / det(A_yx2 S_{x2|y} A_yx2^T + Q_yy),
    where y = dst, x = every other coordinate, x2 = x without src, and S_{a|b} is the
    covariance of a given b. The numerator is the variance of y' given y; the denominator is
    the same variance with the terms of src deleted from y's equation (src frozen).
    """
    N = Ad.shape[0]
    src, y = list(src), list(dst)
    x = [i for i in range(N) if i not in y]
    x2 = [i for i in x if i not in src]
    Qy = Qd[np.ix_(y, y)]
    Ayx, Ayx2 = Ad[np.ix_(y, x)], Ad[np.ix_(y, x2)]
    num = Ayx @ _cond_cov(S, x, y) @ Ayx.T + Qy
    den = (Ayx2 @ _cond_cov(S, x2, y) @ Ayx2.T if x2 else 0.0) + Qy
    return 0.5 * (np.linalg.slogdet(num)[1] - np.linalg.slogdet(den)[1]) / L.LOG2


def one_step_cmi(Ad: np.ndarray, Qd: np.ndarray, S: np.ndarray, src, dst, cond) -> float:
    """I(y'; x_src | x_cond) in bits for one step of x' = Ad x + w, w ~ N(0, Qd), x ~ N(0, S):
    the conditioning counterpart of `sv_transfer`. With cond = every coordinate but src it
    is the one-step transfer entropy given the rest of the state (Granger causality on the
    whole state)."""
    N = Ad.shape[0]
    y = list(dst)
    Ay = Ad[y]
    J = np.block([[S, S @ Ay.T], [Ay @ S, Ay @ S @ Ay.T + Qd[np.ix_(y, y)]]])
    yi = list(range(N, N + len(y)))
    ld = lambda idx: np.linalg.slogdet(J[np.ix_(idx, idx)])[1] if idx else 0.0
    a, c = list(src), list(cond)
    return 0.5 * (ld(yi + c) + ld(a + c) - ld(yi + a + c) - ld(c)) / L.LOG2


def sv_coordinate_pairs(body, fs: float) -> dict:
    """Sinha and Vaidya's transfer between every ordered pair of scalar state coordinates of
    a stable body sampled at fs, with the stationary law.

    Returns arrays over pairs (i -> j, i != j): src, dst, the transfer, the conditional
    transfer entropy given the rest of the state, whether the continuous-time matrix A
    couples i into j directly, and the length of the shortest chain of direct couplings
    from i to j (the graph distance; inf if there is none).
    """
    from scipy.sparse.csgraph import shortest_path
    s = body.discretize(1.0 / fs)
    A = body.A
    N = A.shape[0]
    G = (A != 0).astype(float)
    np.fill_diagonal(G, 0.0)
    dist = shortest_path(np.ascontiguousarray(G.T), unweighted=True, directed=True)
    rows = []
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            rest = [k for k in range(N) if k != i]
            rows.append((i, j, sv_transfer(s.Ad, s.Qd, s.P, [i], [j]),
                         one_step_cmi(s.Ad, s.Qd, s.P, [i], [j], rest),
                         A[j, i] != 0, dist[i, j]))
    src, dst, T, cte, direct, d = map(np.array, zip(*rows))
    return dict(src=src, dst=dst, transfer=T, cond_te=cte, direct=direct, distance=d)


def _stacked_output_cov(s, C: np.ndarray, n: int, S0: np.ndarray, q: float,
                        with_input: bool) -> np.ndarray:
    """Covariance of (y_0, ..., y_n), y_k = C x_k, for x_0 ~ N(0, S0) and
    x_{k+1} = Ad x_k + Bd u_k + w_k, with u_k ~ N(0, q) i.i.d. if `with_input`, else u = 0
    (the input frozen). Built from the explicit map of (x_0, u, w) to the outputs."""
    N = s.Ad.shape[0]
    p = s.Bd.shape[1]
    m = C.shape[0]
    Mx = np.zeros(((n + 1) * m, N))
    Mu = np.zeros(((n + 1) * m, n * p))
    Mw = np.zeros(((n + 1) * m, n * N))
    pw = [np.eye(N)]
    for _ in range(n):
        pw.append(s.Ad @ pw[-1])
    for k in range(n + 1):
        Mx[k * m:(k + 1) * m] = C @ pw[k]
        for l in range(k):
            Mu[k * m:(k + 1) * m, l * p:(l + 1) * p] = C @ pw[k - 1 - l] @ s.Bd
            Mw[k * m:(k + 1) * m, l * N:(l + 1) * N] = C @ pw[k - 1 - l]
    cov = Mx @ S0 @ Mx.T + Mw @ np.kron(np.eye(n), s.Qd) @ Mw.T
    if with_input:
        cov = cov + q * Mu @ Mu.T
    return cov


def sv_input_transfer(body, part="whole", channel: str = "force", q: float = 1.0,
                      n: int = 1, fs: float = 4000.0) -> np.ndarray:
    """Sinha and Vaidya's n-step information transfer from an i.i.d. N(0, q) input to a part,
    for steps 1..n, in bits, starting from the stationary law with the input on.

    Entry k-1 is their Def. 4 for k steps: H(y_k | y_{k-1}, ..., y_0) minus the same with the
    input frozen from step 0. Their Theorem 5 makes the running sum the entropy of
    (y_0, ..., y_k) minus its entropy with the input frozen. Computed from the explicit
    covariance of the stacked outputs, independently of the book's Kalman filters.
    """
    C = body.part(part) if isinstance(part, str) else np.atleast_2d(part)
    s = body.discretize(1.0 / fs, channel)
    S0 = s.P + q * sla.solve_discrete_lyapunov(s.Ad, s.Bd @ s.Bd.T)
    on = _stacked_output_cov(s, C, n, S0, q, True)
    off = _stacked_output_cov(s, C, n, S0, q, False)
    m = C.shape[0]
    ld = lambda M, k: np.linalg.slogdet(M[:(k + 1) * m, :(k + 1) * m])[1]
    total = np.array([0.5 * (ld(on, k) - ld(off, k)) / L.LOG2 for k in range(n + 1)])
    return np.diff(total)


# -- Credit for single coordinates: alone, added last, Shapley ---------------------------

def coordinate_game(body, rows, channel: str = "force", t_window: float = 0.085,
                    fs: float = 4000.0, band_hz: float = 100.0, sigma_a: float = 100.0,
                    eps: float = 1e-9):
    """The game nu(S) = bits about the input profile in the history of the players in S.

    `rows` is a list of selectors, one per player (a coordinate or a part). nu(S) is the
    book's `profile_bits` for the stacked selectors; nu of the empty set is 0. Values are
    cached, so a full Shapley computation calls `profile_bits` once per subset.
    """
    cache = {(): 0.0}

    def nu(S) -> float:
        S = tuple(sorted(S))
        if S not in cache:
            C = np.vstack([np.atleast_2d(rows[i]) for i in S])
            cache[S] = L.profile_bits(body, C, channel, t_window=t_window, fs=fs,
                                      band_hz=band_hz, sigma_a=sigma_a, eps=eps)
        return cache[S]
    return nu


def shapley_values(nu, P: int) -> np.ndarray:
    """Exact Shapley values of a P-player game: each player's added value, averaged over
    every order in which the players can join."""
    import itertools
    from math import factorial
    phi = np.zeros(P)
    for i in range(P):
        others = [j for j in range(P) if j != i]
        for r in range(P):
            w = factorial(r) * factorial(P - r - 1) / factorial(P)
            for S in itertools.combinations(others, r):
                phi[i] += w * (nu(S + (i,)) - nu(S))
    return phi


def coordinate_credit(body, rows, **kw) -> dict:
    """For each player: the bits it holds alone, nu({i}); the bits it adds when every other
    player is already known, nu(all) - nu(all but i) = I(W; X_i | X_rest); and its Shapley
    value. Also the pair terms nu({i, j}) - nu({i}) - nu({j}): negative when the pair
    overlaps (redundancy), positive when it holds more than the two apart (synergy)."""
    import itertools
    P = len(rows)
    nu = coordinate_game(body, rows, **kw)
    N = tuple(range(P))
    alone = np.array([nu((i,)) for i in N])
    last = np.array([nu(N) - nu(tuple(j for j in N if j != i)) for i in N])
    pair = {(i, j): nu((i, j)) - nu((i,)) - nu((j,)) for i, j in itertools.combinations(N, 2)}
    return dict(total=nu(N), alone=alone, added_last=last, shapley=shapley_values(nu, P),
                pair=pair)


# -- Fisher transfer entropy (Prokopenko et al. 2015) -----------------------------------

def _transition_cov(body, blocks, fs: float) -> np.ndarray:
    """Stationary covariance of stacked readings, each a pair (time, selector) with time 1
    for the next sample z_{n+1} and 0 for the present z_n."""
    s = body.discretize(1.0 / fs)
    P, Ad = s.P, s.Ad
    cov = {(1, 1): Ad @ P @ Ad.T + s.Qd, (1, 0): Ad @ P, (0, 1): P @ Ad.T, (0, 0): P}
    return np.block([[A @ cov[(ta, tb)] @ B.T for tb, B in blocks] for ta, A in blocks])


def _gauss_fisher(S: np.ndarray, dS: np.ndarray) -> float:
    """Fisher information of a zero-mean Gaussian whose covariance S depends on a parameter
    with derivative dS: 1/2 tr[(S^-1 dS)^2]."""
    X = np.linalg.solve(S, dS)
    return 0.5 * float(np.trace(X @ X))


def fisher_transfer_entropy(body, param: str, part, context, fs: float,
                            rel_step: float = 1e-4) -> dict:
    """Prokopenko et al.'s Fisher transfer entropy about log(param), for the stationary
    thermal motion of a body sampled at fs, with no input.

    X is the part, Y the context (selectors). Returns
      own     = F(x_{n+1} | x_n),        the Fisher information of one step of the part;
      context = F(x_{n+1} | x_n, y_n),   the same when Y's present is also known;
      gain    = context - own,           their Fisher transfer entropy F_{Y->X}.
    Each conditional term uses the chain rule F(B | A) = F(A, B) - F(A) (their Eq. 4.7).
    """
    Cx = body.part(part) if isinstance(part, str) else np.atleast_2d(part)
    Cy = body.part(context) if isinstance(context, str) else np.atleast_2d(context)
    blocks = [(1, Cx), (0, Cx), (0, Cy)]
    th = body.params[param]
    S0 = _transition_cov(body, blocks, fs)
    Sp = _transition_cov(body.with_params(**{param: th * np.exp(rel_step)}), blocks, fs)
    Sm = _transition_cov(body.with_params(**{param: th * np.exp(-rel_step)}), blocks, fs)
    dS = (Sp - Sm) / (2 * rel_step)
    m, my = Cx.shape[0], Cy.shape[0]
    i1, i0, iy = list(range(m)), list(range(m, 2 * m)), list(range(2 * m, 2 * m + my))
    f = lambda idx: _gauss_fisher(S0[np.ix_(idx, idx)], dS[np.ix_(idx, idx)])
    own = f(i1 + i0) - f(i0)
    ctx = f(i1 + i0 + iy) - f(i0 + iy)
    return dict(own=own, context=ctx, gain=ctx - own)


def one_step_fisher(body, param: str, fs: float, part="whole", rel_step: float = 1e-4) -> float:
    """F(x_{n+1} | x_n) about log(param) for a part's stationary thermal motion. For the whole
    state, which is a Markov chain, this is the Fisher information per sample of the whole
    record."""
    C = body.part(part) if isinstance(part, str) else np.atleast_2d(part)
    blocks = [(1, C), (0, C)]
    th = body.params[param]
    S0 = _transition_cov(body, blocks, fs)
    Sp = _transition_cov(body.with_params(**{param: th * np.exp(rel_step)}), blocks, fs)
    Sm = _transition_cov(body.with_params(**{param: th * np.exp(-rel_step)}), blocks, fs)
    dS = (Sp - Sm) / (2 * rel_step)
    m = C.shape[0]
    f = lambda idx: _gauss_fisher(S0[np.ix_(idx, idx)], dS[np.ix_(idx, idx)])
    return f(list(range(2 * m))) - f(list(range(m, 2 * m)))


# -- SURD (Martinez-Sanchez, Arranz and Lozano-Duran 2024) on Gaussian targets ----------

def _surd_assign(spec: dict, weights: np.ndarray, n_src: int):
    """SURD's assignment step, written from the published algorithm: for each target value,
    sort the subsets by their specific information, set a subset of size l+1 to zero if it is
    below the largest subset of size l, sort again, and hand the increments to redundancy
    (the singletons still in play), unique information (the last singleton) or synergy (a
    larger subset). `spec[S]` holds the specific information of subset S at each target
    value; `weights` are the probabilities of those values. Returns (R, S) dictionaries."""
    combs = list(spec.keys())
    R = {c: 0.0 for c in combs}
    Syn = {c: 0.0 for c in combs if len(c) > 1}
    sizes = np.array([len(c) for c in combs])
    for t, w in enumerate(weights):
        I1 = np.array([spec[c][t] for c in combs])
        order = np.lexsort((sizes, I1))
        I1, lab, lens = I1[order], [combs[i] for i in order], sizes[order]
        for l in range(1, lens.max()):
            big = np.where(lens == l + 1)[0]
            I1[big[I1[big] < I1[lens == l].max()]] = 0.0
        order = np.lexsort((lens, I1))
        I1, lab = I1[order], [lab[i] for i in order]
        D = np.diff(I1, prepend=0.0)
        red = list(range(n_src))
        for d, c in zip(D, lab):
            if len(c) == 1:
                R[tuple(red)] = R.get(tuple(red), 0.0) + d * w
                red.remove(c[0])
            else:
                Syn[c] += d * w
    return R, Syn


def surd_gaussian_quadrature(snr: dict, n_src: int, n_q: int = 80):
    """SURD for a scalar Gaussian target with Gaussian sources, by Gauss-Hermite quadrature
    over the target value t. A subset with signal-to-noise ratio s has specific information
    i(t) = 1/2 [ln(1 + s) - s / (1 + s) + u^2 s / (1 + s)] / ln 2 bits, u = t / std(t),
    the divergence of p(sources | t) from p(sources)."""
    x, w = np.polynomial.hermite_e.hermegauss(n_q)
    w = w / w.sum()
    spec = {c: 0.5 * (np.log1p(s) - s / (1 + s) + x ** 2 * s / (1 + s)) / np.log(2)
            for c, s in snr.items()}
    return _surd_assign(spec, w, n_src)


def surd_gaussian(mi: dict, n_src: int):
    """SURD for a scalar Gaussian target from the mutual information of each subset alone.

    The specific information of a subset increases with its signal-to-noise ratio at every
    target value, so the sorting is the same for every value, and averaging the increments
    over the target turns specific information into mutual information. The result is the
    minimum-mutual-information decomposition: the redundancy shared by all sources is the
    smallest single-source information, and so on up the sorted list."""
    return _surd_assign({c: np.array([v]) for c, v in mi.items()}, np.array([1.0]), n_src)


# -- Lozano-Duran and Arranz (2022): information leak ------------------------------------

def information_leak(body, observed, target: int, fs: float) -> dict:
    """The part of Lozano-Duran and Arranz's information leak that does not depend on a
    resolution, for one step of a body's stationary thermal motion.

    The next value of the state coordinate `target` is predicted from the present of the
    `observed` coordinates. `leak` = I(z_target'; unobserved | observed), the bits about the
    next value that only the unobserved coordinates hold; `total` = I(z_target'; z), what the
    whole present state holds; `fraction` = leak / total."""
    s = body.discretize(1.0 / fs)
    N = s.Ad.shape[0]
    obs = list(observed)
    hidden = [i for i in range(N) if i not in obs]
    leak = one_step_cmi(s.Ad, s.Qd, s.P, hidden, [target], obs)
    total = one_step_cmi(s.Ad, s.Qd, s.P, list(range(N)), [target], [])
    return dict(leak=leak, total=total, fraction=leak / total)
