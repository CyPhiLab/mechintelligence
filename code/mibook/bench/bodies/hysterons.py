"""A mechanical memory of a discrete driving history: the beam counter.

`beam_counter`: the counting metamaterial of Kwakernaak and van Hecke (2023), "Counting and
sequential information processing in mechanical metamaterials", Phys. Rev. Lett. 130:
268204. A strip of n unit cells is compressed cyclically between strains eps_m and eps_M.
Each cell i holds a slender "m-beam" that is buckled left (state s_i = 0) or right
(s_i = 1), and a thicker "s-beam" that carries the interaction to the next cell (their
Fig. 1b). The printed update rule (their Sect. II, Fig. 3 and Supplement D) has two phases:

  up:    when the strain rises above the critical strain eps†_i of cell i, the 1 state of
         m_i is copied to s_i (the s-beam snaps right);
  down:  when the strain is lowered back to eps_m, the m-beam of cell i + 1, pressed
         between two s-beams, snaps right. All other two-cell states ({00}, {01}, {11}) are
         unchanged by a cycle.

So one compression cycle with peak strain eps_M does, for all cells at once,

    s_{i+1} <- s_{i+1} or (s_i and eps_M > eps†_i),

and a 1 advances by at most one cell per cycle. Ramping the strain to zero and back
resets the strip to {100...0}. A state that is a run of 1s followed by 0s is labelled by
its number of 0s, sigma; a counter of n cells counts down from sigma = n - 1 to 0.

Printed parameter values (main text, Sect. III): critical strains of the three cell types
(eps†_a, eps†_b, eps†_c) = (0.073(4), 0.085(3), 0.092(2)); peak strains of the three
driving cycles (A, B, C) = (0.078, 0.089, 0.099); eps_m = 0.026 (Fig. 2 caption). Their
Supplement Table II lists the critical strain measured for each cell (`TABLE_II`).

A counter is named by its cell types, one letter per copy step: "bac" has n = 4 cells and
the step from sigma = 3 needs eps_M > eps†_b, the next eps†_a, the last eps†_c (their
Fig. 4c). An aggregate metamaterial "aaa|bbb|ccc|bac" is several counters under the same
strain (their Fig. 4).

The body has no state-space model and no declared potential energy; it is a finite-state
machine written by snapping. The noise declared here is an assumption of the book, of the
size of the printed scatter: in each cycle each critical strain is shifted by an
independent Gaussian of standard deviation `sigma`, so a copy step with margin
eps_M - eps†_i happens with probability Phi(margin / sigma). The distribution over states
is then an exact finite Markov chain.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import erf, log2, sqrt

from .. import register

# Main text, Sect. III: critical strains, their printed scatter, and the peak strains.
EPS_DAGGER = {"a": 0.073, "b": 0.085, "c": 0.092}
EPS_SCATTER = {"a": 0.004, "b": 0.003, "c": 0.002}
EPS_PEAK = {"A": 0.078, "B": 0.089, "C": 0.099}
EPS_MIN = 0.026                                   # Fig. 2 caption
# Supplement Table II: measured critical strain of each copy step of the four samples.
TABLE_II = {"aaa": (0.0696, 0.0758, 0.0771), "bbb": (0.0817, 0.0847, 0.0876),
            "ccc": (0.0928, 0.0944, 0.0930), "bac": (0.0785, 0.0758, 0.0903)}


def copy_prob(eps_peak: float, eps_dagger: float, sigma: float) -> float:
    """Probability that a copy step happens in one cycle when the critical strain is
    shifted by N(0, sigma^2): Phi((eps_M - eps†) / sigma). sigma = 0 gives the printed
    rule, eps_M > eps†."""
    if sigma <= 0:
        return 1.0 if eps_peak > eps_dagger else 0.0
    return 0.5 * (1 + erf((eps_peak - eps_dagger) / (sigma * sqrt(2))))


@dataclass(frozen=True)
class BeamCounter:
    """One strip. `thresholds[i]` is the critical strain of the copy from cell i to cell
    i + 1, so the strip has len(thresholds) + 1 cells."""
    thresholds: tuple
    name: str = ""

    @classmethod
    def from_letters(cls, letters: str, eps_dagger=None):
        e = EPS_DAGGER if eps_dagger is None else eps_dagger
        return cls(tuple(e[c] for c in letters), letters)

    @property
    def n(self) -> int:
        return len(self.thresholds) + 1

    def reset(self) -> tuple:
        """State after ramping the strain from zero to eps_m: {100...0} (Fig. 2a)."""
        return (1,) + (0,) * (self.n - 1)

    def up(self, state, eps_peak: float) -> tuple:
        """Up phase: which s-beams have snapped right at the peak strain."""
        return tuple(int(state[i] == 1 and eps_peak > self.thresholds[i])
                     for i in range(self.n - 1))

    def down(self, state, snapped) -> tuple:
        """Down phase: the m-beam to the right of each snapped s-beam snaps right."""
        return (state[0],) + tuple(int(state[i + 1] or snapped[i]) for i in range(self.n - 1))

    def cycle(self, state, eps_peak: float) -> tuple:
        """One compression cycle eps_m -> eps_M -> eps_m."""
        return self.down(state, self.up(state, eps_peak))

    def pathway(self, peaks, state=None) -> list:
        """States at eps_m before the first cycle and after each cycle. `peaks` is a word
        such as "BAC" or a sequence of peak strains."""
        s = self.reset() if state is None else tuple(state)
        out = [s]
        for p in peaks:
            s = self.cycle(s, EPS_PEAK[p] if isinstance(p, str) else p)
            out.append(s)
        return out

    def run(self, peaks, state=None) -> tuple:
        return self.pathway(peaks, state)[-1]

    def transient(self, state, eps_peak: float) -> int:
        """Number of cycles at one peak strain before the state stops changing (tau)."""
        s, k = tuple(state), 0
        while (nxt := self.cycle(s, eps_peak)) != s:
            s, k = nxt, k + 1
        return k

    def transition_graph(self, alphabet="ABC", state=None) -> dict:
        """All states reachable from `state` (default: the reset state) by cycles from
        `alphabet`, as {state: {letter: next state}} (their Fig. 4c)."""
        start = self.reset() if state is None else tuple(state)
        graph, todo = {}, [start]
        while todo:
            s = todo.pop()
            if s in graph:
                continue
            graph[s] = {a: self.cycle(s, EPS_PEAK[a]) for a in alphabet}
            todo.extend(graph[s].values())
        return graph

    # ---- declared noise: exact Markov chain over states ----
    def step_distribution(self, dist: dict, eps_peak: float, sigma: float) -> dict:
        """One noisy cycle. Each copy step that would change the strip (s_i = 1,
        s_{i+1} = 0) happens independently with probability `copy_prob`."""
        out: dict = {}
        for s, w in dist.items():
            cand = [i for i in range(self.n - 1) if s[i] == 1 and s[i + 1] == 0]
            ps = [copy_prob(eps_peak, self.thresholds[i], sigma) for i in cand]
            for hits in product((0, 1), repeat=len(cand)):
                pr = w
                for h, p in zip(hits, ps):
                    pr *= p if h else 1 - p
                if pr == 0.0:
                    continue
                t = list(s)
                for h, i in zip(hits, cand):
                    if h:
                        t[i + 1] = 1
                out[tuple(t)] = out.get(tuple(t), 0.0) + pr
        return out

    def distribution(self, peaks, sigma: float, state=None) -> dict:
        """Distribution over states after the cycles in `peaks`, with threshold noise."""
        d = {self.reset() if state is None else tuple(state): 1.0}
        for p in peaks:
            d = self.step_distribution(d, EPS_PEAK[p] if isinstance(p, str) else p, sigma)
        return d


def n_zeros(state) -> int:
    """sigma: the number of 0 beams."""
    return len(state) - sum(state)


@dataclass(frozen=True)
class Aggregate:
    """Several counters compressed together, e.g. Aggregate.from_name("aaa|bbb|ccc|bac")."""
    counters: tuple

    @classmethod
    def from_name(cls, name: str, eps_dagger=None):
        return cls(tuple(BeamCounter.from_letters(w, eps_dagger) for w in name.split("|")))

    def sigmas(self, word) -> tuple:
        """Number of 0 beams in each counter after the driving word, from reset."""
        return tuple(n_zeros(c.run(word)) for c in self.counters)

    def pathway(self, word) -> list:
        return [self.sigmas(word[:k]) for k in range(len(word) + 1)]

    def words_reaching(self, target, length: int, alphabet="ABC") -> list:
        """All words of the given length that leave the aggregate in state `target`."""
        return ["".join(w) for w in product(alphabet, repeat=length)
                if self.sigmas(w) == tuple(target)]

    def distribution(self, word, sigma: float) -> dict:
        """Joint distribution of the counters' sigmas. The counters share the strain but
        their threshold shifts are independent, so the joint is a product."""
        joint = {(): 1.0}
        for c in self.counters:
            marg: dict = {}
            for s, w in c.distribution(word, sigma).items():
                marg[n_zeros(s)] = marg.get(n_zeros(s), 0.0) + w
            joint = {k + (z,): w * v for k, w in joint.items() for z, v in marg.items()}
        return joint


def mutual_information_bits(conditionals: list) -> float:
    """I(H; S) in bits for a history H uniform over len(conditionals) values, where
    conditionals[h] is the distribution {state: probability} of the final state S."""
    m = len(conditionals)
    marg: dict = {}
    for d in conditionals:
        for s, w in d.items():
            marg[s] = marg.get(s, 0.0) + w / m
    return sum(w / m * log2(w / marg[s]) for d in conditionals for s, w in d.items() if w > 0)


def count_bits(sigma: float, n: int = 11, cell: str = "b", cycle: str = "B") -> float:
    """Baseline 1: I(K; final state) for a homogeneous counter of n cells, where K, the
    number of cycles applied since reset, is uniform on 0..n-1. Without noise the state
    names K and the value is log2(n)."""
    c = BeamCounter.from_letters(cell * (n - 1))
    return mutual_information_bits([c.distribution(cycle * k, sigma) for k in range(n)])


def word_bits(sigma: float, name: str = "aaa|bbb|ccc|bac", length: int = 3,
              alphabet: str = "ABC") -> float:
    """Baseline 2: I(word; final state) for an aggregate driven by a word drawn uniformly
    from all words of the given length."""
    agg = Aggregate.from_name(name)
    return mutual_information_bits([agg.distribution(w, sigma)
                                    for w in product(alphabet, repeat=length)])


def half_loss_sigma(bits, lo: float = 1e-5, hi: float = 1.0, tol: float = 1e-4) -> float:
    """The threshold noise at which `bits(sigma)` is half its noiseless value, by bisection
    on log sigma. For these bodies the bits fall towards a floor that is below half, so
    the crossing between lo and hi is unique in the cases used."""
    target = 0.5 * bits(0.0)
    while hi / lo > 1 + tol:
        mid = sqrt(lo * hi)
        lo, hi = (mid, hi) if bits(mid) > target else (lo, mid)
    return sqrt(lo * hi)


@register("beam_counter", "2-nonlinear",
          "Counting metamaterial after Kwakernaak and van Hecke 2023: a strip of buckled "
          "beams in which each compression cycle above a critical strain copies a 1 one "
          "cell to the right; a finite-state memory of the driving history.")
def beam_counter(letters: str = "bbbbbbbbbb") -> BeamCounter:
    """Default: the n = 11 counter of their Fig. 2, with the printed critical strain of the
    b cell. This body is a finite-state machine (`BeamCounter`), with no MechSim model."""
    return BeamCounter.from_letters(letters)
