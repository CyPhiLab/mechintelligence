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
"""
from __future__ import annotations

import dataclasses

import numpy as np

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
