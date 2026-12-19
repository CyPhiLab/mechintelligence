"""Moving to learn on a second body: a whisker pressed against a spring (threads T12, T17).

`probing.py` asks how a motor should move the leg to learn the stiffness of the ground.
This module asks the same of the vibrissa of `bodies.vibrissa`: the whisker touches an
object at its contact point, the object is a spring of stiffness k_o there, the motor is a
torque at the follicle (the base angle) and the record is the follicle angle, where the
mechanoreceptors sit. theta = log(k_o / k_o0).

The object spring is a test body of our own built on the published whisker model: the
model has the contact point and its load vector J, and the spring adds k_o J^T J to the
stiffness. k_o is given as a ratio to the whisker's own stiffness at the contact point,
k_w = 1 / (J K^-1 J^T).

The functions of `probing.py` work on any builder theta -> LinearBody with a "motor"
input; part selectors are passed as matrices.
"""
from __future__ import annotations

import dataclasses
from functools import lru_cache

import numpy as np

from . import probing as P
from .bodies.vibrissa import vibrissa

RATIOS = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)


def _load() -> np.ndarray:
    return np.atleast_2d(vibrissa().inputs["force"])


def whisker_stiffness() -> float:
    """k_w = 1 / (J K^-1 J^T): the whisker's stiffness seen at the contact point."""
    v, J = vibrissa(), _load()
    return 1.0 / float((J @ np.linalg.solve(v.K, J.T))[0, 0])


def builder(ratio: float):
    """theta -> the whisker on an object spring k_o = ratio * k_w * exp(theta), with a
    torque 'motor' at the follicle."""
    J, k_w = _load(), whisker_stiffness()

    def build(theta=0.0):
        th = float(np.atleast_1d(theta)[0])
        b = vibrissa()
        K = b.K + ratio * k_w * np.exp(th) * (J.T @ J)
        e = np.zeros((1, b.n))
        e[0, 0] = 1.0
        return dataclasses.replace(b, K=0.5 * (K + K.T), inputs={"motor": e})
    build.ks = None
    return build


def follicle() -> np.ndarray:
    return vibrissa().parts["follicle"]


def gain_peaks(ratio: float, f_max: float = 800.0, n: int = 3200) -> list[tuple[float, float]]:
    """Local maxima (Hz, value) of the long-window gain `probing.spectral_gain` at the
    follicle, largest first, keeping those above 1e-3 of the largest."""
    f = np.linspace(f_max / n, f_max, n)
    g = P.spectral_gain(builder(ratio), follicle(), f)
    pk = [(float(f[i]), float(g[i])) for i in range(1, n - 1)
          if g[i] > g[i - 1] and g[i] > g[i + 1] and g[i] > 1e-3 * g.max()]
    return sorted(pk, key=lambda p: -p[1])


@lru_cache(maxsize=None)
def study(ratio: float, T: float = P.T_SHORT) -> dict:
    """Best probe in a window T, the object mode (the mode with the largest share of its
    strain energy in the object spring), and the long-window gain peaks."""
    bld = builder(ratio)
    sh = P.probe_shape(bld, part=follicle(), T=T)
    md = sorted(P.modes(bld), key=lambda r: r["f_hz"])
    obj = max(md, key=lambda r: r["ground_share"])
    pk = gain_peaks(ratio)
    near = min(md, key=lambda r: abs(r["f_hz"] - sh["f_probe"]))
    return dict(f_probe=sh["f_probe"], f_object=obj["f_hz"], object_share=obj["ground_share"],
                object_zeta=obj["zeta"], ringup=1.0 / (obj["zeta"] * 2 * np.pi * obj["f_hz"]),
                f_peak=pk[0][0], peaks=pk, probe_mode=near, top_share=sh["top_share"])
