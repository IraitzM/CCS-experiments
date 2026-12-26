"""Small synthetic problems so the tests don't need the Zenodo data."""

import numpy as np

from css_experiments.lattices import Lattice


def linear_schedule(G0=5.0, B1=3.0, npts=1001):
    """(s, Gamma, B) table shaped like ADV1: transverse field off, couplings on."""
    s = np.linspace(0.0, 1.0, npts)
    return s, G0 * (1.0 - s) ** 2, B1 * (0.1 + 0.9 * s)


def ring_lattice(n=8, seed=0):
    """Ring plus a few chords, couplings on the 1/256 grid used by the data."""
    rng = np.random.default_rng(seed)
    edges = [(k, (k + 1) % n) for k in range(n)] + [(0, n // 2), (1, n // 2 + 2)]
    J = np.round(rng.uniform(-1, 1, len(edges)) * 256) / 256
    i, j = map(np.array, zip(*edges, strict=True))
    return Lattice("synthetic", n, i.astype(int), j.astype(int), J.astype(float))
