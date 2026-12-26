"""Lattice geometries, coherent-core region enumeration and inclusion-exclusion weights."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

Region = frozenset[int]
Edge = tuple[int, int, float]


@dataclass
class Lattice:
    """Ising coupling graph: ``n`` spins and edges ``(i[k], j[k], J[k])``."""

    name: str
    n: int
    i: np.ndarray
    j: np.ndarray
    J: np.ndarray

    @property
    def edges(self) -> list[Edge]:
        """Edges as a list of ``(i, j, J)`` Python tuples."""
        return list(zip(self.i.tolist(), self.j.tolist(), self.J.tolist(), strict=True))

    def neighbours(self) -> dict[int, dict[int, float]]:
        """Adjacency map ``spin -> {neighbour: J}``."""
        nb: dict[int, dict[int, float]] = {k: {} for k in range(self.n)}
        for a, b, J in self.edges:
            nb[a][b] = J
            nb[b][a] = J
        return nb

    def energy(self, C: np.ndarray) -> float:
        """Classical problem energy ``sum_ij J_ij C_ij`` for a correlation matrix ``C``."""
        return float(sum(J * C[a, b] for a, b, J in self.edges))


def load_instance(path: str, name: str) -> Lattice:
    """Read one instance file of the Zenodo record."""
    z = np.load(path, allow_pickle=False)
    n = int(max(z["i"].max(), z["j"].max()) + 1)
    return Lattice(name, n, z["i"].astype(int), z["j"].astype(int), z["Jij"].astype(float))


def cylinder_regions(q: int, n: int = 64, width: int = 8) -> set[Region]:
    """Rectangles of at most ``q`` spins on the cylinder (label ``x * width + y``, y periodic)."""
    ax = n // width
    regions = set()
    for h in range(1, ax + 1):
        for b in range(1, width + 1):
            if h * b > q:
                continue
            for x0 in range(ax - h + 1):
                for y0 in range(width):
                    regions.add(
                        frozenset(
                            x * width + ((y0 + t) % width)
                            for x in range(x0, x0 + h)
                            for t in range(b)
                        )
                    )
    return regions


def diamond_regions(q: int) -> set[Region]:
    """Rectangles on the 5 x 2 x 5 diamond grid (label ``x + 5 z + 10 y``).

    Rectangles run along the two outer indices x and y and always keep both sites
    along the middle index z.
    """
    regions = set()
    for h in range(1, 6):
        for b in range(1, 6):
            if 2 * h * b > q:
                continue
            for x0 in range(5 - h + 1):
                for y0 in range(5 - b + 1):
                    regions.add(
                        frozenset(
                            x + 5 * z + 10 * y
                            for x in range(x0, x0 + h)
                            for y in range(y0, y0 + b)
                            for z in range(2)
                        )
                    )
    return regions


def dimer_regions(q: int) -> set[Region]:
    """Boxes of whole dimers on the 3 x 3 x 3 lattice (dimer ``a = x + 3y + 9z``, z periodic)."""
    regions = set()
    for dx in range(1, 4):
        for dy in range(1, 4):
            for dz in range(1, 4):
                if 2 * dx * dy * dz > q:
                    continue
                for x0 in range(3 - dx + 1):
                    for y0 in range(3 - dy + 1):
                        for z0 in range(3):
                            dimers = {
                                x + 3 * y + 9 * ((z0 + t) % 3)
                                for x in range(x0, x0 + dx)
                                for y in range(y0, y0 + dy)
                                for t in range(dz)
                            }
                            regions.add(frozenset(dimers | {a + 27 for a in dimers}))
    return regions


REGIONS = {"cylinder": cylinder_regions, "diamond": diamond_regions, "dimer": dimer_regions}


def get_regions(lattice_name: str, q: int) -> set[Region]:
    """Coherent-core regions of at most ``q`` spins for a named lattice."""
    if lattice_name not in REGIONS:
        raise ValueError(lattice_name)
    return REGIONS[lattice_name](q)


def region_weights(regions: Iterable[Region]) -> dict[Region, float]:
    """Inclusion-exclusion weights ``w_R = 1 - sum_{S strictly containing R} w_S``."""
    w: dict[Region, float] = {}
    for R in sorted(regions, key=lambda r: -len(r)):
        s = 1.0
        for S, wS in w.items():
            if R < S:
                s -= wS
        w[R] = s
    return w


def weighted_regions(regions: Iterable[Region], tol: float = 1e-12) -> list[tuple[Region, float]]:
    """Regions with a non-zero weight, largest first and then in label order."""
    w = region_weights(regions)
    tasks = [(r, wr) for r, wr in w.items() if abs(wr) > tol]
    return sorted(tasks, key=lambda t: (-len(t[0]), sorted(t[0])))


def core_problem(
    lattice: Lattice, region: Region, neighbours: dict[int, dict[int, float]] | None = None
) -> tuple[list[int], list[Edge], list[list[tuple[int, float]]]]:
    """Local labels, internal edges and boundary couplings of one coherent core.

    Spins are relabelled ``0 .. q-1`` in increasing label order. With ``neighbours``
    (from ``Lattice.neighbours``) the boundary spins are returned too, each as a list
    of ``(local_core_index, J)`` pairs; without it the boundary list is empty.
    """
    labels = sorted(region)
    l2i = {v: k for k, v in enumerate(labels)}
    edges = [(l2i[a], l2i[b], J) for a, b, J in lattice.edges if a in region and b in region]
    boundary: dict[int, list[tuple[int, float]]] = {}
    if neighbours is not None:
        for v in labels:
            for u, J in neighbours[v].items():
                if u not in region:
                    boundary.setdefault(u, []).append((l2i[v], float(J)))
    return labels, edges, list(boundary.values())
