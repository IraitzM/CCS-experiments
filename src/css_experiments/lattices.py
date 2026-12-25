"""Lattice geometries, coherent-core region enumeration and inclusion-exclusion weights."""
from __future__ import annotations
from dataclasses import dataclass
from itertools import product
import numpy as np


@dataclass
class Lattice:
    name: str
    n: int
    i: np.ndarray
    j: np.ndarray
    J: np.ndarray

    @property
    def edges(self):
        return list(zip(self.i.tolist(), self.j.tolist(), self.J.tolist()))

    def neighbours(self):
        nb = {k: {} for k in range(self.n)}
        for a, b, J in self.edges:
            nb[a][b] = J
            nb[b][a] = J
        return nb


def load_instance(path: str, name: str) -> Lattice:
    z = np.load(path, allow_pickle=False)
    return Lattice(name, int(max(z["i"].max(), z["j"].max()) + 1),
                   z["i"].astype(int), z["j"].astype(int), z["Jij"].astype(float))


def cylinder_coords(n: int = 64, width: int = 8):
    # label = x * width + y ; x axial (open), y circumferential (periodic)
    return [(i // width, i % width) for i in range(n)]


def diamond_coords():
    # 5 x 2 x 5 effective grid; label = x + 5*z + 10*y
    coords = {}
    for y in range(5):
        for z in range(2):
            for x in range(5):
                coords[x + 5 * z + 10 * y] = (x, y, z)
    return coords


def dimer_coords():
    # label a = x+3y+9z, spin labels (a, a+27)
    coords = {}
    for a in range(27):
        z = a // 9
        y = (a % 9) // 3
        x = a % 3
        coords[a] = (x, y, z)
        coords[a + 27] = (x, y, z)
    return coords


def cylinder_regions(q: int, n: int = 64, width: int = 8):
    ax = n // width
    regions = set()
    for h in range(1, ax + 1):
        for b in range(1, width + 1):
            if h * b > q:
                continue
            for x0 in range(0, ax - h + 1):
                for y0 in range(width):
                    reg = frozenset(x * width + ((y0 + t) % width)
                                    for x in range(x0, x0 + h)
                                    for t in range(b))
                    regions.add(reg)
    return regions


def diamond_regions(q: int):
    # 5 x 2 x 5 (x, z, y): rectangles along the two outer indices x, y,
    # retaining both sites along the middle (z) index.
    def idx(x, y, z):
        return x + 5 * z + 10 * y
    regions = set()
    for h in range(1, 6):
        for b in range(1, 6):
            if 2 * h * b > q:
                continue
            for x0 in range(0, 5 - h + 1):
                for y0 in range(0, 5 - b + 1):
                    reg = frozenset(idx(x, y, z)
                                    for x in range(x0, x0 + h)
                                    for y in range(y0, y0 + b)
                                    for z in range(2))
                    regions.add(reg)
    return regions


def dimer_regions(q: int):
    regions = set()
    for dx in range(1, 4):
        for dy in range(1, 4):
            for dz in range(1, 4):
                nd = dx * dy * dz
                if 2 * nd > q:
                    continue
                for x0 in range(0, 3 - dx + 1):
                    for y0 in range(0, 3 - dy + 1):
                        for z0 in range(3):
                            spins = set()
                            for x in range(x0, x0 + dx):
                                for y in range(y0, y0 + dy):
                                    for t in range(dz):
                                        a = x + 3 * y + 9 * ((z0 + t) % 3)
                                        spins.add(a)
                                        spins.add(a + 27)
                            regions.add(frozenset(spins))
    return regions


def get_regions(lattice_name: str, q: int):
    if lattice_name == "cylinder":
        return cylinder_regions(q)
    if lattice_name == "diamond":
        return diamond_regions(q)
    if lattice_name == "dimer":
        return dimer_regions(q)
    raise ValueError(lattice_name)


def region_weights(regions):
    """Weights w_R = 1 - sum_{S strictly containing R} w_S."""
    ordered = sorted(regions, key=lambda r: -len(r))
    w = {}
    for R in ordered:
        s = 1.0
        for S, wS in w.items():
            if R < S:
                s -= wS
        w[R] = s
    return w
