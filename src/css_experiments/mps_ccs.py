"""Blocked MPS coherent-core simulation (MPS-CCS): geometry and set-up.

This module holds everything that does not touch tensors: block partitions, the
block order along the MPS, the assignment of inter-block couplings to stars, the
local block operators and the paper's time grid. The tensor-network engine, which
runs on a CPU or a CUDA device, is ``mps_ccs_torch.MPSCCSTorch``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from .data import load_lattice
from .lattices import Lattice

Interval = tuple[float, float, float]


class Partition:
    """Disjoint blocks of spins, in MPS order, with lookup tables spin -> (block, bit)."""

    def __init__(self, blocks: Sequence[Sequence[int]], name: str) -> None:
        """Store the blocks and build the lookup tables."""
        self.blocks = [list(b) for b in blocks]
        self.name = name
        self.L = len(self.blocks)
        self.dims = [1 << len(b) for b in self.blocks]
        self.block_of: dict[int, int] = {}
        self.local_of: dict[int, int] = {}
        for k, blk in enumerate(self.blocks):
            for p, spin in enumerate(blk):
                self.block_of[spin] = k
                self.local_of[spin] = p

    def n_spins(self) -> int:
        """Total number of spins."""
        return sum(len(b) for b in self.blocks)


def cylinder_partition() -> Partition:
    """Each ring of 8 spins split into blocks of 3, 3 and 2 consecutive spins."""
    width, n = 8, 64
    blocks = [
        [x * width + y for y in ys]
        for x in range(n // width)
        for ys in ([0, 1, 2], [3, 4, 5], [6, 7])
    ]
    return Partition(blocks, "cylinder")


def dimer_partition() -> Partition:
    """One block per dimer (a, a+27), a = x + 3y + 9z, with x slowest and z fastest."""
    blocks = []
    for x in range(3):
        for y in range(3):
            for z in range(3):
                a = x + 3 * y + 9 * z
                blocks.append([a, a + 27])
    return Partition(blocks, "dimer")


def _owners(blocks: Sequence[Sequence[int]]) -> dict[int, int]:
    """Map spin -> index of the block that holds it."""
    return {s: k for k, blk in enumerate(blocks) for s in blk}


def _cut(blocks: Sequence[Sequence[int]], edges: Sequence[tuple[int, int]]) -> int:
    """Number of edges between different blocks."""
    owner = _owners(blocks)
    return sum(1 for a, b in edges if owner[a] != owner[b])


def diamond_partition(lat: Lattice | None = None, iters: int = 60000) -> Partition:
    """Partition the 50-spin diamond lattice into 16 triples and one pair.

    The partition is chosen once from the unweighted lattice graph by local
    search minimising the number of inter-block edges. The random generator has
    a fixed seed, so every instance gets the same partition.
    """
    rng = np.random.default_rng(12345)
    if lat is None:
        lat = load_lattice("diamond", 0)
    edges = [(a, b) for a, b, _ in lat.edges]
    nit = iters // 20
    best, best_cut = None, 10**9
    for _ in range(20):
        spins = list(range(50))
        rng.shuffle(spins)
        blocks = [spins[3 * k : 3 * k + 3] for k in range(16)] + [spins[48:50]]
        owner = _owners(blocks)
        for it in range(nit):
            a = int(rng.integers(0, 50))
            b = int(rng.integers(0, 50))
            if a == b or owner[a] == owner[b]:
                continue
            ka, kb = owner[a], owner[b]
            delta = 0
            for x, y in edges:
                if x not in (a, b) and y not in (a, b):
                    continue
                ox = kb if x == a else ka if x == b else owner[x]
                oy = kb if y == a else ka if y == b else owner[y]
                delta += int(ox != oy) - int(owner[x] != owner[y])
            T = max(0.01, 2.0 * (1.0 - it / max(1, nit)))
            if delta <= 0 or rng.random() < math.exp(-delta / T):
                ia, ib = blocks[ka].index(a), blocks[kb].index(b)
                blocks[ka][ia], blocks[kb][ib] = b, a
                owner[a], owner[b] = kb, ka
        cut = _cut(blocks, edges)
        if cut < best_cut:
            best_cut = cut
            best = [list(b) for b in blocks]
    assert best is not None
    # spins sorted by label within each block, blocks by their smallest label
    # (the block-order optimisation reorders them later)
    return Partition(sorted(sorted(b) for b in best), "diamond")


def build_partition(name: str, seed: int = 0) -> Partition:
    """The block partition of a benchmark lattice (the same for every instance seed)."""
    if name == "cylinder":
        return cylinder_partition()
    if name == "dimer":
        return dimer_partition()
    if name == "diamond":
        return diamond_partition()
    raise ValueError(name)


def _block_weights(part: Partition, lat: Lattice) -> np.ndarray:
    """Sum of |J| between every pair of blocks."""
    W = np.zeros((part.L, part.L), dtype=np.float64)
    for a, b, J in lat.edges:
        ka, kb = part.block_of[a], part.block_of[b]
        if ka != kb:
            W[ka, kb] += abs(J)
            W[kb, ka] += abs(J)
    return W


def _exact_minla_order(part: Partition, lat: Lattice) -> Partition:
    """Exact minimum weighted linear arrangement for up to ~20 blocks.

    Uses the identity sum of cut weights over prefixes, solved by subset DP in
    O(L 2^L).
    """
    L = part.L
    W = _block_weights(part, lat)
    N = 1 << L
    deg = W.sum(axis=1)
    cut = np.zeros(N, dtype=np.float64)
    for mask in range(1, N):
        lsb = mask & -mask
        v = lsb.bit_length() - 1
        prev = mask ^ lsb
        s = 0.0
        mm = prev
        while mm:
            b = mm & -mm
            s += W[v, b.bit_length() - 1]
            mm ^= b
        cut[mask] = cut[prev] + deg[v] - 2.0 * s
    dp = np.full(N, np.inf)
    parent = np.full(N, -1, dtype=np.int8)
    for mask in range(1, N):
        if mask & (mask - 1) == 0:
            dp[mask] = 0.0
            parent[mask] = mask.bit_length() - 1
            continue
        best = np.inf
        bv = -1
        mm = mask
        while mm:
            b = mm & -mm
            prev = mask ^ b
            val = dp[prev] + cut[prev]
            if val < best:
                best = val
                bv = b.bit_length() - 1
            mm ^= b
        dp[mask] = best
        parent[mask] = bv
    mask = N - 1
    order = []
    while mask:
        v = int(parent[mask])
        order.append(v)
        mask ^= 1 << v
    return Partition([part.blocks[i] for i in order[::-1]], part.name)


def optimize_block_order(
    part: Partition, lat: Lattice, fixed: bool = False, iters: int = 12000, rng_seed: int = 0
) -> Partition:
    """Optimise the permutation of blocks to minimise weighted interaction span.

    Exact for up to 18 blocks; simulated annealing over positions beyond that.
    """
    if fixed:
        return part
    L = part.L
    if L <= 18:
        return _exact_minla_order(part, lat)
    W = _block_weights(part, lat)

    def cost(perm: list[int]) -> float:
        """Sum of coupling weight times distance along the MPS."""
        p = np.empty(L, dtype=int)
        p[perm] = np.arange(L)
        c = 0.0
        for i in range(L):
            for j in range(i + 1, L):
                if W[i, j]:
                    c += W[i, j] * abs(int(p[i]) - int(p[j]))
        return c

    perm = list(range(L))
    rng = np.random.default_rng(rng_seed)
    cur = cost(perm)
    T0 = max(1.0, cur * 0.05)
    for it in range(iters):
        i = int(rng.integers(0, L))
        j = int(rng.integers(0, L))
        if i == j:
            continue
        perm[i], perm[j] = perm[j], perm[i]
        new = cost(perm)
        T = T0 * (1.0 - it / iters) + 1e-4
        if new <= cur or rng.random() < math.exp((cur - new) / T):
            cur = new
        else:
            perm[i], perm[j] = perm[j], perm[i]
    # The final state of the annealing is kept (not the best one seen), as in every
    # published run. perm[position] = original block index.
    return Partition([part.blocks[perm[i]] for i in range(L)], part.name)


def assign_stars(
    part: Partition, lat: Lattice, iters: int = 200000, rng_seed: int = 0
) -> list[dict]:
    """Assign every inter-block edge to one endpoint (star centre).

    Returns a list of star dicts. Each star has a centre block/local spin and a
    list of neighbours (block, local_bit, J). The binary orientation of the
    inter-block edges is optimised by simulated annealing on the sum of star
    spans along the MPS.
    """
    inter = []
    for a, b, J in lat.edges:
        if part.block_of[a] != part.block_of[b]:
            inter.append((a, b, float(J)))
    E = len(inter)
    if E == 0:
        return []
    # orient[e] == 0: centre is a = inter[e][0]; 1: centre is b
    orient = [0] * E
    inc: dict[int, list[int]] = {}
    for e, (a, b, _) in enumerate(inter):
        inc.setdefault(a, []).append(e)
        inc.setdefault(b, []).append(e)

    def star_cost(c: int) -> int:
        """Number of blocks spanned by the star centred on spin ``c`` (0 if it has no edge)."""
        blocks = [part.block_of[c]]
        for e in inc.get(c, ()):
            a, b, _ = inter[e]
            if (orient[e] == 0 and a == c) or (orient[e] == 1 and b == c):
                blocks.append(part.block_of[b if a == c else a])
        if len(blocks) == 1:
            return 0
        return max(blocks) - min(blocks) + 1

    def pair_cost(e: int) -> int:
        """Span of the two stars that edge ``e`` can belong to."""
        a, b, _ = inter[e]
        return star_cost(a) + star_cost(b)

    # initial greedy orientations: assign each edge to the endpoint whose
    # current star has the smaller resulting span (ties keep input order)
    for e in range(E):
        orient[e] = 0
        c0 = pair_cost(e)
        orient[e] = 1
        c1 = pair_cost(e)
        orient[e] = 0 if c0 <= c1 else 1

    centres = {inter[e][0] if orient[e] == 0 else inter[e][1] for e in range(E)}
    cur = sum(star_cost(c) for c in centres)
    best = orient[:]
    best_cost = cur
    rng = np.random.default_rng(rng_seed)
    for it in range(iters):
        e = int(rng.integers(0, E))
        # only the two endpoint stars can change
        old_costs = pair_cost(e)
        orient[e] ^= 1
        delta = pair_cost(e) - old_costs
        T = max(1e-3, 1.0 - it / max(1, iters))
        if delta <= 0 or rng.random() < math.exp(-delta / T):
            cur += delta
            if cur < best_cost:
                best_cost = cur
                best = orient[:]
        else:
            orient[e] ^= 1

    # final deterministic coordinate-descent polish
    orient[:] = best
    changed = True
    while changed:
        changed = False
        for e in range(E):
            old = pair_cost(e)
            orient[e] ^= 1
            if pair_cost(e) < old:
                changed = True
            else:
                orient[e] ^= 1

    stars_raw: dict[int, list[tuple[int, float]]] = {}
    for e, (a, b, J) in enumerate(inter):
        c, n = (a, b) if orient[e] == 0 else (b, a)
        stars_raw.setdefault(c, []).append((n, J))
    stars = []
    for c, ns in stars_raw.items():
        bc = part.block_of[c]
        items = [(part.block_of[n], part.local_of[n], J) for n, J in ns]
        blocks_present = [bc] + [q for q, _, _ in items]
        stars.append(
            {
                "center_block": bc,
                "center_local": part.local_of[c],
                "neighbors": items,
                "l": min(blocks_present),
                "r": max(blocks_present),
            }
        )
    # Sort by centre block (and local spin) so sweeps follow the MPS order.
    stars.sort(key=lambda s: (s["center_block"], s["center_local"]))
    return stars


# ---------------------------------------------------------------------------
# Local block operators in the X basis (computational basis)
# ---------------------------------------------------------------------------


def block_field_phase(
    nspin: int, gamma: float, dt_half: float, imaginary: bool = False, tau: float | None = None
) -> np.ndarray:
    """Diagonal of the transverse-field step on one block, in the X basis.

    Real time gives ``exp(i pi gamma dt_half sum_i x_i)`` in complex64; imaginary
    time gives ``exp(pi tau gamma sum_i x_i)`` in float64.
    """
    xsum = np.array([nspin - 2 * s.bit_count() for s in range(1 << nspin)], dtype=np.float64)
    if imaginary:
        assert tau is not None
        return np.exp(np.pi * tau * gamma * xsum).astype(np.float64)
    return np.exp(1j * np.pi * gamma * dt_half * xsum).astype(np.complex64)


def block_intra_unitary(
    nspin: int,
    intra_edges: Sequence[tuple[int, int, float]],
    B: float,
    dt: float,
    imaginary: bool = False,
    tau: float | None = None,
) -> np.ndarray:
    """Product of the ZZ steps inside one block, in the X basis (where ZZ flips two bits)."""
    d = 1 << nspin
    idx = np.arange(d)
    U = np.eye(d, dtype=np.complex64)
    for bi, bj, J in intra_edges:
        mask = (1 << bi) | (1 << bj)
        if imaginary:
            assert tau is not None
            # U <- (cosh I - sinh P) U  with P the bit-flip permutation
            alpha = 2.0 * math.pi * B * J * tau
            U = math.cosh(alpha) * U - math.sinh(alpha) * U[idx ^ mask, :]
        else:
            # exp(-i theta P) = cos I - i sin P
            theta = 2.0 * math.pi * B * J * dt
            U = np.cos(theta) * U - (1j * np.sin(theta)) * U[idx ^ mask, :]
    return U.astype(np.complex64)


# ---------------------------------------------------------------------------
# Shared set-up of an MPS-CCS run
# ---------------------------------------------------------------------------


class MPSCCS:
    """Set-up of an MPS-CCS run: block order, stars, intra-block couplings and time grid.

    ``mps_ccs_torch.MPSCCSTorch`` adds the tensor network and the evolution.
    """

    def __init__(
        self,
        partition: Partition,
        lattice: Lattice,
        chi: int = 128,
        trunc_tol: float = 1e-7,
        optimize_order: bool = True,
        order_fixed: bool = False,
        verbose: bool = False,
        order_seed: int = 0,
        dt_scale: float = 1.0,
    ) -> None:
        """Order the blocks, assign the stars and sort the couplings inside blocks.

        ``order_seed`` seeds the block-order and star-assignment heuristics, and
        ``dt_scale`` multiplies every step of the paper's time grid.
        """
        self.part = partition
        self.lat = lattice
        self.chi = chi
        self.trunc_tol = float(trunc_tol)
        self.verbose = verbose
        self.dt_scale = float(dt_scale)
        if optimize_order and partition.name != "dimer":
            self.part = optimize_block_order(
                partition, lattice, fixed=order_fixed, rng_seed=order_seed
            )
        self.stars = assign_stars(self.part, lattice, rng_seed=order_seed)
        self.intra: list[list[tuple[int, int, float]]] = [[] for _ in range(self.part.L)]
        for a, b, J in lattice.edges:
            ka, kb = self.part.block_of[a], self.part.block_of[b]
            if ka == kb:
                self.intra[ka].append((self.part.local_of[a], self.part.local_of[b], float(J)))

    def time_steps(self, ta: float) -> list[Interval]:
        """Time grid of the paper, with every step multiplied by ``self.dt_scale``."""
        f = self.dt_scale
        if ta in (2, 7):
            return _uniform_grid(ta, 0.005 * f)
        if ta == 20:
            # variable grid for the 20 ns runs
            intervals = []
            t = 0.0
            for end, dt in [(9.0, 0.025 * f), (11.0, 0.05 * f), (20.0, 0.1 * f)]:
                n = round((end - t) / dt)
                intervals += [(t + k * dt, t + (k + 1) * dt, dt) for k in range(n)]
                t = end
            return intervals
        raise ValueError(ta)

    def intervals(self, ta: float, dt_override: float | None = None) -> list[Interval]:
        """The paper's grid, or a uniform grid of step ``dt_override``."""
        return self.time_steps(ta) if dt_override is None else _uniform_grid(ta, dt_override)


def _uniform_grid(ta: float, dt: float) -> list[Interval]:
    """Intervals ``(t_start, t_end, dt)`` of a uniform grid on ``[0, ta]``."""
    return [(k * dt, (k + 1) * dt, dt) for k in range(round(ta / dt))]
