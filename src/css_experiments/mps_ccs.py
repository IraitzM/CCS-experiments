"""Blocked MPS coherent-core simulation (MPS-CCS) in the X basis."""
from __future__ import annotations
import math
import time
import numpy as np
from scipy.linalg import expm

from .data import load_lattice, DATA
from .core import load_schedule, gamma_beta


# ---------------------------------------------------------------------------
# Block partitions and block/(star) ordering
# ---------------------------------------------------------------------------

class Partition:
    def __init__(self, blocks, name):
        self.blocks = [list(b) for b in blocks]
        self.name = name
        self.L = len(self.blocks)
        self.dims = [1 << len(b) for b in self.blocks]
        self.block_of = {}
        self.local_of = {}
        for k, blk in enumerate(self.blocks):
            for p, spin in enumerate(blk):
                self.block_of[spin] = k
                self.local_of[spin] = p

    def n_spins(self):
        return sum(len(b) for b in self.blocks)


def cylinder_partition(lat=None):
    width = 8
    n = 64
    blocks = []
    for x in range(n // width):
        for ys in ([0, 1, 2], [3, 4, 5], [6, 7]):
            blocks.append([x * width + y for y in ys])
    return Partition(blocks, "cylinder")


def dimer_partition(lat=None):
    # 27 dimers labelled (a, a+27), a=x+3y+9z.  Paper order: x slowest, z fastest.
    blocks = []
    for x in range(3):
        for y in range(3):
            for z in range(3):
                a = x + 3 * y + 9 * z
                blocks.append([a, a + 27])
    return Partition(blocks, "dimer")


def diamond_partition(lat=None, seed=0, iters=60000):
    """Partition the 50-spin diamond lattice into 16 triples and one pair.

    The partition is chosen once from the unweighted lattice graph by local
    search minimising the number of inter-block edges.
    """
    rng = np.random.default_rng(12345)
    edges = []
    if lat is not None:
        edges = [(int(a), int(b), float(abs(J))) for a, b, J in lat.edges]
    else:
        tmp = load_lattice("diamond", 0)
        edges = [(int(a), int(b), 1.0) for a, b, J in tmp.edges]
    # use unweighted topology for a geometry-level partition
    edges_uw = [(a, b) for a, b, _ in edges]

    def cut_of(blocks):
        owner = {}
        for k, blk in enumerate(blocks):
            for s in blk:
                owner[s] = k
        return sum(1 for a, b in edges_uw if owner[a] != owner[b])

    best = None
    best_cut = 10**9
    for restart in range(20):
        spins = list(range(50))
        rng.shuffle(spins)
        sizes = [3] * 16 + [2]
        blocks = []
        pos = 0
        for sz in sizes:
            blocks.append(spins[pos:pos + sz])
            pos += sz
        owner = {}
        for k, blk in enumerate(blocks):
            for s in blk:
                owner[s] = k
        cut = cut_of(blocks)
        cur = cut
        T0 = 2.0
        for it in range(iters // 20):
            a = int(rng.integers(0, 50))
            b = int(rng.integers(0, 50))
            if a == b:
                continue
            ka, kb = owner[a], owner[b]
            if ka == kb:
                continue
            old = 0
            new = 0
            # compute cut change locally
            for x, y in edges_uw:
                if x not in (a, b) and y not in (a, b):
                    continue
                # owner after swap
                ox = kb if x == a else ka if x == b else owner[x]
                oy = kb if y == a else ka if y == b else owner[y]
                ox0 = owner[x]
                oy0 = owner[y]
                if ox0 != oy0:
                    old += 1
                if ox != oy:
                    new += 1
            delta = new - old
            T = max(0.01, T0 * (1.0 - it / max(1, iters // 20)))
            if delta <= 0 or rng.random() < math.exp(-delta / T):
                # swap
                ia = blocks[ka].index(a)
                ib = blocks[kb].index(b)
                blocks[ka][ia], blocks[kb][ib] = b, a
                owner[a], owner[b] = kb, ka
                cur += delta
        cut = cut_of(blocks)
        if cut < best_cut:
            best_cut = cut
            best = [list(b) for b in blocks]
    # Sort spins within each block by physical label for determinism
    best = [sorted(b) for b in best]
    # Sort blocks by smallest label initially; ordering optimisation will reorder
    best.sort(key=lambda b: b[0])
    return Partition(best, "diamond")


def build_partition(name, seed=0):
    if name == "cylinder":
        return cylinder_partition()
    if name == "dimer":
        return dimer_partition()
    if name == "diamond":
        return diamond_partition(seed=seed)
    raise ValueError(name)


def _exact_minla_order(part, lat):
    """Exact minimum weighted linear arrangement for up to ~20 blocks.

    Uses the identity sum of cut weights over prefixes, solved by subset DP in
    O(L 2^L).
    """
    L = part.L
    W = np.zeros((L, L), dtype=np.float64)
    for a, b, J in lat.edges:
        ka, kb = part.block_of[int(a)], part.block_of[int(b)]
        if ka != kb:
            W[ka, kb] += abs(J)
            W[kb, ka] += abs(J)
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
            u = b.bit_length() - 1
            s += W[v, u]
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
            v = b.bit_length() - 1
            prev = mask ^ b
            val = dp[prev] + cut[prev]
            if val < best:
                best = val
                bv = v
            mm ^= b
        dp[mask] = best
        parent[mask] = bv
    mask = N - 1
    order = []
    while mask:
        v = int(parent[mask])
        order.append(v)
        mask ^= 1 << v
    order = order[::-1]
    return Partition([part.blocks[i] for i in order], part.name)


def optimize_block_order(part, lat, fixed=False, iters=12000, rng_seed=0):
    """Optimise the permutation of blocks to minimise weighted interaction span."""
    if fixed:
        return part
    L = part.L
    if L <= 18:
        return _exact_minla_order(part, lat)
    # weighted inter-block interaction strengths
    W = np.zeros((L, L), dtype=float)
    for a, b, J in lat.edges:
        ka, kb = part.block_of[int(a)], part.block_of[int(b)]
        if ka != kb:
            W[ka, kb] += abs(J)
            W[kb, ka] += abs(J)
    # positions natural
    pos = list(range(L))
    # start from greedy nearest-neighbour order using strongest links
    # (simulated annealing over positions)
    def cost(perm):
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
    best = perm[:]
    bestc = cur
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
            if new < bestc:
                bestc = new
                best = perm[:]
        else:
            perm[i], perm[j] = perm[j], perm[i]
    # perm[position] = original block index; new order blocks = [part.blocks[perm[i]]]
    return Partition([part.blocks[perm[i]] for i in range(L)], part.name)


def assign_stars(part, lat, iters=200000, rng_seed=0):
    """Assign every inter-block edge to one endpoint (star centre).

    Returns a list of star dicts. Each star has a centre block/local spin and a
    list of neighbours (block, local_bit, J). The binary orientation of the
    inter-block edges is optimised by simulated annealing on the sum of star
    spans along the MPS.
    """
    inter = []
    for a, b, J in lat.edges:
        a = int(a); b = int(b)
        ka, kb = part.block_of[a], part.block_of[b]
        if ka == kb:
            continue
        inter.append((a, b, float(J)))
    E = len(inter)
    if E == 0:
        return []
    # orient[e] == 0: centre is a = inter[e][0]; 1: centre is b
    orient = [0] * E
    inc = {}
    for e, (a, b, J) in enumerate(inter):
        inc.setdefault(a, []).append(e)
        inc.setdefault(b, []).append(e)

    def center_of(e):
        a, b, _ = inter[e]
        return a if orient[e] == 0 else b

    def star_cost(c):
        blocks = [part.block_of[c]]
        for e in inc.get(c, ()):
            a, b, _ = inter[e]
            if (orient[e] == 0 and a == c) or (orient[e] == 1 and b == c):
                other = b if a == c else a
                blocks.append(part.block_of[other])
        if len(blocks) == 1:
            return 0
        return max(blocks) - min(blocks) + 1

    def total_cost():
        centres = set(center_of(e) for e in range(E))
        return sum(star_cost(c) for c in centres)

    # initial greedy orientations: assign each edge to the endpoint whose
    # current star has the smaller resulting span (ties keep input order)
    for e, (a, b, J) in enumerate(inter):
        # tentatively try both
        orient[e] = 0
        c0 = star_cost(a) + star_cost(b)
        orient[e] = 1
        c1 = star_cost(a) + star_cost(b)
        orient[e] = 0 if c0 <= c1 else 1

    cur = total_cost()
    best = orient[:]
    best_cost = cur
    rng = np.random.default_rng(rng_seed)
    T0 = 1.0
    for it in range(iters):
        e = int(rng.integers(0, E))
        a, b, _ = inter[e]
        # only the two endpoint stars can change
        old_costs = star_cost(a) + star_cost(b)
        orient[e] ^= 1
        new_costs = star_cost(a) + star_cost(b)
        delta = new_costs - old_costs
        T = max(1e-3, T0 * (1.0 - it / max(1, iters)))
        if delta <= 0 or rng.random() < math.exp(-delta / T):
            cur += delta
            if cur < best_cost:
                best_cost = cur
                best = orient[:]
        else:
            orient[e] ^= 1

    # final deterministic coordinate-descent polish
    orient = best[:]
    changed = True
    while changed:
        changed = False
        for e in range(E):
            a, b, _ = inter[e]
            old = star_cost(a) + star_cost(b)
            orient[e] ^= 1
            new = star_cost(a) + star_cost(b)
            if new < old:
                changed = True
            else:
                orient[e] ^= 1

    stars_raw = {}
    for e, (a, b, J) in enumerate(inter):
        c, n = (a, b) if orient[e] == 0 else (b, a)
        stars_raw.setdefault(c, []).append((n, J))
    stars = []
    for c, ns in stars_raw.items():
        bc = part.block_of[c]
        lc = part.local_of[c]
        items = [(part.block_of[n], part.local_of[n], J) for n, J in ns]
        blocks_present = [bc] + [q for q, _, _ in items]
        l, r = min(blocks_present), max(blocks_present)
        stars.append({"center_block": bc, "center_local": lc,
                      "neighbors": items, "l": l, "r": r})
    # Sort by centre block (and local spin) so sweeps follow the MPS order.
    stars.sort(key=lambda s: (s["center_block"], s["center_local"]))
    return stars


# ---------------------------------------------------------------------------
# Local block operators in the X basis (computational basis)
# ---------------------------------------------------------------------------

def single_qubit_gate_matrix(d, bit, G):
    """Embed a 2x2 matrix on local bit `bit` into the d-dimensional block."""
    M = np.zeros((d, d), dtype=G.dtype)
    mask = 1 << bit
    for s_in in range(d):
        p_in = (s_in >> bit) & 1
        base = s_in & ~mask
        for p_out in (0, 1):
            M[base | (p_out << bit), s_in] += G[p_out, p_in]
    return M


def projector_gate(d, bit, sigma):
    M = np.zeros((d, d), dtype=np.complex64)
    mask = 1 << bit
    for s in range(d):
        M[s, s] += 0.5
        M[s, s ^ mask] += 0.5 * sigma
    return M


def spin_flip_matrix(d, bit):
    M = np.zeros((d, d), dtype=np.complex64)
    mask = 1 << bit
    for s in range(d):
        M[s, s ^ mask] = 1.0
    return M


def block_field_phase(nspin, gamma, dt_half, imaginary=False, tau=None):
    d = 1 << nspin
    bits = np.arange(d)
    xsum = np.array([nspin - 2 * int(s).bit_count() for s in bits], dtype=np.float64)
    if imaginary:
        return np.exp(np.pi * tau * gamma * xsum).astype(np.float64)
    return np.exp(1j * np.pi * gamma * dt_half * xsum).astype(np.complex64)


def block_intra_unitary(nspin, intra_edges, B, dt, imaginary=False, tau=None):
    d = 1 << nspin
    U = np.eye(d, dtype=np.complex64)
    for bi, bj, J in intra_edges:
        mask = (1 << bi) | (1 << bj)
        if imaginary:
            alpha = 2.0 * math.pi * B * J * tau
            c = math.cosh(alpha)
            s = math.sinh(alpha)
            # U <- (c I - s P) U  with P the bit-flip permutation
            idx = np.arange(d)
            U = c * U - s * U[idx ^ mask, :]
        else:
            theta = 2.0 * math.pi * B * J * dt
            c = np.cos(theta)
            s = np.sin(theta)
            idx = np.arange(d)
            # exp(-i theta P) = c I - i s P
            U = c * U - (1j * s) * U[idx ^ mask, :]
    return U.astype(np.complex64)


# ---------------------------------------------------------------------------
# Mixed-canonical MPS
# ---------------------------------------------------------------------------

class MPS:
    def __init__(self, tensors, center=0):
        self.A = [np.asarray(a, dtype=np.complex64) for a in tensors]
        self.c = int(center)
        self.L = len(tensors)

    @classmethod
    def product_plus_x(cls, dims):
        tensors = []
        for d in dims:
            v = np.zeros((1, d, 1), dtype=np.complex64)
            v[0, 0, 0] = 1.0
            tensors.append(v)
        return cls(tensors, center=0)

    def copy(self):
        return MPS([a.copy() for a in self.A], self.c)

    def norm_center(self):
        c = self.c
        nrm = float(np.linalg.norm(self.A[c]))
        if nrm > 0:
            self.A[c] = self.A[c] / nrm
        return nrm

    def state_norm_sq(self):
        c = self.c
        return float(np.sum(np.abs(self.A[c]) ** 2))

    def move_center(self, target):
        while self.c < target:
            k = self.c
            A = self.A[k]
            Dl, d, Dr = A.shape
            Q, R = np.linalg.qr(A.reshape(Dl * d, Dr))
            self.A[k] = Q.reshape(Dl, d, Q.shape[1]).astype(np.complex64)
            self.A[k + 1] = np.tensordot(R, self.A[k + 1], axes=(1, 0)).astype(np.complex64)
            self.c += 1
        while self.c > target:
            k = self.c
            A = self.A[k]
            Dl, d, Dr = A.shape
            M = A.reshape(Dl, d * Dr)
            Q2, R2 = np.linalg.qr(M.conj().T)
            Q = Q2.conj().T
            X = R2.conj().T
            kk = Q.shape[0]
            self.A[k] = Q.reshape(kk, d, Dr).astype(np.complex64)
            self.A[k - 1] = np.tensordot(self.A[k - 1], X, axes=(2, 0)).astype(np.complex64)
            self.c -= 1

    def canonicalize(self, target=0):
        # left-canonicalize 0..target-1
        for k in range(0, target):
            A = self.A[k]
            Dl, d, Dr = A.shape
            Q, R = np.linalg.qr(A.reshape(Dl * d, Dr))
            self.A[k] = Q.reshape(Dl, d, Q.shape[1]).astype(np.complex64)
            self.A[k + 1] = np.tensordot(R, self.A[k + 1], axes=(1, 0)).astype(np.complex64)
        # right-canonicalize L-1..target+1
        for k in range(self.L - 1, target, -1):
            A = self.A[k]
            Dl, d, Dr = A.shape
            M = A.reshape(Dl, d * Dr)
            Q2, R2 = np.linalg.qr(M.conj().T)
            Q = Q2.conj().T
            X = R2.conj().T
            kk = Q.shape[0]
            self.A[k] = Q.reshape(kk, d, Dr).astype(np.complex64)
            self.A[k - 1] = np.tensordot(self.A[k - 1], X, axes=(2, 0)).astype(np.complex64)
        self.c = target


def apply_local_operator(A, U):
    # A: (Dl, din, Dr), U: (dout, din)
    return np.einsum('oi,lir->lor', U, A, optimize=True).astype(np.complex64)


def apply_all_local_ops(mps, ops):
    for k in range(mps.L):
        mps.A[k] = apply_local_operator(mps.A[k], ops[k])


def mps_apply_star(mps, star, B, dt, chi, trunc_tol=1e-7,
                   imaginary=False, tau=None, normalize=True):
    """Apply one star MPO and compress the affected MPS bonds."""
    part_dims = None
    l, r = star['l'], star['r']
    bc = star['center_block']
    cl = star['center_local']
    # move orthogonality centre to l (left of the affected span)
    mps.move_center(l)
    # local matrices for sigma = +1, -1 on every block in span
    Mplus = []
    Mminus = []
    # group neighbour couplings by block
    by_block = {}
    for q, bit, J in star['neighbors']:
        by_block.setdefault(q, []).append((bit, J))
    for k in range(l, r + 1):
        d = mps.A[k].shape[1]
        if k == bc:
            # centre spin projector (I + sigma Z_i)/2; Z_i is X_bit in X basis
            Mp = projector_gate(d, cl, +1)
            Mm = projector_gate(d, cl, -1)
        elif k in by_block:
            Mp = np.eye(d, dtype=np.complex64)
            Mm = np.eye(d, dtype=np.complex64)
            for bit, J in by_block[k]:
                if imaginary:
                    alpha = 2.0 * math.pi * B * J * tau
                    base = np.cosh(alpha) * np.eye(2, dtype=np.complex64) \
                           - np.sinh(alpha) * np.array([[0, 1], [1, 0]], dtype=np.complex64)
                    # exp(-sigma alpha X_bit) = cosh I - sigma sinh X
                    Gp = base
                    Gm = np.cosh(alpha) * np.eye(2, dtype=np.complex64) \
                         + np.sinh(alpha) * np.array([[0, 1], [1, 0]], dtype=np.complex64)
                else:
                    theta = 2.0 * math.pi * B * J * dt
                    # exp(-i sigma theta X_bit)
                    Gp = np.array([[math.cos(theta), -1j * math.sin(theta)],
                                   [-1j * math.sin(theta), math.cos(theta)]], dtype=np.complex64)
                    Gm = np.array([[math.cos(theta), 1j * math.sin(theta)],
                                   [1j * math.sin(theta), math.cos(theta)]], dtype=np.complex64)
                Mp = single_qubit_gate_matrix(d, bit, Gp) @ Mp
                Mm = single_qubit_gate_matrix(d, bit, Gm) @ Mm
        else:
            Mp = np.eye(d, dtype=np.complex64)
            Mm = np.eye(d, dtype=np.complex64)
        Mplus.append(Mp)
        Mminus.append(Mm)

    # Apply the MPO tensors to the MPS span
    for idx, k in enumerate(range(l, r + 1)):
        A = mps.A[k]
        Dl, d, Dr = A.shape
        Bp = apply_local_operator(A, Mplus[idx])
        Bm = apply_local_operator(A, Mminus[idx])
        if l == r:
            Anew = Bp + Bm
        elif k == l:
            # left virtual dim 1 -> right virtual dim 2 (sigma fastest)
            Anew = np.stack([Bp, Bm], axis=-1).reshape(Dl, d, Dr * 2)
        elif k == r:
            # left virtual dim 2 -> right virtual 1: left index (old, sigma)
            Anew = np.stack([Bp, Bm], axis=1).reshape(Dl * 2, d, Dr)
        else:
            Anew = np.zeros((Dl * 2, d, Dr * 2), dtype=np.complex64)
            Anew[0::2, :, 0::2] = Bp
            Anew[1::2, :, 1::2] = Bm
        mps.A[k] = Anew.astype(np.complex64)

    # Left-canonicalise l..r-1 by QR
    for k in range(l, r):
        A = mps.A[k]
        Dl, d, Dr = A.shape
        Q, R = np.linalg.qr(A.reshape(Dl * d, Dr))
        mps.A[k] = Q.reshape(Dl, d, Q.shape[1]).astype(np.complex64)
        mps.A[k + 1] = np.tensordot(R, mps.A[k + 1], axes=(1, 0)).astype(np.complex64)

    # Right-to-left SVD compression, truncating to chi and discarded weight limit
    for k in range(r, l - 1, -1):
        A = mps.A[k]
        Dl, d, Dr = A.shape
        M = A.reshape(Dl, d * Dr)
        U, s, Vh = np.linalg.svd(M, full_matrices=False)
        total = float(np.sum(s * s))
        if total <= 0:
            kk = 1
        else:
            tail = np.cumsum((s * s)[::-1])[::-1]
            # smallest keep such that tail from keep onward <= tol*total
            keep_tol = len(s)
            for j in range(1, len(s) + 1):
                if float(np.sum(s[j:] ** 2)) <= trunc_tol * total:
                    keep_tol = j
                    break
            kk = max(1, min(chi, keep_tol))
        U = U[:, :kk]
        s = s[:kk]
        Vh = Vh[:kk, :]
        mps.A[k] = Vh.reshape(kk, d, Dr).astype(np.complex64)
        X = (U * s[None, :]).astype(np.complex64)
        if k > 0:
            mps.A[k - 1] = np.tensordot(mps.A[k - 1], X, axes=(2, 0)).astype(np.complex64)
    if l > 0:
        mps.c = l - 1
    else:
        mps.c = 0
    if normalize:
        if mps.c == 0 and l == 0:
            # ensure normalised right-canonical chain: A[0] row norm should be 1
            # (the dropped scalar from the k=0 SVD is harmless)
            nrm = np.linalg.norm(mps.A[0])
            if nrm > 0:
                mps.A[0] = mps.A[0] / nrm
        else:
            mps.norm_center()


# ---------------------------------------------------------------------------
# Real- and imaginary-time MPS evolution
# ---------------------------------------------------------------------------

class MPSCCS:
    def __init__(self, partition, lattice, chi=128, trunc_tol=1e-7,
                 optimize_order=True, order_fixed=False, verbose=False,
                 order_seed=0):
        self.part = partition
        self.lat = lattice
        self.chi = int(chi)
        self.trunc_tol = float(trunc_tol)
        self.verbose = verbose
        if optimize_order and partition.name != "dimer":
            self.part = optimize_block_order(partition, lattice, fixed=order_fixed,
                                             rng_seed=order_seed)
        self.stars = assign_stars(self.part, lattice, rng_seed=order_seed)
        # Categorise edges
        self.intra = [[] for _ in range(self.part.L)]
        for a, b, J in lattice.edges:
            a = int(a); b = int(b)
            ka, kb = self.part.block_of[a], self.part.block_of[b]
            if ka == kb:
                self.intra[ka].append((self.part.local_of[a], self.part.local_of[b], float(J)))

    def _local_ops_field(self, gamma, dt_half, imaginary=False, tau=None):
        ops = []
        for k, blk in enumerate(self.part.blocks):
            d = self.part.dims[k]
            ph = block_field_phase(len(blk), gamma, dt_half, imaginary=imaginary, tau=tau)
            if imaginary:
                U = np.diag(ph.astype(np.complex64))
            else:
                U = np.diag(ph)
            ops.append(U.astype(np.complex64))
        return ops

    def _local_ops_intra(self, B, dt, imaginary=False, tau=None):
        ops = []
        for k in range(self.part.L):
            ops.append(block_intra_unitary(len(self.part.blocks[k]), self.intra[k],
                                           B, dt, imaginary=imaginary, tau=tau))
        return ops

    def initial_state(self, gamma0, beta0, steps=60, tau=0.005, order="reverse"):
        mps = MPS.product_plus_x(self.part.dims)
        for step in range(steps):
            # half field
            ops = self._local_ops_field(gamma0, 0.0, imaginary=True, tau=tau)
            apply_all_local_ops(mps, ops)
            # intra-block Ising
            ops = self._local_ops_intra(beta0, 0.0, imaginary=True, tau=tau)
            apply_all_local_ops(mps, ops)
            mps.canonicalize(0)
            mps.norm_center()
            # inter-block stars in alternating order
            stars = self.stars[::-1] if (step % 2 == 0 and order == "reverse") or \
                    (step % 2 == 1 and order == "forward") else self.stars
            if order == "reverse":
                stars = self.stars[::-1] if (step % 2 == 0) else self.stars
            elif order == "forward":
                stars = self.stars if (step % 2 == 0) else self.stars[::-1]
            for star in stars:
                mps_apply_star(mps, star, beta0, 0.0, self.chi, self.trunc_tol,
                               imaginary=True, tau=tau, normalize=True)
            # second half field
            ops = self._local_ops_field(gamma0, 0.0, imaginary=True, tau=tau)
            apply_all_local_ops(mps, ops)
            mps.canonicalize(0)
            mps.norm_center()
        return mps

    def time_steps(self, ta):
        """Time grid of the paper, with every step multiplied by ``self.dt_scale`` (default 1)."""
        f = getattr(self, "dt_scale", 1.0)
        if ta == 2 or ta == 7:
            dt = 0.005 * f
            n = int(round(ta / dt))
            return [(k * dt, (k + 1) * dt, dt) for k in range(n)]
        if ta == 20:
            # variable grid for the 20 ns runs
            intervals = []
            t = 0.0
            for end, dt in [(9.0, 0.025 * f), (11.0, 0.05 * f), (20.0, 0.1 * f)]:
                n = int(round((end - t) / dt))
                for k in range(n):
                    intervals.append((t + k * dt, t + (k + 1) * dt, dt))
                t = end
            return intervals
        raise ValueError(ta)

    def evolve(self, ta, sched, dt_override=None, imag_steps=60, tau=0.005,
               imag_order="reverse", start_from_imag=True, seed_state=None,
               reverse_first=True):
        gamma0, beta0 = gamma_beta(0.0, sched)
        if seed_state is not None:
            mps = seed_state.copy()
        elif start_from_imag:
            t0 = time.time()
            mps = self.initial_state(gamma0, beta0, steps=imag_steps, tau=tau,
                                     order=imag_order)
            if self.verbose:
                print(f"  imaginary init {imag_steps}x{tau} ns: {time.time()-t0:.1f}s", flush=True)
        else:
            mps = MPS.product_plus_x(self.part.dims)
        if dt_override is not None:
            # constant step override
            n = int(round(ta / dt_override))
            intervals = [(k * dt_override, (k + 1) * dt_override, dt_override)
                         for k in range(n)]
        else:
            intervals = self.time_steps(ta)
        t0 = time.time()
        count = 0
        for idx, (tstart, tend, dt) in enumerate(intervals):
            tmid = 0.5 * (tstart + tend)
            gamma, beta = gamma_beta(tmid / ta, sched)
            if gamma == 0.0:
                break
            # half field
            ops = self._local_ops_field(gamma, dt)
            apply_all_local_ops(mps, ops)
            # intra-block Ising full step
            ops = self._local_ops_intra(beta, dt)
            apply_all_local_ops(mps, ops)
            # inter-block stars: reverse/forward alternating starting reverse
            rev = (idx % 2 == 0) if reverse_first else (idx % 2 == 1)
            stars = self.stars[::-1] if rev else self.stars
            for star in stars:
                mps_apply_star(mps, star, beta, dt, self.chi, self.trunc_tol,
                               normalize=True)
            # second half field
            ops = self._local_ops_field(gamma, dt)
            apply_all_local_ops(mps, ops)
            count += 1
            if self.verbose and (idx + 1) % 25 == 0:
                print(f"  step {idx+1}/{len(intervals)} t={tend:.3f} "
                      f"({time.time()-t0:.1f}s) chi={max(a.shape[0] for a in mps.A)}",
                      flush=True)
        if self.verbose:
            print(f"  real evolution {count} nonzero intervals: {time.time()-t0:.1f}s", flush=True)
        return mps

    # -- correlations ------------------------------------------------------
    def correlations(self, mps, use_double=True):
        dtype = np.complex128 if use_double else np.complex64
        A = [a.astype(dtype) for a in mps.A]
        L = self.part.L
        dims = self.part.dims
        # environments: L[k] on bond before block k, R[k] on bond before block k
        Lenv = [None] * (L + 1)
        Renv = [None] * (L + 1)
        Lenv[0] = np.ones((1, 1), dtype=dtype)
        for k in range(L):
            Lenv[k + 1] = self._propagate_id(Lenv[k], A[k])
        Renv[L] = np.ones((1, 1), dtype=dtype)
        for k in range(L - 1, -1, -1):
            Renv[k] = self._propagate_id_right(Renv[k + 1], A[k])

        N = self.part.n_spins()
        C = np.eye(N, dtype=np.float64)
        # precompute local flip operators
        flips = []
        for k, blk in enumerate(self.part.blocks):
            d = dims[k]
            fs = []
            for p in range(len(blk)):
                fs.append(spin_flip_matrix(d, p).astype(dtype))
            flips.append(fs)

        for a in range(L):
            blk_a = self.part.blocks[a]
            # same-block pairs
            for p in range(len(blk_a)):
                for q in range(p + 1, len(blk_a)):
                    O = flips[a][p] @ flips[a][q]
                    val = self._local_expect(Lenv[a], A[a], O, Renv[a + 1])
                    sa, sb = blk_a[p], blk_a[q]
                    C[sa, sb] = C[sb, sa] = float(np.real(val))
            # cross-block pairs: propagate each operator from block a
            for p in range(len(blk_a)):
                M = self._apply_local_left(Lenv[a], A[a], flips[a][p])
                for b in range(a + 1, L):
                    blk_b = self.part.blocks[b]
                    for q in range(len(blk_b)):
                        Nmat = self._propagate_operator(M, A[b], flips[b][q])
                        val = np.sum(Nmat * Renv[b + 1])
                        sa, sb = blk_a[p], blk_b[q]
                        C[sa, sb] = C[sb, sa] = float(np.real(val))
                    if b < L - 1:
                        M = self._propagate_id(M, A[b])
        # enforce exact unit diagonal
        np.fill_diagonal(C, 1.0)
        return C

    @staticmethod
    def _propagate_id(Mleft, A):
        # Mleft on bond before block; A shape (Dl,d,Dr)
        d = A.shape[1]
        Dr = A.shape[2]
        out = np.zeros((Dr, Dr), dtype=A.dtype)
        for s in range(d):
            As = A[:, s, :]
            out += As.T @ Mleft @ As.conj()
        return out

    @staticmethod
    def _propagate_id_right(Rnext, A):
        d = A.shape[1]
        Dl = A.shape[0]
        out = np.zeros((Dl, Dl), dtype=A.dtype)
        for s in range(d):
            As = A[:, s, :]
            out += As @ Rnext @ As.conj().T
        return out

    @staticmethod
    def _apply_local_left(Lleft, A, O):
        # insert O on ket at block A, return matrix on bond after A
        d = A.shape[1]
        Dr = A.shape[2]
        Aop = np.einsum('oi,lir->lor', O, A, optimize=True)
        out = np.zeros((Dr, Dr), dtype=A.dtype)
        for s in range(d):
            # sum_s Aop_s^T @ L @ A_s*
            out += Aop[:, s, :].T @ Lleft @ A[:, s, :].conj()
        return out

    @staticmethod
    def _propagate_operator(Mleft, A, O):
        d = A.shape[1]
        Dr = A.shape[2]
        Aop = np.einsum('oi,lir->lor', O, A, optimize=True)
        out = np.zeros((Dr, Dr), dtype=A.dtype)
        for s in range(d):
            out += Aop[:, s, :].T @ Mleft @ A[:, s, :].conj()
        return out

    def _local_expect(self, Lleft, A, O, Rnext):
        M = self._apply_local_left(Lleft, A, O)
        return np.sum(M * Rnext)


# ---------------------------------------------------------------------------
# Convenience driver
# ---------------------------------------------------------------------------

def run_mps_ccs(bench, seed=0, ta=20, chi=128, trunc_tol=1e-7,
                imag_steps=60, tau=0.005, verbose=True, partition=None,
                optimize_order=True, fixed_order=False, start_from_imag=True,
                seed_state=None, return_mps=False, order_seed=0):
    lat = load_lattice(bench, seed)
    sched = load_schedule(str(DATA / "ADV1.csv"))
    if partition is None:
        partition = build_partition(bench, seed=seed)
    sim = MPSCCS(partition, lat, chi=chi, trunc_tol=trunc_tol,
                 optimize_order=optimize_order, order_fixed=fixed_order,
                 verbose=verbose, order_seed=order_seed)
    mps = sim.evolve(ta, sched, imag_steps=imag_steps, tau=tau,
                     start_from_imag=start_from_imag, seed_state=seed_state)
    C = sim.correlations(mps, use_double=True)
    if return_mps:
        return C, mps, sim
    return C
