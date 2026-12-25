"""OC-CCS for counterdiabatic (CD) anneals: cores evolved with arbitrary Pauli strings.

The full-lattice driven Hamiltonian is

    H_CD(t) = g(s) Xbar + b(s) Zbar + sum_c w_c(t) A_c,

with ``A_c`` the gauge components of a ``NestedCD`` or ``LocalCD`` object built on the
whole lattice. Each coherent core keeps the strings that lie entirely inside it and
drops the rest, which is what the isolated bath already does for Ising couplings that
cross the core boundary. The local correlation matrices are then glued with the usual
inclusion-exclusion weights (``occcs.reconstruct``).

Core evolution runs on the GPU in the Z basis. Strings are grouped by their X mask.
Within a group, ``sum_z c_z Z^z`` is diagonal and equal to the Walsh-Hadamard transform
of the coefficients placed at positions ``z``, so one batched transform per time step
rebuilds every diagonal. A step applies ``exp(-2 pi i dt H)`` by Taylor series.
"""
from __future__ import annotations
import time
import numpy as np
import torch

from .cd import PauliSum, ising_operators, schedule_with_derivatives
from .core import prepare_initial_state_x, state_x_to_z


def _fwht_rows(a: torch.Tensor) -> torch.Tensor:
    """Unnormalised Walsh-Hadamard transform along the last axis of a (G, N) tensor."""
    G, N = a.shape
    h = 1
    while h < N:
        v = a.view(G, -1, 2, h)
        a = torch.stack((v[:, :, 0] + v[:, :, 1], v[:, :, 0] - v[:, :, 1]), dim=2).reshape(G, N)
        h *= 2
    return a


def _localise(mask: np.ndarray, labels) -> np.ndarray:
    out = np.zeros_like(mask)
    for k, lab in enumerate(labels):
        out |= ((mask >> np.uint64(lab)) & np.uint64(1)) << np.uint64(k)
    return out


class CoreDriver:
    """Global CD schedule shared by every core: string list and weights per time step."""

    def __init__(self, lattice, cd, ta, dt, sched, cd_scale=1.0, weight_stride=1):
        self.n = lattice.n
        Xb, Zb = ising_operators(lattice.n, lattice.edges)
        comps = [Xb, Zb] + ([P for _, _, P in cd.gauge_components()] if cd is not None else [])
        self.x = np.concatenate([P.x for P in comps])
        self.z = np.concatenate([P.z for P in comps])
        self.c = np.concatenate([P.c for P in comps])
        self.comp = np.concatenate([np.full(P.nterms, k) for k, P in enumerate(comps)])
        self.support = self.x | self.z
        sfun = schedule_with_derivatives(sched)
        self.nsteps = int(round(ta / dt))
        self.dt = dt
        W = np.zeros((self.nsteps, len(comps)))
        mid = (np.arange(self.nsteps) + 0.5) * dt / ta
        for k in range(self.nsteps):
            g, b, dg, db = sfun(mid[k])
            W[k, 0], W[k, 1] = g, b
        if cd is not None and cd_scale:
            # CD weights on every ``weight_stride``-th step, linearly interpolated between
            ks = sorted(set(range(0, self.nsteps, weight_stride)) | {self.nsteps - 1})
            Wc = np.array([cd_scale * cd.gauge_weights(*sfun(mid[k]), 1.0 / ta, s=mid[k]) for k in ks])
            for c in range(Wc.shape[1]):
                W[:, 2 + c] = np.interp(np.arange(self.nsteps), ks, Wc[:, c])
        self.W = W
        self.g0, self.b0 = sfun(0.0)[:2]

    def core_terms(self, labels):
        """Strings inside the core, in local bit order."""
        core_mask = np.uint64(0)
        for lab in labels:
            core_mask |= np.uint64(1) << np.uint64(lab)
        inside = (self.support & ~core_mask) == 0
        return (_localise(self.x[inside], labels), _localise(self.z[inside], labels),
                self.c[inside], self.comp[inside])


def evolve_core_cd(driver: CoreDriver, labels, edges_local, device="cuda", tol=1e-10):
    """Evolve one core under the CD-driven Hamiltonian; return its correlation matrix."""
    q = len(labels)
    N = 1 << q
    dev = torch.device(device)
    x, z, c, comp = driver.core_terms(labels)
    gx, ginv = np.unique(x, return_inverse=True)            # group strings by X mask
    G = gx.size
    perm = torch.as_tensor((np.arange(N, dtype=np.uint64)[None, :] ^ gx[:, None]).astype(np.int64),
                           device=dev)
    rows = torch.as_tensor(ginv, device=dev)
    cols = torch.as_tensor(z.astype(np.int64), device=dev)
    coef = torch.as_tensor(c, dtype=torch.complex128, device=dev)
    compi = torch.as_tensor(comp, device=dev)
    W = torch.as_tensor(driver.W, dtype=torch.float64, device=dev)

    # ground state of the core at s = 0 (X basis fixed point, as in core.py)
    psi0 = state_x_to_z(prepare_initial_state_x(q, edges_local, driver.g0, driver.b0))
    psi = torch.as_tensor(psi0, dtype=torch.complex128, device=dev)
    dt = driver.dt
    for k in range(driver.nsteps):
        w = W[k][compi] * coef                                   # weight of every string
        if float(W[k, 0]) == 0.0:
            break
        Zc = torch.zeros((G, N), dtype=torch.complex128, device=dev)
        Zc.index_put_((rows, cols), w, accumulate=True)
        D = _fwht_rows(Zc)                                       # diagonals per X group
        norm = float(w.abs().sum())
        nsub = max(1, int(np.ceil(2 * np.pi * dt * norm)))
        h = dt / nsub
        for _ in range(nsub):
            out = psi.clone()
            v = psi
            for j in range(1, 40):
                Hv = torch.gather(D * v[None, :], 1, perm).sum(0)
                v = (-2j * np.pi * h / j) * Hv
                out = out + v
                if float(v.abs().max()) < tol:
                    break
            psi = out
    p = (psi.abs() ** 2).real
    Wp = _fwht_rows(p[None, :].to(torch.float64))[0]
    C = np.eye(q)
    ii, jj = np.triu_indices(q, 1)
    idx = torch.as_tensor((1 << ii) | (1 << jj), device=dev)
    vals = (Wp[idx] / Wp[0]).cpu().numpy()
    C[ii, jj] = vals
    C[jj, ii] = vals
    return C


def evolve_cores_cd_batch(driver: CoreDriver, cores, device="cuda", tol=1e-10,
                          max_bytes=1.5e9):
    """Evolve many cores of the same size together. ``cores`` is a list of (labels, edges).

    Every core gets its own strings, padded to the largest group count in the batch,
    so one Taylor step advances the whole batch. Returns the correlation matrices.
    """
    q = len(cores[0][0])
    N = 1 << q
    dev = torch.device(device)
    prep = []
    for labels, edges in cores:
        x, z, c, comp = driver.core_terms(labels)
        gx, ginv = np.unique(x, return_inverse=True)
        prep.append((gx, ginv, z, c, comp, edges))
    Gmax = max(p[0].size for p in prep)
    per_core = Gmax * N * (16 + 8 + 16)
    chunk = max(1, int(max_bytes // per_core))
    out = []
    for c0 in range(0, len(prep), chunk):
        part = prep[c0:c0 + chunk]
        B = len(part)
        perm = np.zeros((B, Gmax, N), dtype=np.int64)
        perm[:] = np.arange(N)[None, None, :]
        rows, cols, coefs, comps, bidx = [], [], [], [], []
        psi0 = np.zeros((B, N), dtype=np.complex128)
        for b, (gx, ginv, z, c, comp, edges) in enumerate(part):
            perm[b, :gx.size] = (np.arange(N, dtype=np.uint64)[None, :] ^ gx[:, None]).astype(np.int64)
            rows.append(ginv); cols.append(z.astype(np.int64)); coefs.append(c)
            comps.append(comp); bidx.append(np.full(z.size, b))
            psi0[b] = state_x_to_z(prepare_initial_state_x(q, edges, driver.g0, driver.b0))
        perm = torch.as_tensor(perm, device=dev)
        rows = torch.as_tensor(np.concatenate(rows), device=dev)
        cols = torch.as_tensor(np.concatenate(cols), device=dev)
        bidx = torch.as_tensor(np.concatenate(bidx), device=dev)
        coef = torch.as_tensor(np.concatenate(coefs), dtype=torch.complex128, device=dev)
        compi = torch.as_tensor(np.concatenate(comps), device=dev)
        W = torch.as_tensor(driver.W, dtype=torch.float64, device=dev)
        psi = torch.as_tensor(psi0, device=dev)
        dt = driver.dt
        for k in range(driver.nsteps):
            if float(W[k, 0]) == 0.0:
                break
            w = W[k][compi] * coef
            Zc = torch.zeros((B, Gmax, N), dtype=torch.complex128, device=dev)
            Zc.index_put_((bidx, rows, cols), w, accumulate=True)
            D = _fwht_rows(Zc.view(B * Gmax, N)).view(B, Gmax, N)
            norm = float(torch.zeros(B, dtype=torch.float64, device=dev).index_add_(0, bidx, w.abs()).max())
            nsub = max(1, int(np.ceil(2 * np.pi * dt * norm)))
            h = dt / nsub
            for _ in range(nsub):
                acc = psi.clone()
                v = psi
                for j in range(1, 40):
                    Hv = torch.gather(D * v[:, None, :], 2, perm).sum(1)
                    v = (-2j * np.pi * h / j) * Hv
                    acc = acc + v
                    if float(v.abs().max()) < tol:
                        break
                psi = acc
        p = (psi.abs() ** 2).real.to(torch.float64)
        Wp = _fwht_rows(p)
        ii, jj = np.triu_indices(q, 1)
        idx = torch.as_tensor((1 << ii) | (1 << jj), device=dev)
        vals = (Wp[:, idx] / Wp[:, :1]).cpu().numpy()
        for b in range(B):
            C = np.eye(q)
            C[ii, jj] = vals[b]
            C[jj, ii] = vals[b]
            out.append(C)
    return out


def compute_local_matrices_cd(lattice, regions, ta, dt, sched, cd=None, device="cuda",
                              verbose=False, cd_scale=1.0, weight_stride=1):
    """OC-CCS local matrices for a (possibly CD-assisted) anneal, isolated bath."""
    from .lattices import region_weights
    driver = CoreDriver(lattice, cd, ta, dt, sched, cd_scale=cd_scale,
                        weight_stride=weight_stride)
    w = region_weights(regions)
    tasks = sorted(((r, w[r]) for r in regions if abs(w[r]) > 1e-12),
                   key=lambda t: (-len(t[0]), sorted(t[0])))
    results = []
    t0 = time.time()
    by_size = {}
    for region, wr in tasks:
        by_size.setdefault(len(region), []).append((region, wr))
    for size in sorted(by_size, reverse=True):
        group = by_size[size]
        cores = []
        for region, wr in group:
            labels = sorted(region)
            l2i = {v: k for k, v in enumerate(labels)}
            cores.append((labels, [(l2i[a], l2i[b], J) for a, b, J in lattice.edges
                                   if a in region and b in region]))
        Cs = evolve_cores_cd_batch(driver, cores, device=device)
        results += [(labels, C, wr) for (labels, _), C, (_, wr) in zip(cores, Cs, group)]
        if verbose:
            print(f"  {len(group)} cores of {size} spins done, {time.time()-t0:.0f}s", flush=True)
    return results


def cylinder_ground_energy(lattice, width=8):
    """Exact classical ground-state energy of a cylinder by min-sum over rings.

    Spins are labelled x * width + y with y periodic, so each ring has 2^width states.
    """
    n = lattice.n
    rings = n // width
    S = 1 - 2 * ((np.arange(1 << width)[:, None] >> np.arange(width)[None, :]) & 1)
    intra = np.zeros((rings, 1 << width))
    inter = np.zeros((rings - 1, 1 << width, 1 << width))
    for a, b, J in lattice.edges:
        ra, rb = int(a) // width, int(b) // width
        ya, yb = int(a) % width, int(b) % width
        if ra == rb:
            intra[ra] += J * S[:, ya] * S[:, yb]
        else:
            r, (y1, y2) = min(ra, rb), ((ya, yb) if ra < rb else (yb, ya))
            inter[r] += J * np.outer(S[:, y1], S[:, y2])
    best = intra[0].copy()
    for r in range(1, rings):
        best = (best[:, None] + inter[r - 1]).min(axis=0) + intra[r]
    return float(best.min())
