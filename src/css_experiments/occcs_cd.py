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
from collections.abc import Iterable, Sequence

import numpy as np
import torch

from .cd import CDTerms, ising_operators, schedule_with_derivatives
from .core import Edges, Schedule, prepare_initial_state_x, state_x_to_z
from .cuda_engine import fwht_torch, walsh_correlations_torch
from .lattices import Lattice, Region, core_problem, weighted_regions
from .occcs import LocalResult


def _localise(mask: np.ndarray, labels: Sequence[int]) -> np.ndarray:
    """Map lattice bit masks onto the local bit order of a core with these labels."""
    out = np.zeros_like(mask)
    for k, lab in enumerate(labels):
        out |= ((mask >> np.uint64(lab)) & np.uint64(1)) << np.uint64(k)
    return out


class CoreDriver:
    """Global CD schedule shared by every core: string list and weights per time step."""

    def __init__(
        self,
        lattice: Lattice,
        cd: CDTerms | None,
        ta: float,
        dt: float,
        sched: Schedule,
        cd_scale: float = 1.0,
        weight_stride: int = 1,
    ) -> None:
        """Tabulate every string of the driven Hamiltonian and its weight at each midpoint.

        CD weights are evaluated on every ``weight_stride``-th step and linearly
        interpolated in between, which saves time for the per-string coefficients.
        """
        self.n = lattice.n
        Xb, Zb = ising_operators(lattice.n, lattice.edges)
        comps = [Xb, Zb] + ([P for _, _, P in cd.gauge_components()] if cd is not None else [])
        self.x = np.concatenate([P.x for P in comps])
        self.z = np.concatenate([P.z for P in comps])
        self.c = np.concatenate([P.c for P in comps])
        self.comp = np.concatenate([np.full(P.nterms, k) for k, P in enumerate(comps)])
        self.support = self.x | self.z
        sfun = schedule_with_derivatives(sched)
        self.nsteps = round(ta / dt)
        self.dt = dt
        W = np.zeros((self.nsteps, len(comps)))
        mid = (np.arange(self.nsteps) + 0.5) * dt / ta
        for k in range(self.nsteps):
            W[k, :2] = sfun(mid[k])[:2]
        if cd is not None and cd_scale:
            ks = sorted(set(range(0, self.nsteps, weight_stride)) | {self.nsteps - 1})
            Wc = np.array(
                [cd_scale * cd.gauge_weights(*sfun(mid[k]), 1.0 / ta, s=mid[k]) for k in ks]
            )
            for c in range(Wc.shape[1]):
                W[:, 2 + c] = np.interp(np.arange(self.nsteps), ks, Wc[:, c])
        self.W = W
        self.g0, self.b0 = sfun(0.0)[:2]

    def core_terms(
        self, labels: Sequence[int]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Strings inside the core, in local bit order: ``(x, z, c, component)``."""
        core_mask = np.uint64(0)
        for lab in labels:
            core_mask |= np.uint64(1) << np.uint64(lab)
        inside = (self.support & ~core_mask) == 0
        return (
            _localise(self.x[inside], labels),
            _localise(self.z[inside], labels),
            self.c[inside],
            self.comp[inside],
        )


def _taylor_step(
    psi: torch.Tensor, D: torch.Tensor, perm: torch.Tensor, dt: float, norm: float, tol: float
) -> torch.Tensor:
    """``psi <- exp(-2 pi i dt H) psi`` for a batch, with ``H`` given by X groups and diagonals.

    The step is split so that ``2 pi h ||H||_1`` stays below one; ``norm`` is that
    1-norm bound for the worst core of the batch.
    """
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
    return psi


def evolve_cores_cd_batch(
    driver: CoreDriver,
    cores: Sequence[tuple[list[int], Edges]],
    device: str = "cuda",
    tol: float = 1e-10,
    max_bytes: float = 1.5e9,
) -> list[np.ndarray]:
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
        gx, ginv = np.unique(x, return_inverse=True)  # group strings by X mask
        prep.append((gx, ginv, z, c, comp, edges))
    Gmax = max(p[0].size for p in prep)
    chunk = max(1, int(max_bytes // (Gmax * N * (16 + 8 + 16))))
    W = torch.as_tensor(driver.W, dtype=torch.float64, device=dev)
    out: list[np.ndarray] = []
    for c0 in range(0, len(prep), chunk):
        part = prep[c0 : c0 + chunk]
        B = len(part)
        perm = np.zeros((B, Gmax, N), dtype=np.int64)
        perm[:] = np.arange(N)[None, None, :]
        psi0 = np.zeros((B, N), dtype=np.complex128)
        for b, (gx, _, _, _, _, edges) in enumerate(part):
            perm[b, : gx.size] = (np.arange(N, dtype=np.uint64)[None, :] ^ gx[:, None]).astype(
                np.int64
            )
            # ground state of the core at s = 0 (X basis fixed point, as in core.py)
            psi0[b] = state_x_to_z(prepare_initial_state_x(q, edges, driver.g0, driver.b0))

        rows = torch.as_tensor(np.concatenate([p[1] for p in part]), device=dev)
        cols = torch.as_tensor(np.concatenate([p[2].astype(np.int64) for p in part]), device=dev)
        coef = torch.as_tensor(
            np.concatenate([p[3] for p in part]), dtype=torch.complex128, device=dev
        )
        compi = torch.as_tensor(np.concatenate([p[4] for p in part]), device=dev)
        bidx = torch.as_tensor(
            np.concatenate([np.full(p[2].size, b) for b, p in enumerate(part)]), device=dev
        )
        perm_t = torch.as_tensor(perm, device=dev)
        psi = torch.as_tensor(psi0, device=dev)
        for k in range(driver.nsteps):
            if float(W[k, 0]) == 0.0:
                break
            w = W[k][compi] * coef  # weight of every string
            Zc = torch.zeros((B, Gmax, N), dtype=torch.complex128, device=dev)
            Zc.index_put_((bidx, rows, cols), w, accumulate=True)
            D = fwht_torch(Zc.view(B * Gmax, N)).view(B, Gmax, N)  # diagonals per X group
            norm = torch.zeros(B, dtype=torch.float64, device=dev).index_add_(0, bidx, w.abs())
            psi = _taylor_step(psi, D, perm_t, driver.dt, float(norm.max()), tol)
        out.extend(walsh_correlations_torch((psi.abs() ** 2).real.to(torch.float64), q))
    return out


def compute_local_matrices_cd(
    lattice: Lattice,
    regions: Iterable[Region],
    ta: float,
    dt: float,
    sched: Schedule,
    cd: CDTerms | None = None,
    device: str = "cuda",
    verbose: bool = False,
    cd_scale: float = 1.0,
    weight_stride: int = 1,
) -> list[LocalResult]:
    """OC-CCS local matrices for a (possibly CD-assisted) anneal, isolated bath."""
    driver = CoreDriver(lattice, cd, ta, dt, sched, cd_scale=cd_scale, weight_stride=weight_stride)
    by_size: dict[int, list[tuple[Region, float]]] = {}
    for region, wr in weighted_regions(regions):
        by_size.setdefault(len(region), []).append((region, wr))
    results: list[LocalResult] = []
    t0 = time.time()
    for size in sorted(by_size, reverse=True):
        group = by_size[size]
        cores = [core_problem(lattice, region)[:2] for region, _ in group]
        Cs = evolve_cores_cd_batch(driver, cores, device=device)
        results += [
            (labels, C, wr) for (labels, _), C, (_, wr) in zip(cores, Cs, group, strict=True)
        ]
        if verbose:
            print(f"  {len(group)} cores of {size} spins done, {time.time() - t0:.0f}s", flush=True)
    return results


def cylinder_ground_energy(lattice: Lattice, width: int = 8) -> float:
    """Exact classical ground-state energy of a cylinder by min-sum over rings.

    Spins are labelled x * width + y with y periodic, so each ring has 2^width states.
    """
    rings = lattice.n // width
    S = 1 - 2 * ((np.arange(1 << width)[:, None] >> np.arange(width)[None, :]) & 1)
    intra = np.zeros((rings, 1 << width))
    inter = np.zeros((rings - 1, 1 << width, 1 << width))
    for a, b, J in lattice.edges:
        ra, rb = a // width, b // width
        ya, yb = a % width, b % width
        if ra == rb:
            intra[ra] += J * S[:, ya] * S[:, yb]
        else:
            y1, y2 = (ya, yb) if ra < rb else (yb, ya)
            inter[min(ra, rb)] += J * np.outer(S[:, y1], S[:, y2])
    best = intra[0].copy()
    for r in range(1, rings):
        best = (best[:, None] + inter[r - 1]).min(axis=0) + intra[r]
    return float(best.min())
