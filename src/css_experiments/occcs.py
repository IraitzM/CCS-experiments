"""Overlapping-core CCS (OC-CCS) driver."""
from __future__ import annotations
import os
import time
import numpy as np
from .lattices import Lattice, get_regions, region_weights
from .core import evolve_core_isolated, load_schedule, gamma_beta

_G = {}


def _worker_init(lattice: Lattice, ta: float, dt: float, sched, bath: str,
                 q: int):
    _G["lattice"] = lattice
    _G["ta"] = ta
    _G["dt"] = dt
    _G["sched"] = sched
    _G["bath"] = bath
    _G["q"] = q
    _G["nb"] = lattice.neighbours()


def _sub_edges(lattice: Lattice, region, label_to_local):
    sub = []
    for a, b, J in lattice.edges:
        if a in region and b in region:
            sub.append((label_to_local[a], label_to_local[b], J))
    return sub


def _worker_task(region):
    lattice = _G["lattice"]
    labels = sorted(region)
    l2i = {v: k for k, v in enumerate(labels)}
    edges = _sub_edges(lattice, region, l2i)
    sched = _G["sched"]
    gamma0, beta0 = gamma_beta(0.0, sched)
    if _G["bath"] == "isolated":
        C = evolve_core_isolated(len(labels), edges, gamma0, beta0,
                                 _G["ta"], _G["dt"], sched)
        return labels, C
    else:
        from .core_conditional import evolve_core_conditional_cpu
        # identify boundary spins and their couplings to core spins
        nb = _G["nb"]
        boundary = {}
        for v in labels:
            li = l2i[v]
            for b, J in nb[v].items():
                if b not in region:
                    boundary.setdefault(b, []).append((li, float(J)))
        C = evolve_core_conditional_cpu(len(labels), edges, list(boundary.values()),
                                        gamma0, beta0, _G["ta"], _G["dt"], sched)
        return labels, C


def reconstruct(C_local_list, weights, n: int, method: str,
                tol_pd: float = 1e-10):
    """Combine local correlation matrices with inclusion-exclusion weights."""
    if method == "linear":
        C = np.zeros((n, n))
        for (labels, CR), w in zip(C_local_list, weights):
            idx = np.array(labels)
            C[np.ix_(idx, idx)] += w * CR
        return C, True
    if method == "inverse":
        K = np.zeros((n, n))
        for (labels, CR), w in zip(C_local_list, weights):
            ev = np.linalg.eigvalsh(CR)
            if ev.min() <= tol_pd:
                return None, False
            idx = np.array(labels)
            K[np.ix_(idx, idx)] += w * np.linalg.inv(CR)
        ev = np.linalg.eigvalsh(K)
        if ev.min() <= tol_pd:
            return None, False
        M = np.linalg.inv(K)
        d = np.sqrt(np.diag(M))
        return M / np.outer(d, d), True
    if method == "log":
        L = np.zeros((n, n))
        for (labels, CR), w in zip(C_local_list, weights):
            ev, V = np.linalg.eigh(CR)
            if ev.min() <= tol_pd:
                return None, False
            logC = (V * np.log(ev)) @ V.T
            idx = np.array(labels)
            L[np.ix_(idx, idx)] += w * logC
        ev, V = np.linalg.eigh(L)
        F = (V * np.exp(ev)) @ V.T
        d = np.sqrt(np.diag(F))
        return F / np.outer(d, d), True
    raise ValueError(method)


def compute_local_matrices(lattice: Lattice, ta: float, dt: float, sched,
                           bath: str, q: int, n_workers: int = None,
                           verbose: bool = False):
    regions = get_regions(lattice.name, q)
    w = region_weights(regions)
    tasks = [(r, w[r]) for r in regions if abs(w[r]) > 1e-12]
    # larger regions first for better load balancing
    tasks.sort(key=lambda x: -len(x[0]))
    results = []
    t0 = time.time()
    if n_workers is None:
        n_workers = min(os.cpu_count() or 1, 16)
    if n_workers <= 1:
        _worker_init(lattice, ta, dt, sched, bath, q)
        for r, wr in tasks:
            labels, C = _worker_task(r)
            results.append((labels, C, wr))
    else:
        import multiprocessing as mp
        ctx = mp.get_context("fork")
        with ctx.Pool(n_workers, initializer=_worker_init,
                      initargs=(lattice, ta, dt, sched, bath, q)) as pool:
            for i, (labels, C) in enumerate(pool.imap(_worker_task,
                    [r for r, _ in tasks], chunksize=1)):
                results.append((labels, C, tasks[i][1]))
                if verbose and (i + 1) % 50 == 0:
                    print(f"  {i+1}/{len(tasks)} cores  {time.time()-t0:.1f}s",
                          flush=True)
    if verbose:
        print(f"  simulated {len(tasks)} cores in {time.time()-t0:.1f}s")
    return results




def _prepare_core(lattice: Lattice, region, nb, bath: str):
    labels = sorted(region)
    l2i = {v: k for k, v in enumerate(labels)}
    edges = []
    for a, b, J in lattice.edges:
        if a in region and b in region:
            edges.append((l2i[a], l2i[b], J))
    if bath == "isolated":
        boundaries = []
    else:
        bdict = {}
        for v in labels:
            for u, J in nb[v].items():
                if u not in region:
                    bdict.setdefault(u, []).append((l2i[v], float(J)))
        boundaries = list(bdict.values())
    return labels, edges, boundaries


def compute_local_matrices_gpu(lattice: Lattice, ta: float, dt: float, sched,
                               bath: str, q: int, verbose: bool = False,
                               precision: str = "float32", mixed_threshold: int = None):
    """Run all coherent-core evolutions sequentially on the GPU.

    With ``mixed_threshold`` set, cores smaller than it run in float64 and the rest in
    float32. The paper does the same, with small cores on the CPU in double precision
    and cores of at least 15 (7 ns) or 18 (20 ns) spins on the GPU in single precision.
    """
    from .cuda_engine import evolve_core_gpu
    from .core import gamma_beta
    from .core_conditional import evolve_core_conditional_cpu
    regions = get_regions(lattice.name, q)
    w = region_weights(regions)
    tasks = [(r, w[r]) for r in regions if abs(w[r]) > 1e-12]
    tasks.sort(key=lambda x: (-len(x[0]), sorted(x[0])))
    nb = lattice.neighbours()
    gamma0, beta0 = gamma_beta(0.0, sched)
    results = []
    t0 = time.time()
    for i, (region, wr) in enumerate(tasks):
        labels, edges, boundaries = _prepare_core(lattice, region, nb, bath)
        prec = precision
        if mixed_threshold is not None:
            prec = "float64" if len(labels) < mixed_threshold else "float32"
        C = evolve_core_gpu(len(labels), edges, boundaries, gamma0, beta0,
                            ta, dt, sched, precision=prec)
        results.append((labels, C, wr))
        if verbose and (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(tasks)} cores  {time.time()-t0:.1f}s", flush=True)
    if verbose:
        print(f"  simulated {len(tasks)} cores in {time.time()-t0:.1f}s", flush=True)
    return results


def analyze(lattice: Lattice, results, methods=("linear", "inverse", "log")):
    C_local = [(labels, C) for labels, C, _ in results]
    weights = [w for _, _, w in results]
    out = {}
    for m in methods:
        C, ok = reconstruct(C_local, weights, lattice.n, m)
        out[m] = (C, ok)
    return out


def pair_vector(C, iu=None):
    if iu is None:
        iu = np.triu_indices(C.shape[0], 1)
    return C[iu]


def relative_error(C_pred, C_ref):
    """Relative correlation error for a matrix or upper-triangular vector."""
    if C_pred.ndim == 2:
        iu = np.triu_indices(C_pred.shape[0], 1)
        a = C_pred[iu]
    else:
        a = np.asarray(C_pred).ravel()
    if C_ref.ndim == 2:
        iu = np.triu_indices(C_ref.shape[0], 1)
        b = C_ref[iu]
    else:
        b = np.asarray(C_ref).ravel()
    return float(np.sqrt(np.sum((a - b) ** 2) / np.sum(b ** 2)))
