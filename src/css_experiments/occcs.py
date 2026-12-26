"""Overlapping-core CCS (OC-CCS) driver."""

from __future__ import annotations

import multiprocessing as mp
import time
from collections.abc import Callable, Iterable, Sequence

import numpy as np

from .core import Edges, Schedule, evolve_core_isolated, gamma_beta
from .core_conditional import evolve_core_conditional_cpu
from .lattices import Lattice, core_problem, get_regions, weighted_regions

LocalResult = tuple[list[int], np.ndarray, float]
CoreTask = tuple[int, Edges, list, float, float, float, float, Schedule, str, str, str]


def _evolve_core(task: CoreTask) -> np.ndarray:
    """Evolve one core on the chosen backend; a module-level function so pools can pickle it."""
    n, edges, boundaries, gamma0, beta0, ta, dt, sched, bath, backend, precision = task
    if backend == "gpu":
        from .cuda_engine import evolve_core_gpu

        return evolve_core_gpu(
            n, edges, boundaries, gamma0, beta0, ta, dt, sched, precision=precision
        )
    if bath == "isolated":
        return evolve_core_isolated(n, edges, gamma0, beta0, ta, dt, sched)
    return evolve_core_conditional_cpu(n, edges, boundaries, gamma0, beta0, ta, dt, sched)


def compute_local_matrices(
    lattice: Lattice,
    ta: float,
    dt: float,
    sched: Schedule,
    bath: str,
    q: int,
    backend: str = "gpu",
    precision: str = "float32",
    mixed_threshold: int | None = None,
    n_workers: int = 1,
    verbose: bool = False,
) -> list[LocalResult]:
    """Evolve every weighted coherent core; return ``(labels, C_local, weight)`` per core.

    The GPU backend runs the cores one after another in ``precision``. With
    ``mixed_threshold`` set, cores smaller than it run in float64 and the rest in
    float32. The paper does the same, with small cores on the CPU in double precision
    and cores of at least 15 (7 ns) or 18 (20 ns) spins on the GPU in single precision.
    The CPU backend ignores the precision options, runs in float64 and can use
    ``n_workers`` processes.
    """
    tasks = weighted_regions(get_regions(lattice.name, q))
    nb = None if bath == "isolated" else lattice.neighbours()
    gamma0, beta0 = gamma_beta(0.0, sched)
    jobs, labels_of = [], []
    for region, _ in tasks:
        labels, edges, boundaries = core_problem(lattice, region, nb)
        prec = precision
        if mixed_threshold is not None:
            prec = "float64" if len(labels) < mixed_threshold else "float32"
        jobs.append(
            (len(labels), edges, boundaries, gamma0, beta0, ta, dt, sched, bath, backend, prec)
        )
        labels_of.append(labels)
    t0 = time.time()
    if backend == "cpu" and n_workers > 1:
        with mp.get_context("fork").Pool(n_workers) as pool:
            mats = _progress(pool.imap(_evolve_core, jobs), len(jobs), t0, verbose)
    else:
        mats = _progress(map(_evolve_core, jobs), len(jobs), t0, verbose)
    return [(lab, C, w) for lab, C, (_, w) in zip(labels_of, mats, tasks, strict=True)]


def _progress(results: Iterable[np.ndarray], total: int, t0: float, verbose: bool) -> list:
    """Collect core results, printing a progress line every 50 cores when verbose."""
    out = []
    for i, C in enumerate(results):
        out.append(C)
        if verbose and (i + 1) % 50 == 0:
            print(f"  {i + 1}/{total} cores  {time.time() - t0:.1f}s", flush=True)
    if verbose:
        print(f"  simulated {total} cores in {time.time() - t0:.1f}s", flush=True)
    return out


def _combine(
    local: Sequence[tuple[list[int], np.ndarray]],
    weights: Sequence[float],
    n: int,
    transform: Callable[[np.ndarray], np.ndarray | None],
) -> np.ndarray | None:
    """Weighted sum of ``transform(C_R)`` embedded in ``n x n``; None if any transform fails."""
    K = np.zeros((n, n))
    for (labels, CR), w in zip(local, weights, strict=True):
        T = transform(CR)
        if T is None:
            return None
        idx = np.array(labels)
        K[np.ix_(idx, idx)] += w * T
    return K


def _unit_diagonal(M: np.ndarray) -> np.ndarray:
    """Rescale a positive matrix so that its diagonal is one."""
    d = np.sqrt(np.diag(M))
    return M / np.outer(d, d)


def reconstruct(
    C_local_list: Sequence[tuple[list[int], np.ndarray]],
    weights: Sequence[float],
    n: int,
    method: str,
    tol_pd: float = 1e-10,
) -> tuple[np.ndarray | None, bool]:
    """Combine local correlation matrices with inclusion-exclusion weights.

    ``method`` is "linear" (sum of matrices), "inverse" (sum of inverses) or "log"
    (sum of matrix logarithms). Returns ``(C, ok)``; the last two need every matrix
    positive definite and return ``(None, False)`` otherwise.
    """

    def inverse(C: np.ndarray) -> np.ndarray | None:
        """Matrix inverse, or None if C is not positive definite."""
        return None if np.linalg.eigvalsh(C).min() <= tol_pd else np.linalg.inv(C)

    def log(C: np.ndarray) -> np.ndarray | None:
        """Matrix logarithm, or None if C is not positive definite."""
        ev, V = np.linalg.eigh(C)
        return None if ev.min() <= tol_pd else (V * np.log(ev)) @ V.T

    if method == "linear":
        return _combine(C_local_list, weights, n, lambda C: C), True
    if method == "inverse":
        K = _combine(C_local_list, weights, n, inverse)
        if K is None or np.linalg.eigvalsh(K).min() <= tol_pd:
            return None, False
        return _unit_diagonal(np.linalg.inv(K)), True
    if method == "log":
        L = _combine(C_local_list, weights, n, log)
        if L is None:
            return None, False
        ev, V = np.linalg.eigh(L)
        return _unit_diagonal((V * np.exp(ev)) @ V.T), True
    raise ValueError(method)


def analyze(
    lattice: Lattice, results: Sequence[LocalResult], methods=("linear", "inverse", "log")
) -> dict[str, tuple[np.ndarray | None, bool]]:
    """Reconstruct the full correlation matrix with each method."""
    C_local = [(labels, C) for labels, C, _ in results]
    weights = [w for _, _, w in results]
    return {m: reconstruct(C_local, weights, lattice.n, m) for m in methods}


def _upper(C: np.ndarray) -> np.ndarray:
    """Upper triangle of a matrix, or the flattened input if it is already a vector."""
    C = np.asarray(C)
    return C[np.triu_indices(C.shape[0], 1)] if C.ndim == 2 else C.ravel()


def relative_error(C_pred: np.ndarray, C_ref: np.ndarray) -> float:
    """Relative correlation error for a matrix or upper-triangular vector."""
    a, b = _upper(C_pred), _upper(C_ref)
    return float(np.sqrt(np.sum((a - b) ** 2) / np.sum(b**2)))


def relative_distance(a: np.ndarray, b: np.ndarray, ref: np.ndarray) -> float:
    """Distance between two correlation sets in percent of the reference norm."""
    return float(100 * np.linalg.norm(_upper(a) - _upper(b)) / np.linalg.norm(_upper(ref)))
