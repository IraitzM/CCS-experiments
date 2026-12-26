"""State-vector evolution on a single coherent core (overlapping-core CCS).

Also holds the small helpers every engine shares: the annealing schedule, the
Walsh-Hadamard transform and the assembly of a correlation matrix from its upper
triangle.
"""

from __future__ import annotations

import numpy as np

Schedule = tuple[np.ndarray, np.ndarray, np.ndarray]
Edges = list[tuple[int, int, float]]


def fwht(a: np.ndarray, inplace: bool = False) -> np.ndarray:
    """Unnormalised Walsh-Hadamard transform along the last axis (length 2^n)."""
    a = a if inplace else a.copy()
    n = a.shape[-1]
    h = 1
    while h < n:
        v = a.reshape(*a.shape[:-1], -1, 2 * h)
        x = v[..., :h].copy()
        y = v[..., h:].copy()
        v[..., :h] = x + y
        v[..., h:] = x - y
        h *= 2
    return a.reshape(*a.shape[:-1], n)


def load_schedule(path: str) -> Schedule:
    """Read a schedule table with columns ``s``, ``Gamma(s)`` and ``B(s)`` (GHz)."""
    arr = np.loadtxt(path)
    return arr[:, 0], arr[:, 1], arr[:, 2]


def gamma_beta(s: float, sched: Schedule) -> tuple[float, float]:
    """Transverse field ``Gamma(s)`` and coupling scale ``B(s)`` by linear interpolation."""
    s_arr, G, B = sched
    return float(np.interp(s, s_arr, G)), float(np.interp(s, s_arr, B))


def spin_signs(n: int) -> np.ndarray:
    """Table ``(n, 2^n)`` of the Z eigenvalue ``1 - 2 b_i`` of every spin in every basis state."""
    idx = np.arange(1 << n)
    return (1 - 2 * ((idx[None, :] >> np.arange(n)[:, None]) & 1)).astype(np.int8)


def pair_masks(n: int) -> np.ndarray:
    """Bit masks ``2^i + 2^j`` of the pairs ``i < j``, in ``np.triu_indices`` order."""
    ii, jj = np.triu_indices(n, 1)
    return (1 << ii) | (1 << jj)


def correlation_matrix(n: int, upper: np.ndarray) -> np.ndarray:
    """Symmetric ``n x n`` correlation matrix with unit diagonal from its upper triangle."""
    C = np.eye(n, dtype=np.float64)
    ii, jj = np.triu_indices(n, 1)
    C[ii, jj] = upper
    C[jj, ii] = upper
    return C


def prepare_initial_state_x(
    n: int, edges: Edges, gamma0: float, beta0: float, tol: float = 1e-13, max_iter: int = 12
) -> np.ndarray:
    """Ground state of the internal core Hamiltonian at t=0 in the X basis.

    The fixed-point iteration matches the scheme described in Appendix D.1:
    start from the +X polarised state and solve the ground-state equation in
    the transverse-field basis, stopping at the requested tolerance.
    """
    N = 1 << n
    c = np.zeros(N)
    c[0] = 1.0
    if len(edges) == 0:
        return c
    idx = np.arange(N, dtype=np.int64)
    pop = np.zeros(N, dtype=np.int16)
    for k in range(n):
        pop += ((idx >> k) & 1).astype(np.int16)
    diag = -gamma0 * (n - 2 * pop).astype(np.float64)
    masks = [(1 << i) | (1 << j) for i, j, _ in edges]
    Js = np.array([J for _, _, J in edges], dtype=np.float64)
    for _ in range(max_iter):
        Vc = np.zeros(N)
        for m, J in zip(masks, Js, strict=True):
            Vc += (beta0 * J) * c[idx ^ m]
        E = np.sum(c * (diag * c + Vc))
        den = diag - E
        den[0] = 1.0
        new = -Vc / den
        new[0] = 1.0
        new /= np.linalg.norm(new)
        err = min(np.linalg.norm(new - c), np.linalg.norm(new + c))
        c = new
        if err < tol:
            break
    return c


def state_x_to_z(c_x: np.ndarray) -> np.ndarray:
    """Change a state from the X basis to the computational (Z) basis."""
    return fwht(c_x) / np.sqrt(len(c_x))


def ising_energy_array(n: int, edges: Edges, scale: int = 256) -> np.ndarray:
    """Precompute ``sum_edges J_ij z_i z_j`` for all computational basis states.

    Returns an integer array in units of ``1/scale``.
    """
    spins = spin_signs(n)
    E = np.zeros(1 << n, dtype=np.int32)
    for i, j, J in edges:
        E += np.rint(J * scale).astype(np.int32) * (spins[i].astype(np.int32) * spins[j])
    return E


def apply_single_qubit_rotation(c: np.ndarray, i: int, cosv: float, sinv: float) -> None:
    """Apply ``cos I + i sin X`` to qubit ``i`` of the state ``c`` in place."""
    v = c.reshape(-1, 2, 1 << i)
    a = v[:, 0, :]
    b = v[:, 1, :]
    a_copy = a.copy()
    b_copy = b.copy()
    a[:] = cosv * a_copy + 1j * sinv * b_copy
    b[:] = 1j * sinv * a_copy + cosv * b_copy


def walsh_correlations(c: np.ndarray, n: int, normalise: bool = False) -> np.ndarray:
    """ZZ correlation matrix of a Z-basis state from the Walsh transform of its probabilities."""
    W = fwht((np.abs(c) ** 2).astype(np.float64))
    upper = W[pair_masks(n)]
    return correlation_matrix(n, upper / W[0] if normalise else upper)


def evolve_core_isolated(
    n: int,
    edges: Edges,
    gamma0: float,
    beta0: float,
    ta: float,
    dt: float,
    sched: Schedule,
    tol_init: float = 1e-13,
) -> np.ndarray:
    """Evolve a single core with isolated bath and return the full C matrix."""
    c_x = prepare_initial_state_x(n, edges, gamma0, beta0, tol=tol_init)
    c = state_x_to_z(c_x).astype(np.complex128)
    uniq, inv = np.unique(ising_energy_array(n, edges, scale=256), return_inverse=True)
    uniq = uniq.astype(np.float64) / 256.0
    for step in range(round(ta / dt)):
        gamma, beta = gamma_beta((step + 0.5) * dt / ta, sched)
        phases = np.exp(-1j * 2.0 * np.pi * beta * dt * uniq)
        phi = np.pi * gamma * dt
        cosv, sinv = np.cos(phi), np.sin(phi)
        if gamma != 0.0:
            for i in range(n):
                apply_single_qubit_rotation(c, i, cosv, sinv)
        c *= phases[inv]
        if gamma != 0.0:
            for i in reversed(range(n)):
                apply_single_qubit_rotation(c, i, cosv, sinv)
    return walsh_correlations(c, n)
