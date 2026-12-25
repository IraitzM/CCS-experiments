"""State-vector evolution on a single coherent core (overlapping-core CCS)."""
from __future__ import annotations
import numpy as np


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


def load_schedule(path: str):
    arr = np.loadtxt(path)
    return arr[:, 0], arr[:, 1], arr[:, 2]


def gamma_beta(s, sched):
    s_arr, G, B = sched
    return np.interp(s, s_arr, G), np.interp(s, s_arr, B)


def _bit_flip_masks(n, edges):
    return [((1 << i) ^ (1 << j)) if False else ((1 << i) | (1 << j))
            for i, j, _ in edges]


def prepare_initial_state_x(n: int, edges, gamma0: float, beta0: float,
                            tol: float = 1e-13, max_iter: int = 12):
    """Ground state of the internal core Hamiltonian at t=0 in the X basis.

    The fixed-point iteration matches the scheme described in Appendix D.1:
    start from the +X polarised state and solve the ground-state equation in
    the transverse-field basis, stopping at the requested tolerance.
    """
    N = 1 << n
    idx = np.arange(N, dtype=np.int64)
    pop = np.zeros(N, dtype=np.int16)
    # popcount table
    for k in range(n):
        pop += ((idx >> k) & 1).astype(np.int16)
    diag = -gamma0 * (n - 2 * pop).astype(np.float64)
    masks = [(1 << i) | (1 << j) for i, j, _ in edges]
    Js = np.array([J for _, _, J in edges], dtype=np.float64)
    if len(masks) == 0:
        c = np.zeros(N)
        c[0] = 1.0
        return c
    c = np.zeros(N)
    c[0] = 1.0
    for _ in range(max_iter):
        Vc = np.zeros(N)
        for m, J in zip(masks, Js):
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
    n = int(np.log2(len(c_x)))
    return fwht(c_x) / np.sqrt(len(c_x))


def ising_energy_array(n: int, edges, scale: int = 256) -> np.ndarray:
    """Precompute sum_{edges} J_ij z_i z_j for all computational basis states.

    Returns integer array in units of 1/scale.
    """
    N = 1 << n
    idx = np.arange(N, dtype=np.int64)
    spins = np.empty((n, N), dtype=np.int8)
    for i in range(n):
        spins[i] = 1 - 2 * ((idx >> i) & 1).astype(np.int8)
    E = np.zeros(N, dtype=np.int32)
    for i, j, J in edges:
        E += np.rint(J * scale).astype(np.int32) * (spins[i].astype(np.int32) * spins[j])
    return E


def _apply_single_qubit_rotation(c, i, cosv, sinv):
    n = int(np.log2(len(c)))
    block = 1 << i
    v = c.reshape(-1, 2, block)
    a = v[:, 0, :]
    b = v[:, 1, :]
    a_copy = a.copy()
    b_copy = b.copy()
    a[:] = cosv * a_copy + 1j * sinv * b_copy
    b[:] = 1j * sinv * a_copy + cosv * b_copy


def evolve_core_isolated(n: int, edges, gamma0: float, beta0: float,
                         ta: float, dt: float, sched,
                         tol_init: float = 1e-13):
    """Evolve a single core with isolated bath and return the full C matrix."""
    c_x = prepare_initial_state_x(n, edges, gamma0, beta0, tol=tol_init)
    c = state_x_to_z(c_x).astype(np.complex128)
    N = len(c)
    E_unit = ising_energy_array(n, edges, scale=256)
    # possible values of E_unit
    e_min = int(E_unit.min())
    e_max = int(E_unit.max())
    # map energy values to compact indices
    uniq, inv = np.unique(E_unit, return_inverse=True)
    uniq = uniq.astype(np.float64) / 256.0
    nsteps = int(round(ta / dt))
    t = 0.0
    order = list(range(n))
    for step in range(nsteps):
        tmid = (step + 0.5) * dt
        s = tmid / ta
        gamma, beta = gamma_beta(s, sched)
        if gamma != 0.0:
            phi = np.pi * gamma * dt
            cosv, sinv = np.cos(phi), np.sin(phi)
            for i in order:
                _apply_single_qubit_rotation(c, i, cosv, sinv)
            # diagonal Ising
            phases = np.exp(-1j * 2.0 * np.pi * beta * dt * uniq)
            c *= phases[inv]
            for i in reversed(order):
                _apply_single_qubit_rotation(c, i, cosv, sinv)
        else:
            phases = np.exp(-1j * 2.0 * np.pi * beta * dt * uniq)
            c *= phases[inv]
    p = np.abs(c) ** 2
    W = fwht(p.astype(np.float64))
    C = np.empty((n, n), dtype=np.float64)
    np.fill_diagonal(C, 1.0)
    for i in range(n):
        for j in range(i + 1, n):
            val = W[(1 << i) | (1 << j)]
            C[i, j] = val
            C[j, i] = val
    return C
