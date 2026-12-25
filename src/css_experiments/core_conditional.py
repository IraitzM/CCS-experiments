"""CPU state-vector evolution with a conditional boundary bath (for validation)."""
from __future__ import annotations
import numpy as np
from .core import (prepare_initial_state_x, state_x_to_z,
                   ising_energy_array, _apply_single_qubit_rotation, gamma_beta)


def _conditional_site_factors(n, boundaries, gamma, beta):
    A = np.ones(n, dtype=np.float64)
    for b in boundaries:
        if len(b) == 0:
            continue
        Jsum = sum(J for _, J in b)
        for i, Ji in b:
            f0 = beta * Jsum
            f1 = beta * (Jsum - 2.0 * Ji)
            th0 = np.arctan2(f0, gamma)
            th1 = np.arctan2(f1, gamma)
            A[i] *= np.cos(0.5 * (th1 - th0))
    return A


def evolve_core_conditional_cpu(n, edges, boundaries, gamma0, beta0, ta, dt, sched,
                                tol_init=1e-13):
    c_x = prepare_initial_state_x(n, edges, gamma0, beta0, tol=tol_init)
    c = state_x_to_z(c_x).astype(np.complex128)
    N = 1 << n
    idx = np.arange(N, dtype=np.int64)
    Eint = ising_energy_array(n, edges, scale=256)
    E_core = Eint.astype(np.float64) / 256.0
    # boundary spins coupled to two core spins give diagonal state-dependent terms
    k2 = []
    for b in boundaries:
        if len(b) == 2:
            (i, Ji), (j, Jj) = b
            bi = ((idx >> i) & 1)
            bj = ((idx >> j) & 1)
            sign = np.where((bi ^ bj) == 0, 1.0, -1.0)
            k2.append((float(Ji), float(Jj), sign))
    nsteps = int(round(ta / dt))
    for step in range(nsteps):
        tmid = (step + 0.5) * dt
        gamma, beta = gamma_beta(tmid / ta, sched)
        if gamma == 0.0:
            break
        A = _conditional_site_factors(n, boundaries, gamma, beta)
        phis = np.pi * gamma * A * dt
        for i in range(n):
            _apply_single_qubit_rotation(c, i, np.cos(phis[i]), np.sin(phis[i]))
        omega_sum = np.zeros(N, dtype=np.float64)
        for Ji, Jj, sign in k2:
            arg = gamma * gamma + beta * beta * (Ji * Ji + Jj * Jj +
                                                  2.0 * Ji * Jj * sign)
            omega_sum += np.sqrt(np.maximum(arg, 0.0))
        phase = 2.0 * np.pi * dt * (beta * E_core - omega_sum)
        c *= np.exp(-1j * phase)
        for i in range(n - 1, -1, -1):
            _apply_single_qubit_rotation(c, i, np.cos(phis[i]), np.sin(phis[i]))
    p = np.abs(c) ** 2
    from .core import fwht
    W = fwht(p)
    C = np.empty((n, n), dtype=np.float64)
    np.fill_diagonal(C, 1.0)
    for i in range(n):
        for j in range(i + 1, n):
            val = W[(1 << i) | (1 << j)] / W[0]
            C[i, j] = val
            C[j, i] = val
    return C
