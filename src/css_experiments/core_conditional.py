"""CPU state-vector evolution with a conditional boundary bath (for validation)."""

from __future__ import annotations

import numpy as np

from .core import (
    Edges,
    Schedule,
    apply_single_qubit_rotation,
    gamma_beta,
    ising_energy_array,
    prepare_initial_state_x,
    state_x_to_z,
    walsh_correlations,
)

Boundaries = list[list[tuple[int, float]]]


def _conditional_site_factors(
    n: int, boundaries: Boundaries, gamma: float, beta: float
) -> np.ndarray:
    """Factor that scales the transverse field on each core spin under the conditional bath."""
    A = np.ones(n, dtype=np.float64)
    for b in boundaries:
        if len(b) == 0:
            continue
        Jsum = sum(J for _, J in b)
        for i, Ji in b:
            th0 = np.arctan2(beta * Jsum, gamma)
            th1 = np.arctan2(beta * (Jsum - 2.0 * Ji), gamma)
            A[i] *= np.cos(0.5 * (th1 - th0))
    return A


def _two_spin_boundary_signs(
    n: int, boundaries: Boundaries
) -> list[tuple[float, float, np.ndarray]]:
    """For boundary spins coupled to two core spins: both couplings and the sign of z_i z_j."""
    idx = np.arange(1 << n, dtype=np.int64)
    out = []
    for b in boundaries:
        if len(b) == 2:
            (i, Ji), (j, Jj) = b
            sign = np.where((((idx >> i) & 1) ^ ((idx >> j) & 1)) == 0, 1.0, -1.0)
            out.append((float(Ji), float(Jj), sign))
    return out


def evolve_core_conditional_cpu(
    n: int,
    edges: Edges,
    boundaries: Boundaries,
    gamma0: float,
    beta0: float,
    ta: float,
    dt: float,
    sched: Schedule,
    tol_init: float = 1e-13,
) -> np.ndarray:
    """Evolve one core with a conditional bath and return its correlation matrix.

    ``boundaries`` lists the boundary spins, each as ``(local_core_index, J)`` pairs.
    Boundary spins coupled to two core spins add a diagonal, state-dependent term.
    """
    c_x = prepare_initial_state_x(n, edges, gamma0, beta0, tol=tol_init)
    c = state_x_to_z(c_x).astype(np.complex128)
    E_core = ising_energy_array(n, edges, scale=256).astype(np.float64) / 256.0
    k2 = _two_spin_boundary_signs(n, boundaries)
    for step in range(round(ta / dt)):
        gamma, beta = gamma_beta((step + 0.5) * dt / ta, sched)
        if gamma == 0.0:
            break
        phis = np.pi * gamma * _conditional_site_factors(n, boundaries, gamma, beta) * dt
        for i in range(n):
            apply_single_qubit_rotation(c, i, np.cos(phis[i]), np.sin(phis[i]))
        omega_sum = np.zeros(1 << n, dtype=np.float64)
        for Ji, Jj, sign in k2:
            arg = gamma * gamma + beta * beta * (Ji * Ji + Jj * Jj + 2.0 * Ji * Jj * sign)
            omega_sum += np.sqrt(np.maximum(arg, 0.0))
        c *= np.exp(-1j * (2.0 * np.pi * dt * (beta * E_core - omega_sum)))
        for i in range(n - 1, -1, -1):
            apply_single_qubit_rotation(c, i, np.cos(phis[i]), np.sin(phis[i]))
    return walsh_correlations(c, n, normalise=True)
