"""GPU implementation of single-core evolution using a small custom CUDA extension."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.cpp_extension import load

from .core import Edges, Schedule, correlation_matrix, pair_masks

_EXT: dict[str, Any] = {}
_DTYPES = {
    "float32": (torch.float32, torch.complex64),
    "float64": (torch.float64, torch.complex128),
}
_FLAGS = {
    "float32": ("ccs_cuda_ext", ["-O3", "--use_fast_math"]),
    "float64": ("ccs_cuda_ext_f64", ["-O3", "-DCCS_DOUBLE"]),
}


def get_ext(precision: str = "float32") -> Any:
    """Compile (once) and return the CUDA extension for the given precision."""
    if precision not in _FLAGS:
        raise ValueError(precision)
    if precision not in _EXT:
        src = Path(__file__).resolve().parents[2] / "csrc" / "ccs_kernels.cu"
        name, flags = _FLAGS[precision]
        _EXT[precision] = load(
            name=name,
            sources=[str(src)],
            extra_cuda_cflags=flags,
            extra_cflags=["-O3"],
            verbose=False,
        )
    return _EXT[precision]


def fwht_torch(a: torch.Tensor) -> torch.Tensor:
    """Unnormalised Walsh-Hadamard transform along the last axis, in place.

    ``a`` must be contiguous; any leading axes are treated as a batch.
    """
    N = a.shape[-1]
    h = 1
    while h < N:
        v = a.view(*a.shape[:-1], -1, 2 * h)
        x = v[..., :h].clone()
        y = v[..., h:].clone()
        v[..., :h] = x + y
        v[..., h:] = x - y
        h *= 2
    return a


def walsh_correlations_torch(p: torch.Tensor, n: int) -> np.ndarray:
    """Correlation matrices from probabilities ``p`` of shape ``(..., 2^n)``.

    The probabilities are transformed in place. Returns one ``n x n`` matrix for a
    1D input, or an array of matrices for a batch.
    """
    W = fwht_torch(p)
    masks = torch.as_tensor(pair_masks(n), dtype=torch.long, device=p.device)
    if W.ndim == 1:
        vals = (W[masks] / W[0].item()).to("cpu", dtype=torch.float64).numpy()
        return correlation_matrix(n, vals)
    vals = (W[:, masks] / W[:, :1]).to("cpu", dtype=torch.float64).numpy()
    return np.stack([correlation_matrix(n, v) for v in vals])


def prepare_initial_state_gpu(
    n: int,
    edges: Edges,
    gamma0: float,
    beta0: float,
    tol: float = 1e-13,
    max_iter: int = 12,
    precision: str = "float32",
) -> torch.Tensor:
    """GPU version of ``core.prepare_initial_state_x``: the t=0 ground state in the X basis."""
    ext = get_ext(precision)
    rdt = _DTYPES[precision][0]
    N = 1 << n
    dev = torch.device("cuda")
    c = torch.zeros(N, dtype=rdt, device=dev)
    c[0] = 1.0
    if len(edges) == 0:
        return c
    masks = torch.tensor([(1 << i) | (1 << j) for i, j, _ in edges], dtype=torch.int32, device=dev)
    Js = torch.tensor([float(J) for _, _, J in edges], dtype=rdt, device=dev)
    diag = ext.diag_x(N, n, float(gamma0))
    for _ in range(max_iter):
        Vc = ext.apply_V(c, masks, Js, float(beta0))
        E = torch.sum(c * (diag * c + Vc)).item()
        den = diag - E
        den[0] = 1.0
        new = -Vc / den
        new[0] = 1.0
        new = new / torch.linalg.vector_norm(new)
        err = min(
            torch.linalg.vector_norm(new - c).item(), torch.linalg.vector_norm(new + c).item()
        )
        c = new
        if err < tol:
            break
    return c


def evolve_core_gpu(
    n: int,
    edges: Edges,
    boundaries: list[list[tuple[int, float]]],
    gamma0: float,
    beta0: float,
    ta: float,
    dt: float,
    sched: Schedule,
    return_state: bool = False,
    init_tol: float = 1e-13,
    init_max_iter: int = 20,
    precision: str = "float32",
) -> Any:
    """Evolve one core on GPU with isolated or conditional bath.

    ``precision`` is "float32" (default, as in all published runs here) or "float64".

    ``boundaries`` is a list of boundary spins, each represented as a list of
    ``(local_core_index, J_ib)`` pairs. For a conditional bath boundary spins
    coupled to one or two core spins are supported exactly. Returns the correlation
    matrix, or the final state with ``return_state``.
    """
    ext = get_ext(precision)
    dev = torch.device("cuda")
    N = 1 << n
    c_x = prepare_initial_state_gpu(
        n, edges, gamma0, beta0, tol=init_tol, max_iter=init_max_iter, precision=precision
    )
    c = (fwht_torch(c_x) / np.sqrt(N)).to(_DTYPES[precision][1]).contiguous()
    if len(edges) > 0:
        ei = torch.tensor([i for i, _, _ in edges], dtype=torch.int32, device=dev)
        ej = torch.tensor([j for _, j, _ in edges], dtype=torch.int32, device=dev)
        Js = torch.tensor([float(J) for _, _, J in edges], dtype=torch.float32, device=dev)
        Eint = ext.ising_energy(ei, ej, Js, N, n)
    else:
        Eint = torch.zeros(N, dtype=torch.int32, device=dev)
    sched_t = torch.as_tensor(np.asarray(sched), dtype=torch.float64).contiguous()
    bnd = [[(i, float(J)) for i, J in b] for b in boundaries if len(b) > 0]
    ext.evolve_core(c, Eint, n, float(ta), float(dt), sched_t, bnd)
    if return_state:
        return c
    return walsh_correlations_torch(c.real * c.real + c.imag * c.imag, n)
