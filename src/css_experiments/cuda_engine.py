"""GPU implementation of single-core evolution using a small custom CUDA extension."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
from torch.utils.cpp_extension import load

_EXT = {}
_DTYPES = {
    "float32": (torch.float32, torch.complex64),
    "float64": (torch.float64, torch.complex128),
}


def get_ext(precision: str = "float32"):
    """Compile (once) and return the CUDA extension for the given precision."""
    if precision not in _EXT:
        root = Path(__file__).resolve().parents[2]
        src = root / "csrc" / "ccs_kernels.cu"
        if precision == "float32":
            name, flags = "ccs_cuda_ext", ["-O3", "--use_fast_math"]
        elif precision == "float64":
            name, flags = "ccs_cuda_ext_f64", ["-O3", "-DCCS_DOUBLE"]
        else:
            raise ValueError(precision)
        _EXT[precision] = load(name=name, sources=[str(src)], extra_cuda_cflags=flags,
                               extra_cflags=["-O3"], verbose=False)
    return _EXT[precision]


def fwht_torch(a: torch.Tensor):
    N = a.shape[0]
    h = 1
    while h < N:
        v = a.view(-1, 2 * h)
        x = v[:, :h].clone()
        y = v[:, h:].clone()
        v[:, :h] = x + y
        v[:, h:] = x - y
        h *= 2
    return a


def prepare_initial_state_gpu(n: int, edges, gamma0: float, beta0: float,
                              tol: float = 1e-13, max_iter: int = 12,
                              precision: str = "float32"):
    ext = get_ext(precision)
    rdt = _DTYPES[precision][0]
    N = 1 << n
    dev = torch.device("cuda")
    if len(edges) == 0:
        c = torch.zeros(N, dtype=rdt, device=dev)
        c[0] = 1.0
        return c
    masks = torch.tensor([(1 << i) | (1 << j) for i, j, _ in edges],
                         dtype=torch.int32, device=dev)
    Js = torch.tensor([float(J) for _, _, J in edges],
                      dtype=rdt, device=dev)
    diag = ext.diag_x(N, n, float(gamma0))
    c = torch.zeros(N, dtype=rdt, device=dev)
    c[0] = 1.0
    for _ in range(max_iter):
        Vc = ext.apply_V(c, masks, Js, float(beta0))
        E = torch.sum(c * (diag * c + Vc)).item()
        den = diag - E
        den[0] = 1.0
        new = -Vc / den
        new[0] = 1.0
        new = new / torch.linalg.vector_norm(new)
        err = min(torch.linalg.vector_norm(new - c).item(),
                  torch.linalg.vector_norm(new + c).item())
        c = new
        if err < tol:
            break
    return c


def evolve_core_gpu(n: int, edges, boundaries, gamma0: float, beta0: float,
                    ta: float, dt: float, sched, return_state: bool = False,
                    return_C: bool = True, init_tol: float = 1e-13,
                    init_max_iter: int = 20, precision: str = "float32"):
    """Evolve one core on GPU with isolated or conditional bath.

    precision is "float32" (default, as in all published runs here) or "float64".

    boundaries is a list of boundary spins, each represented as a list of
    (local_core_index, J_ib) pairs. For a conditional bath boundary spins
    coupled to one or two core spins are supported exactly.
    """
    ext = get_ext(precision)
    dev = torch.device("cuda")
    N = 1 << n
    c_x = prepare_initial_state_gpu(n, edges, gamma0, beta0,
                                    tol=init_tol, max_iter=init_max_iter,
                                    precision=precision)
    c_z = fwht_torch(c_x) / np.sqrt(N)
    c = c_z.to(_DTYPES[precision][1]).contiguous()
    if len(edges) > 0:
        ei = torch.tensor([i for i, _, _ in edges], dtype=torch.int32, device=dev)
        ej = torch.tensor([j for _, j, _ in edges], dtype=torch.int32, device=dev)
        Js = torch.tensor([float(J) for _, _, J in edges], dtype=torch.float32, device=dev)
        Eint = ext.ising_energy(ei, ej, Js, N, n)
    else:
        Eint = torch.zeros(N, dtype=torch.int32, device=dev)
    sched_t = torch.as_tensor(np.asarray(sched), dtype=torch.float64).contiguous()
    bnd = [[(int(i), float(J)) for i, J in b] for b in boundaries if len(b) > 0]
    ext.evolve_core(c, Eint, int(n), float(ta), float(dt), sched_t, bnd)
    if return_state:
        return c
    if not return_C:
        return None
    p = c.real * c.real + c.imag * c.imag
    W = fwht_torch(p)
    norm = W[0].item()
    C = np.empty((n, n), dtype=np.float64)
    np.fill_diagonal(C, 1.0)
    if n > 1:
        ii, jj = np.triu_indices(n, 1)
        masks = torch.tensor((1 << ii) | (1 << jj), dtype=torch.long, device=dev)
        vals = (W[masks] / norm).to("cpu", dtype=torch.float64).numpy()
        C[ii, jj] = vals
        C[jj, ii] = vals
    return C
