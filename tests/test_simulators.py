"""MPS-CCS and the CUDA core kernel against exact float64 evolution."""

import unittest

import numpy as np
import torch

from css_experiments.core import (
    apply_single_qubit_rotation,
    evolve_core_isolated,
    gamma_beta,
    spin_signs,
)
from css_experiments.lattices import Lattice
from css_experiments.mps_ccs import Partition
from css_experiments.mps_ccs_torch import MPSCCSTorch, _svd_truncated
from tests.helpers import linear_schedule, ring_lattice

HAS_CUDA = torch.cuda.is_available()


def exact_trotter(lat: Lattice, sched, ta: float, dt: float) -> np.ndarray:
    """Same splitting as the simulators: half field, all ZZ, half field; start |+>."""
    n = lat.n
    spins = spin_signs(n).astype(np.int64)
    E = sum(J * spins[a] * spins[b] for a, b, J in lat.edges)
    c = np.full(1 << n, 2 ** (-n / 2), dtype=np.complex128)
    for k in range(round(ta / dt)):
        g, B = gamma_beta((k + 0.5) * dt / ta, sched)
        cosv, sinv = np.cos(np.pi * g * dt), np.sin(np.pi * g * dt)
        for q in range(n):
            apply_single_qubit_rotation(c, q, cosv, sinv)
        c *= np.exp(-2j * np.pi * B * dt * E)
        for q in range(n):
            apply_single_qubit_rotation(c, q, cosv, sinv)
    return (spins * np.abs(c) ** 2) @ spins.T


class MPSCCSAccuracy(unittest.TestCase):
    """MPS-CCS on an 8-spin ring, without truncation, against the exact Trotter evolution."""

    lat = ring_lattice(8)
    part = Partition([[0, 1, 2], [3, 4, 5], [6, 7]], "synthetic")
    sched = linear_schedule()

    def simulator(self, device: str, precision: str = "float32") -> MPSCCSTorch:
        """MPS-CCS with a bond dimension large enough for no truncation."""
        return MPSCCSTorch(
            self.part,
            self.lat,
            chi=64,
            trunc_tol=0.0,
            optimize_order=False,
            device=device,
            precision=precision,
        )

    def test_cpu_matches_exact_without_truncation(self):
        """The CPU device reproduces exact Trotter evolution from the +X state."""
        sim = self.simulator("cpu")
        C = sim.correlations(sim.evolve(1.0, self.sched, dt_override=0.02, start_from_imag=False))
        self.assertLess(np.abs(C - exact_trotter(self.lat, self.sched, 1.0, 0.02)).max(), 1e-4)

    @unittest.skipUnless(HAS_CUDA, "needs a CUDA GPU")
    def test_gpu_matches_cpu(self):
        """CUDA and CPU devices agree, including the imaginary-time start."""
        cpu, gpu = self.simulator("cpu"), self.simulator("cuda")
        Cc = cpu.correlations(cpu.evolve(1.0, self.sched, dt_override=0.02))
        Cg = gpu.correlations(gpu.evolve(1.0, self.sched, dt_override=0.02))
        self.assertLess(np.abs(Cc - Cg).max(), 1e-4)

    @unittest.skipUnless(HAS_CUDA, "needs a CUDA GPU")
    def test_gpu_float64_matches_exact_closely(self):
        """Double precision on the GPU is two orders of magnitude closer to exact."""
        gpu = self.simulator("cuda", precision="float64")
        C = gpu.correlations(gpu.evolve(1.0, self.sched, dt_override=0.02, start_from_imag=False))
        # float32 sits near 1e-5 here
        self.assertLess(np.abs(C - exact_trotter(self.lat, self.sched, 1.0, 0.02)).max(), 1e-6)

    @unittest.skipUnless(HAS_CUDA, "needs a CUDA GPU")
    def test_float32_svd_is_accurate_at_mps_sizes(self):
        """The default SVD keeps complex64 singular vectors orthogonal to 2e-4.

        PyTorch's default CUDA driver (Jacobi, gesvdj) returns singular vectors
        orthogonal only to ~1e-3 for complex64 matrices of this size, which ruined
        long float32 MPS-CCS runs. The default "auto" choice must avoid it.
        """
        g = torch.Generator(device="cuda").manual_seed(0)
        m, n = 256, 512
        U0, _ = torch.linalg.qr(
            torch.randn(m, m, dtype=torch.complex128, device="cuda", generator=g)
        )
        V0, _ = torch.linalg.qr(
            torch.randn(n, m, dtype=torch.complex128, device="cuda", generator=g)
        )
        s0 = torch.exp(-torch.arange(m, device="cuda", dtype=torch.float64) / 20)
        M = ((U0 * s0) @ V0.conj().T).to(torch.complex64)
        U, _, _ = _svd_truncated(M, chi=m, trunc_tol=0.0, method="auto")
        eye = torch.eye(U.shape[1], dtype=torch.complex64, device="cuda")
        self.assertLess(torch.linalg.norm(U.conj().T @ U - eye).item(), 2e-4)


@unittest.skipUnless(HAS_CUDA, "needs a CUDA GPU and nvcc")
class CudaCoreKernel(unittest.TestCase):
    """The CUDA kernel of one coherent core against the CPU state-vector code."""

    def run_both(self, precision: str) -> float:
        """Largest difference between the CPU and GPU correlations of an 8-spin core."""
        from css_experiments.cuda_engine import evolve_core_gpu

        lat = ring_lattice(8, seed=1)
        sched = linear_schedule()
        g0, b0 = gamma_beta(0.0, sched)
        edges = [(a, b, float(J)) for a, b, J in lat.edges]
        C_cpu = evolve_core_isolated(lat.n, edges, g0, b0, 1.0, 0.005, sched)
        C_gpu = evolve_core_gpu(lat.n, edges, [], g0, b0, 1.0, 0.005, sched, precision=precision)
        return float(np.abs(C_cpu - C_gpu).max())

    def test_isolated_core_matches_cpu(self):
        """Single precision agrees to 1e-4."""
        self.assertLess(self.run_both("float32"), 1e-4)

    def test_double_precision_core_matches_cpu_closely(self):
        """Double precision agrees to 1e-9."""
        self.assertLess(self.run_both("float64"), 1e-9)


if __name__ == "__main__":
    unittest.main()
