"""MPS-CCS and the CUDA core kernel against exact float64 evolution."""
import unittest
import numpy as np
import torch
from css_experiments.core import gamma_beta, evolve_core_isolated, _apply_single_qubit_rotation
from css_experiments.mps_ccs import MPSCCS, Partition
from tests.helpers import linear_schedule, ring_lattice

HAS_CUDA = torch.cuda.is_available()


def exact_trotter(lat, sched, ta, dt):
    """Same splitting as the simulators: half field, all ZZ, half field; start |+>."""
    n = lat.n
    idx = np.arange(1 << n)
    spins = 1 - 2 * ((idx[None, :] >> np.arange(n)[:, None]) & 1)
    E = sum(J * spins[a] * spins[b] for a, b, J in lat.edges)
    c = np.full(1 << n, 2 ** (-n / 2), dtype=np.complex128)
    for k in range(int(round(ta / dt))):
        g, B = gamma_beta((k + 0.5) * dt / ta, sched)
        for q in range(n):
            _apply_single_qubit_rotation(c, q, np.cos(np.pi * g * dt), np.sin(np.pi * g * dt))
        c *= np.exp(-2j * np.pi * B * dt * E)
        for q in range(n):
            _apply_single_qubit_rotation(c, q, np.cos(np.pi * g * dt), np.sin(np.pi * g * dt))
    return (spins * np.abs(c) ** 2) @ spins.T


class MPSCCSAccuracy(unittest.TestCase):
    lat = ring_lattice(8)
    part = Partition([[0, 1, 2], [3, 4, 5], [6, 7]], "synthetic")
    sched = linear_schedule()

    def test_cpu_matches_exact_without_truncation(self):
        sim = MPSCCS(self.part, self.lat, chi=64, trunc_tol=0.0, optimize_order=False)
        C = sim.correlations(sim.evolve(1.0, self.sched, dt_override=0.02, start_from_imag=False))
        self.assertLess(np.abs(C - exact_trotter(self.lat, self.sched, 1.0, 0.02)).max(), 1e-4)

    @unittest.skipUnless(HAS_CUDA, "needs a CUDA GPU")
    def test_gpu_matches_cpu(self):
        from css_experiments.mps_ccs_torch import MPSCCSTorch
        cpu = MPSCCS(self.part, self.lat, chi=64, trunc_tol=0.0, optimize_order=False)
        gpu = MPSCCSTorch(self.part, self.lat, chi=64, trunc_tol=0.0, optimize_order=False)
        Cc = cpu.correlations(cpu.evolve(1.0, self.sched, dt_override=0.02))
        Cg = gpu.correlations(gpu.evolve(1.0, self.sched, dt_override=0.02))
        self.assertLess(np.abs(Cc - Cg).max(), 1e-4)

    @unittest.skipUnless(HAS_CUDA, "needs a CUDA GPU")
    def test_gpu_float64_matches_exact_closely(self):
        from css_experiments.mps_ccs_torch import MPSCCSTorch
        gpu = MPSCCSTorch(self.part, self.lat, chi=64, trunc_tol=0.0, optimize_order=False,
                          precision="float64")
        C = gpu.correlations(gpu.evolve(1.0, self.sched, dt_override=0.02, start_from_imag=False))
        # float32 sits near 1e-5 here; the remaining ~1e-7 is shared with the CPU path
        self.assertLess(np.abs(C - exact_trotter(self.lat, self.sched, 1.0, 0.02)).max(), 1e-6)


@unittest.skipUnless(HAS_CUDA, "needs a CUDA GPU and nvcc")
class CudaCoreKernel(unittest.TestCase):
    def test_isolated_core_matches_cpu(self):
        from css_experiments.cuda_engine import evolve_core_gpu
        lat = ring_lattice(8, seed=1)
        sched = linear_schedule()
        g0, b0 = gamma_beta(0.0, sched)
        edges = [(int(a), int(b), float(J)) for a, b, J in lat.edges]
        C_cpu = evolve_core_isolated(lat.n, edges, g0, b0, 1.0, 0.005, sched)
        C_gpu = evolve_core_gpu(lat.n, edges, [], g0, b0, 1.0, 0.005, sched)
        self.assertLess(np.abs(C_cpu - C_gpu).max(), 1e-4)

    def test_double_precision_core_matches_cpu_closely(self):
        from css_experiments.cuda_engine import evolve_core_gpu
        lat = ring_lattice(8, seed=1)
        sched = linear_schedule()
        g0, b0 = gamma_beta(0.0, sched)
        edges = [(int(a), int(b), float(J)) for a, b, J in lat.edges]
        C_cpu = evolve_core_isolated(lat.n, edges, g0, b0, 1.0, 0.005, sched)
        C_gpu = evolve_core_gpu(lat.n, edges, [], g0, b0, 1.0, 0.005, sched,
                                precision="float64")
        self.assertLess(np.abs(C_cpu - C_gpu).max(), 1e-9)


if __name__ == "__main__":
    unittest.main()
