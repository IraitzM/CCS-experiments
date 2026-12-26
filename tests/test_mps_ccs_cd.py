"""MPS-CCS with counterdiabatic strings against exact evolution on 8 spins."""

import unittest

import numpy as np
import scipy.linalg as sl
import torch

from css_experiments.cd import CDTerms, LocalCD, NestedCD, SmallSystem, schedule_with_derivatives
from css_experiments.core import spin_signs
from css_experiments.lattices import Lattice
from css_experiments.mps_ccs import Partition
from css_experiments.mps_ccs_cd import MPSCCSTorchCD
from tests.helpers import linear_schedule, ring_lattice

HAS_CUDA = torch.cuda.is_available()


def exact_cd(lat: Lattice, cd: CDTerms | None, sched, ta: float, dt: float) -> np.ndarray:
    """|+...+> evolved with H(s) = g Xbar + b Zbar + H_CD(s), midpoint exponentials."""
    n = lat.n
    sys_ = SmallSystem(n, list(lat.edges), cd=cd)
    sfun = schedule_with_derivatives(sched)
    psi = np.full(1 << n, 2 ** (-n / 2), dtype=np.complex128)
    for k in range(round(ta / dt)):
        H = sys_.hamiltonian((k + 0.5) * dt / ta, sfun, 1.0 / ta).toarray()
        psi = sl.expm(-2j * np.pi * dt * H) @ psi
    spins = spin_signs(n).astype(np.int64)
    return (spins * np.abs(psi) ** 2) @ spins.T


@unittest.skipUnless(HAS_CUDA, "needs a CUDA GPU")
class MPSCCSWithCD(unittest.TestCase):
    """Second-order convergence of the CD splitting inside MPS-CCS."""

    lat = ring_lattice(8)
    part = Partition([[0, 1, 2], [3, 4, 5], [6, 7]], "synthetic")
    sched = linear_schedule()

    def run_mps(self, cd: CDTerms, dt: float, ta: float = 1.0) -> np.ndarray:
        """Correlations of an untruncated float64 MPS-CCS run with CD strings."""
        sim = MPSCCSTorchCD(
            self.part,
            self.lat,
            cd=cd,
            chi=64,
            trunc_tol=0.0,
            optimize_order=False,
            precision="float64",
        )
        return sim.correlations(sim.evolve(ta, self.sched, dt_override=dt, start_from_imag=False))

    def check(self, cd: CDTerms, ta: float = 0.3) -> tuple[float, float]:
        """Errors at two step sizes; CD must matter and the error must drop about 4x."""
        # a fast anneal, so that the CD terms change the correlations a lot
        ref = exact_cd(self.lat, cd, self.sched, ta, 0.0025 * ta)
        bare = exact_cd(self.lat, None, self.sched, ta, 0.0025 * ta)
        e1 = np.abs(self.run_mps(cd, 0.01 * ta, ta) - ref).max()
        e2 = np.abs(self.run_mps(cd, 0.005 * ta, ta) - ref).max()
        self.assertGreater(np.abs(ref - bare).max(), 100 * e2)  # CD matters here
        self.assertLess(e2, 1e-4)
        self.assertLess(e2, 0.35 * e1)  # second-order splitting: error / 4 per halving
        return e1, e2

    def test_nested_first_order(self):
        """Global first-order nested commutators."""
        self.check(NestedCD(self.lat.n, list(self.lat.edges), order=1))

    def test_local_second_order(self):
        """Per-string coefficients at second order (three-spin strings)."""
        self.check(LocalCD(self.lat.n, list(self.lat.edges), order=2))


if __name__ == "__main__":
    unittest.main()
