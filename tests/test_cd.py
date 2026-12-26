"""Pauli algebra, CD dynamics on small systems and the OC-CCS core engine with CD."""

import unittest
from itertools import pairwise

import numpy as np
import torch

from css_experiments.cd import CDTerms, LocalCD, NestedCD, PauliSum, SmallSystem, commutator, inner
from css_experiments.occcs_cd import CoreDriver, evolve_cores_cd_batch
from tests.helpers import linear_schedule, ring_lattice


class PauliAlgebra(unittest.TestCase):
    """Commutators, inner products and the locality of the expansion."""

    def test_commutator_and_inner(self):
        """[X, Z] = 2 XZ and (XZ)^2 = -1."""
        X = PauliSum.from_terms([1], [0], [1.0])
        Z = PauliSum.from_terms([0], [1], [1.0])
        C = commutator(X, Z)  # [X, Z] = -2iY = 2 XZ
        self.assertEqual((int(C.x[0]), int(C.z[0])), (1, 1))
        self.assertAlmostEqual(C.c[0], 2.0)
        self.assertAlmostEqual(inner(C, C), -4.0)  # (XZ)^2 = -1

    def test_gauge_strings_are_local(self):
        """Third-order strings on a ring span at most 6 spins."""
        lat = ring_lattice(8)
        cd = NestedCD(lat.n, lat.edges, order=3)
        supports = [max(P.support()) for P in cd.T[4]]
        self.assertLessEqual(max(supports), 6)


class CounterdiabaticDynamics(unittest.TestCase):
    """Exact small-system anneals with the different CD variants."""

    sched = linear_schedule()

    def test_first_order_is_exact_for_one_spin(self):
        """For one spin the first-order expansion is the exact gauge potential."""
        bare = SmallSystem(1, [], order=0, h=[0.3])
        cd = SmallSystem(1, [], order=1, h=[0.3])
        p0 = bare.ground_probability(bare.evolve(0.5, self.sched, dt=0.001)[0])
        p1 = cd.ground_probability(cd.evolve(0.5, self.sched, dt=0.001)[0])
        self.assertLess(p0, 0.99)
        self.assertGreater(p1, 0.9999)

    def test_higher_orders_help_on_a_chain(self):
        """Each order raises the ground-state probability on a 3-spin chain."""
        edges = [(0, 1, 0.7), (1, 2, -0.4)]
        probs = []
        for order in range(4):
            S = SmallSystem(3, edges, order=order, h=[0.2, 0.0, -0.1])
            probs.append(S.ground_probability(S.evolve(0.5, self.sched, dt=0.001)[0]))
        self.assertTrue(all(b > a for a, b in pairwise(probs)), probs)

    def _p1(self, cd: CDTerms, **kw) -> float:
        """Final ground-state probability of one spin with field 0.3 and the given CD."""
        S = SmallSystem(1, [], h=[0.3], cd=cd)
        return S.ground_probability(S.evolve(0.5, self.sched, dt=0.001, **kw)[0])

    def test_chebyshev_with_exact_gap_is_exact_for_one_spin(self):
        """Chebyshev coefficients with the exact one-spin gap are exact."""

        def gap(s, g, b):
            """The one-spin gap, used as both ends of the window."""
            return (2 * np.hypot(g, 0.3 * b),) * 2

        cd = NestedCD(1, [], order=1, h=[0.3], coeffs="chebyshev", gap_fn=gap)
        self.assertGreater(self._p1(cd), 0.9999)

    def test_local_coefficients(self):
        """Per-string coefficients are exact for one spin and beat global ones on a chain."""
        self.assertGreater(self._p1(LocalCD(1, [], order=1, h=[0.3])), 0.9999)
        edges, h = [(0, 1, 0.7), (1, 2, -0.4)], [0.2, 0.0, -0.1]
        p = {}
        for name, cd in [
            ("global", NestedCD(3, edges, 1, h=h)),
            ("local", LocalCD(3, edges, 1, h=h)),
        ]:
            S = SmallSystem(3, edges, h=h, cd=cd)
            p[name] = S.ground_probability(S.evolve(0.5, self.sched, dt=0.001)[0])
        self.assertGreater(p["local"], p["global"])

    def test_floquet_modulation_approaches_first_order_cd(self):
        """Fast quadrature modulation reproduces first-order CD for one spin."""
        cd = NestedCD(1, [], order=1, h=[0.3])
        self.assertGreater(self._p1(cd, floquet_f=100.0), 0.999)


class CoreEngine(unittest.TestCase):
    """The OC-CCS core engine with CD strings against the exact small-system simulator."""

    def test_single_core_matches_small_system(self):
        """One core holding the whole lattice reproduces the exact anneal, with and without CD."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        lat = ring_lattice(6, seed=2)
        edges = [(a, b, float(J)) for a, b, J in lat.edges]
        sched = linear_schedule()
        for cd in (None, NestedCD(6, edges, order=2), LocalCD(6, edges, order=1)):
            S = SmallSystem(6, edges, cd=cd)
            C_exact = S.correlations(S.evolve(1.0, sched, dt=0.005)[0])
            drv = CoreDriver(lat, cd, 1.0, 0.005, sched)
            C = evolve_cores_cd_batch(drv, [(list(range(6)), edges)], device=device)[0]
            self.assertLess(np.abs(C - C_exact).max(), 1e-5)  # ~4e-6: two ground-state solvers


if __name__ == "__main__":
    unittest.main()
