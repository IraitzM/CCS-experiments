"""MPS-CCS with counterdiabatic (CD) terms.

The CD Hamiltonian is a weighted sum of Pauli strings,
    H_CD(t) = sum_c w_c(t) sum_j c_j X^{x_j} Z^{z_j},
with the components and weights of any object from ``css_experiments.cd``
(``NestedCD`` for nested commutators, global or Chebyshev coefficients,
``LocalCD`` for per-string coefficients). Each string is Hermitian on its own,
Q = c X^x Z^z with Q^2 = |c|^2, so its time step is a Pauli rotation

    exp(-2 pi i dt w Q) = cos(a) I - i sin(a) Q / |c|,     a = 2 pi dt w |c|,

which is a two-branch operator, exactly like a star. Strings inside one block
become a local matrix; strings across blocks reuse the star machinery
(``MPSCCSTorch._apply_two_branch``).

The MPS lives in the X basis: X_i is the diagonal sign (-1)^bit and Z_i flips
the bit. So the string X^x Z^z acts on site i as D^{x_i} F^{z_i}.

Each step is symmetric: half field, half CD (strings in order), couplings
(intra-block and stars), half CD (strings in reverse order), half field. That
makes the splitting second order in dt, which ``tests/test_mps_ccs_cd.py`` checks
against exact evolution.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .cd import CDTerms, ScheduleFn, schedule_with_derivatives
from .core import Schedule
from .lattices import Lattice
from .mps_ccs import Partition
from .mps_ccs_torch import MPSCCSTorch, TorchMPS, TwoBranch

# (component, first block, last block, [(block, operator)], phase c/|c|, |c|)
CDString = tuple[int, int, int, list[tuple[int, torch.Tensor]], complex, float]


class MPSCCSTorchCD(MPSCCSTorch):
    """``MPSCCSTorch`` with the strings of a CD expansion added to every step."""

    def __init__(
        self,
        partition: Partition,
        lattice: Lattice,
        cd: CDTerms | None = None,
        cd_scale: float = 1.0,
        **kw,
    ) -> None:
        """Set up the run as ``MPSCCSTorch`` (``**kw``) and map every CD string onto blocks."""
        super().__init__(partition, lattice, **kw)
        self.cd = cd
        self.cd_scale = cd_scale
        self.strings: list[CDString] = []
        self._sfun: ScheduleFn | None = None
        self._ta = 1.0
        if cd is not None:
            self._prepare_strings(cd)

    # -- string bookkeeping ----------------------------------------------------
    def _site_op(self, d: int, bits_x: int, bits_z: int) -> torch.Tensor:
        """Block operator prod_i D_i^{x_i} F_i^{z_i} as a d x d matrix (X basis)."""
        idx = np.arange(d)
        M = np.zeros((d, d), dtype=np.complex128)
        # F^{z} maps |s> to |s ^ z>; D^{x} multiplies by (-1)^{popcount(out & x)}.
        out = idx ^ bits_z
        M[out, idx] = (-1.0) ** np.array([int(v & bits_x).bit_count() for v in out])
        return self._tensor(M)

    def _prepare_strings(self, cd: CDTerms) -> None:
        """Split every Hermitian string into per-block operators."""
        part = self.part
        for comp, (_, _, P) in enumerate(cd.gauge_components()):
            for x, z, c in zip(P.x.tolist(), P.z.tolist(), P.c.tolist(), strict=True):
                ac = abs(c)
                if ac < 1e-14:
                    continue
                # Hermitian string: c real for even parity, imaginary for odd.
                parity = (int(x) & int(z)).bit_count() & 1
                assert abs(c.real if parity else c.imag) < 1e-9 * ac
                per_block: dict[int, tuple[int, int]] = {}
                for i in range(part.n_spins()):
                    xi, zi = (int(x) >> i) & 1, (int(z) >> i) & 1
                    if xi or zi:
                        k, loc = part.block_of[i], part.local_of[i]
                        bx, bz = per_block.get(k, (0, 0))
                        per_block[k] = (bx | (xi << loc), bz | (zi << loc))
                ks = sorted(per_block)
                ops = [(k, self._site_op(part.dims[k], *per_block[k])) for k in ks]
                # c X^x Z^z = c * (prod over sites of D^x F^z), since different sites
                # commute and on one site X^x Z^z = D^x F^z. So Q/|c| = (c/|c|) prod O_k
                # is Hermitian and squares to the identity.
                self.strings.append((comp, ks[0], ks[-1], ops, c / ac, ac))

    # -- one CD step -------------------------------------------------------------
    def _apply_cd(
        self, mps: TorchMPS, weights: np.ndarray, dt: float, reverse: bool = False
    ) -> None:
        """Apply the rotation of every string for a time ``dt``, in order or reversed."""
        for comp, l, r, ops, phase, ac in self.strings[::-1] if reverse else self.strings:
            a = 2.0 * math.pi * dt * weights[comp] * ac
            if a == 0.0:
                continue
            ca, sa = math.cos(a), math.sin(a)
            if l == r:
                k, O = ops[0]
                U = ca * self._eye(O.shape[0]) - 1j * sa * phase * O
                mps.A[k] = torch.einsum("oi,lir->lor", U, mps.A[k]).contiguous()
                continue
            Mplus: TwoBranch = [None] * (r - l + 1)
            Mminus: TwoBranch = [None] * (r - l + 1)
            for j, (k, O) in enumerate(ops):
                eye = self._eye(O.shape[0])
                Mplus[k - l] = ca * eye if j == 0 else eye
                Mminus[k - l] = (-1j * sa * phase) * O if j == 0 else O
            self._apply_two_branch(mps, l, r, Mplus, Mminus, normalize=True)

    # -- evolution ---------------------------------------------------------------
    def _begin_evolution(self, ta: float, sched: Schedule) -> None:
        """Keep the schedule derivatives that the CD weights need."""
        self._sfun = schedule_with_derivatives(sched)
        self._ta = ta

    def step(
        self, mps: TorchMPS, s: float, gamma: float, beta: float, dt: float, reverse: bool
    ) -> None:
        """Symmetric step: half field, half CD, couplings, half CD reversed, half field."""
        w = None
        if self.cd is not None and self.strings and self.cd_scale != 0.0:
            assert self._sfun is not None
            w = self.cd.gauge_weights(*self._sfun(s), 1.0 / self._ta, s=s) * self.cd_scale
        self._apply_local_ops(mps, self._field_ops(gamma, dt), kind="field")
        if w is not None:
            self._apply_cd(mps, w, 0.5 * dt)
        self._apply_local_ops(mps, self._intra_ops(beta, dt), kind="matrix")
        self._apply_stars(mps, beta, dt, reverse)
        if w is not None:
            self._apply_cd(mps, w, 0.5 * dt, reverse=True)
        self._apply_local_ops(mps, self._field_ops(gamma, dt), kind="field")
