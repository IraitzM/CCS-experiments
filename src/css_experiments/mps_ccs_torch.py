"""Blocked MPS-CCS evolved with PyTorch, on a CUDA device or the CPU.

MPS tensors live on the selected torch device and star MPOs are compressed with
SVD sweeps. Amplitudes are complex64 (default) or complex128. Partitions, block
order, star assignment and time grid come from :mod:`css_experiments.mps_ccs`.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch

from .core import Schedule, gamma_beta
from .data import load_adv1, load_lattice
from .lattices import Lattice
from .mps_ccs import MPSCCS, Partition, block_field_phase, block_intra_unitary, build_partition

TwoBranch = list[torch.Tensor | None]


class TorchMPS:
    """Mixed-canonical MPS with tensors of shape ``(Dl, d, Dr)`` on a device."""

    def __init__(
        self,
        tensors: Sequence[torch.Tensor],
        center: int = 0,
        device: torch.device | str | None = None,
    ) -> None:
        """Move the tensors to ``device`` (default: that of the first tensor)."""
        self.device = torch.device(device if device is not None else tensors[0].device)
        self.A = [t.to(self.device).contiguous() for t in tensors]
        self.c = center
        self.L = len(self.A)

    @classmethod
    def product_plus_x(
        cls, dims: Sequence[int], device: torch.device | str, dtype: torch.dtype | None = None
    ) -> TorchMPS:
        """Product state with every spin along +X (state 0 of each block in the X basis)."""
        dev = torch.device(device)
        tensors = []
        for d in dims:
            a = torch.zeros((1, d, 1), dtype=dtype or torch.complex64, device=dev)
            a[0, 0, 0] = 1.0
            tensors.append(a)
        return cls(tensors, center=0, device=dev)

    def copy(self) -> TorchMPS:
        """Deep copy."""
        return TorchMPS([a.clone() for a in self.A], self.c, self.device)

    def norm_center(self) -> float:
        """Normalise the orthogonality centre; return the norm it had."""
        nrm = torch.linalg.vector_norm(self.A[self.c])
        if nrm.item() > 0:
            self.A[self.c] = self.A[self.c] / nrm
        return float(nrm.item())

    def qr_right(self, k: int) -> None:
        """Left-orthogonalise site ``k`` by QR and absorb ``R`` into site ``k + 1``."""
        Dl, d, Dr = self.A[k].shape
        Q, R = torch.linalg.qr(self.A[k].reshape(Dl * d, Dr), mode="reduced")
        self.A[k] = Q.reshape(Dl, d, Q.shape[1]).contiguous()
        self.A[k + 1] = torch.tensordot(R, self.A[k + 1], dims=([1], [0])).contiguous()

    def qr_left(self, k: int) -> None:
        """Right-orthogonalise site ``k`` by QR and absorb the factor into site ``k - 1``."""
        Dl, d, Dr = self.A[k].shape
        Q2, R2 = torch.linalg.qr(self.A[k].reshape(Dl, d * Dr).conj().T, mode="reduced")
        Q = Q2.conj().T
        self.A[k] = Q.reshape(Q.shape[0], d, Dr).contiguous()
        self.A[k - 1] = torch.tensordot(self.A[k - 1], R2.conj().T, dims=([2], [0])).contiguous()

    def move_center(self, target: int) -> None:
        """Shift the orthogonality centre to site ``target``."""
        while self.c < target:
            self.qr_right(self.c)
            self.c += 1
        while self.c > target:
            self.qr_left(self.c)
            self.c -= 1

    def canonicalize(self, target: int = 0) -> None:
        """Bring the whole chain to mixed-canonical form with centre ``target``."""
        for k in range(target):
            self.qr_right(k)
        for k in range(self.L - 1, target, -1):
            self.qr_left(k)
        self.c = target


def _truncation_keep(s: torch.Tensor, chi: int, trunc_tol: float) -> int:
    """Smallest kk <= chi whose discarded squared weight is <= trunc_tol."""
    s2 = s * s
    total = s2.sum()
    if float(total.item()) <= 0.0:
        return 1
    # tail[j] = sum_{i >= j} s_i^2; keep the first j with tail[j] <= trunc_tol * total
    tail = torch.flip(torch.cumsum(torch.flip(s2, [0]), 0), [0])
    n = s.shape[0]
    sup = torch.nonzero(tail <= trunc_tol * total, as_tuple=False)
    keep = max(1, int(sup[0].item())) if sup.numel() > 0 else n
    return max(1, min(chi, keep, n))


def _svd_eigh(
    M: torch.Tensor, chi: int, trunc_tol: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Truncated SVD from the eigendecomposition of the smaller Gram matrix (speed tests)."""
    if M.shape[0] < M.shape[1]:
        U, s, Vh = _svd_eigh(M.conj().T, chi, trunc_tol)
        return Vh.conj().T.contiguous(), s, U.conj().T.contiguous()
    ev, V = torch.linalg.eigh(M.conj().T @ M)
    s = torch.sqrt(torch.clamp(torch.flip(ev, [0]), min=0.0))
    kk = _truncation_keep(s, chi, trunc_tol)
    s = s[:kk]
    Vk = torch.flip(V, [1])[:, :kk]
    U = (M @ Vk) / torch.clamp(s, min=1e-30)[None, :]
    return U.contiguous(), s.contiguous(), Vk.conj().T.contiguous()


def _svd_truncated(
    M: torch.Tensor, chi: int, trunc_tol: float, method: str = "svd"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return U, s, Vh of M truncated according to the CCS convention.

    ``method`` is "auto" (gesvd for complex64 on CUDA, else PyTorch's choice),
    "svd" (PyTorch's choice), a cuSOLVER driver name or "eigh".
    """
    if method == "auto":
        method = "gesvd" if (M.device.type == "cuda" and M.dtype == torch.complex64) else "svd"
    if method == "eigh":
        return _svd_eigh(M, chi, trunc_tol)
    if method not in ("svd", "gesvd", "gesvdj", "gesvda"):
        raise ValueError(f"unknown svd method: {method}")
    # "svd" leaves the cuSOLVER driver to PyTorch, which picks Jacobi (gesvdj)
    # for these sizes. In single precision gesvdj returns singular vectors that
    # are orthogonal only to ~1e-3, against ~3e-5 for the QR-based gesvd, and
    # that error accumulates over thousands of star steps (docs/05-validation.md).
    driver = None if (method == "svd" or M.device.type != "cuda") else method
    U, s, Vh = torch.linalg.svd(M, full_matrices=False, driver=driver)
    kk = _truncation_keep(s, chi, trunc_tol)
    return U[:, :kk], s[:kk], Vh[:kk, :]


class MPSCCSTorch(MPSCCS):
    """MPS-CCS evolved on a torch device (CUDA recommended, CPU supported)."""

    def __init__(
        self,
        partition: Partition,
        lattice: Lattice,
        chi: int = 128,
        trunc_tol: float = 1e-7,
        optimize_order: bool = True,
        order_fixed: bool = False,
        verbose: bool = False,
        device: torch.device | str | None = None,
        svd_method: str = "auto",
        compress_mode: str = "sweep",
        order_seed: int = 0,
        precision: str = "float32",
        dt_scale: float = 1.0,
    ) -> None:
        """Set up the run (see ``MPSCCS``) and the device-side star data.

        ``device`` defaults to CUDA when available. ``compress_mode`` is "sweep" (QR
        then right-to-left SVD, the default) or "direct" (one left-to-right SVD sweep).
        """
        if compress_mode not in ("sweep", "direct"):
            raise ValueError(f"unknown compress_mode: {compress_mode}")
        self.cdtype = {"float32": torch.complex64, "float64": torch.complex128}[precision]
        super().__init__(
            partition,
            lattice,
            chi=chi,
            trunc_tol=trunc_tol,
            optimize_order=optimize_order,
            order_fixed=order_fixed,
            verbose=verbose,
            order_seed=order_seed,
            dt_scale=dt_scale,
        )
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.svd_method = svd_method
        self.compress_mode = compress_mode
        self.observations: list[tuple[float, Any]] = []
        self._embed_cache: dict[tuple[int, int], tuple] = {}
        self._star_meta = [self._prepare_star_meta(s) for s in self.stars]

    # -- local operator construction ----------------------------------------
    def _tensor(self, data) -> torch.Tensor:
        """A tensor of the amplitude dtype on the run's device."""
        return torch.as_tensor(data, dtype=self.cdtype, device=self.device)

    def _eye(self, d: int) -> torch.Tensor:
        """Identity of size ``d`` in the amplitude dtype."""
        return torch.eye(d, dtype=self.cdtype, device=self.device)

    def _indices_for_bit(self, d: int, bit: int) -> tuple:
        """Cached index tensors that embed a one-bit gate in a ``d``-dimensional block."""
        key = (d, bit)
        if key not in self._embed_cache:
            states = torch.arange(d, device=self.device)
            mask = 1 << bit
            self._embed_cache[key] = (states, states & ~mask, (states >> bit) & 1, mask)
        return self._embed_cache[key]

    def _embed_gate(self, d: int, bit: int, G: torch.Tensor) -> torch.Tensor:
        """Embed a 2x2 gate G into a d x d local operator on device."""
        states, base, bval, mask = self._indices_for_bit(d, bit)
        M = torch.zeros((d, d), dtype=self.cdtype, device=self.device)
        M[base, states] = G[0].to(self.device)[bval]
        M[base | mask, states] = G[1].to(self.device)[bval]
        return M

    def _projector_pair(self, d: int, bit: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Projectors ``(1 +- Z)/2`` of one spin (X-basis bit flips) embedded in a block."""
        Gp = torch.full((2, 2), 0.5, dtype=self.cdtype, device=self.device)
        Gm = self._tensor([[0.5, -0.5], [-0.5, 0.5]])
        return self._embed_gate(d, bit, Gp), self._embed_gate(d, bit, Gm)

    def _prepare_star_meta(self, star: dict) -> dict:
        """Per-block roles (centre, neighbours or identity) of one star on the MPS span."""
        l, r = star["l"], star["r"]
        bc = star["center_block"]
        cl = star["center_local"]
        by_block: dict[int, list[tuple[int, float]]] = {}
        for q, bit, J in star["neighbors"]:
            by_block.setdefault(int(q), []).append((int(bit), float(J)))
        blocks: list[tuple[str, int, int | None, list[tuple[int, float]] | None]] = []
        for k in range(l, r + 1):
            d = self.part.dims[k]
            if k == bc:
                blocks.append(("center", d, cl, None))
            elif k in by_block:
                blocks.append(("neighbors", d, None, by_block[k]))
            else:
                blocks.append(("identity", d, None, None))
        return {
            "l": l,
            "r": r,
            "bc": bc,
            "blocks": blocks,
            "proj": self._projector_pair(self.part.dims[bc], cl),
        }

    def _coupling_gates(
        self, B: float, J: float, dt: float, imaginary: bool, tau: float | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """2x2 gates ``exp(-+ i theta X)`` (or ``exp(-+ alpha X)``) for the two star branches."""
        if imaginary:
            assert tau is not None
            alpha = 2.0 * math.pi * B * J * tau
            ch, sh = math.cosh(alpha), math.sinh(alpha)
            return self._tensor([[ch, -sh], [-sh, ch]]), self._tensor([[ch, sh], [sh, ch]])
        theta = 2.0 * math.pi * B * J * dt
        c, s = math.cos(theta), math.sin(theta)
        return (
            self._tensor([[c, -1j * s], [-1j * s, c]]),
            self._tensor([[c, 1j * s], [1j * s, c]]),
        )

    def _star_matrices(
        self, meta: dict, B: float, dt: float, imaginary: bool = False, tau: float | None = None
    ) -> tuple[TwoBranch, TwoBranch]:
        """Block operators of the two branches (centre spin up or down) of one star."""
        Mplus: TwoBranch = []
        Mminus: TwoBranch = []
        for kind, d, _, nbrs in meta["blocks"]:
            if kind == "center":
                Mp, Mm = meta["proj"]
            elif kind == "neighbors":
                Mp, Mm = self._eye(d), self._eye(d)
                for bit, J in nbrs:
                    Gp, Gm = self._coupling_gates(B, J, dt, imaginary, tau)
                    Mp = self._embed_gate(d, bit, Gp) @ Mp
                    Mm = self._embed_gate(d, bit, Gm) @ Mm
            else:
                Mp = Mm = None
            Mplus.append(Mp)
            Mminus.append(Mm)
        return Mplus, Mminus

    def _apply_local_ops(self, mps: TorchMPS, ops: Sequence[torch.Tensor], kind: str = "matrix"):
        """Apply one operator per block: diagonal phases (``kind="field"``) or matrices."""
        if kind == "field":
            for k, ph in enumerate(ops):
                mps.A[k] = (mps.A[k] * ph.to(self.device)[None, :, None]).contiguous()
        else:
            for k, U in enumerate(ops):
                mps.A[k] = torch.einsum("oi,lir->lor", U.to(self.device), mps.A[k]).contiguous()

    def _field_ops(
        self, gamma: float, dt_half: float, imaginary: bool = False, tau: float | None = None
    ) -> list[torch.Tensor]:
        """Diagonal transverse-field phases of every block."""
        return [
            self._tensor(block_field_phase(len(blk), gamma, dt_half, imaginary=imaginary, tau=tau))
            for blk in self.part.blocks
        ]

    def _intra_ops(
        self, B: float, dt: float, imaginary: bool = False, tau: float | None = None
    ) -> list[torch.Tensor]:
        """ZZ steps inside every block."""
        return [
            self._tensor(
                block_intra_unitary(len(blk), self.intra[k], B, dt, imaginary=imaginary, tau=tau)
            )
            for k, blk in enumerate(self.part.blocks)
        ]

    # -- star MPO application ----------------------------------------------
    def _apply_star(
        self,
        mps: TorchMPS,
        meta: dict,
        B: float,
        dt: float,
        imaginary: bool = False,
        tau: float | None = None,
        normalize: bool = True,
    ) -> None:
        """Apply one star (all couplings of one centre spin) and compress."""
        Mplus, Mminus = self._star_matrices(meta, B, dt, imaginary=imaginary, tau=tau)
        self._apply_two_branch(mps, meta["l"], meta["r"], Mplus, Mminus, normalize=normalize)

    def _apply_two_branch(
        self,
        mps: TorchMPS,
        l: int,
        r: int,
        Mplus: TwoBranch,
        Mminus: TwoBranch,
        normalize: bool = True,
    ) -> None:
        """Apply sum_sigma (prod_k M_sigma[k]) over blocks l..r, then compress.

        A star is P_+ (x) U_+ + P_- (x) U_-, and a Pauli rotation exp(-i a P) is
        cos(a) I + (-i sin a) P: both are two-branch operators. ``None`` entries
        are identities on that block in both branches.
        """
        mps.move_center(l)
        new = []
        for idx, k in enumerate(range(l, r + 1)):
            A = mps.A[k]
            Dl, d, Dr = A.shape
            Mp, Mm = Mplus[idx], Mminus[idx]
            if Mp is None or Mm is None:
                Bp = Bm = A
            else:
                Bp = torch.einsum("oi,lir->lor", Mp, A).contiguous()
                Bm = torch.einsum("oi,lir->lor", Mm, A).contiguous()
            if l == r:
                An = Bp + Bm
            elif k == l:
                # Interleave the sigma channel with the old right bond index.
                An = torch.stack([Bp, Bm], dim=-1).reshape(Dl, d, Dr * 2)
            elif k == r:
                An = torch.stack([Bp, Bm], dim=1).reshape(Dl * 2, d, Dr)
            else:
                An = torch.zeros((Dl * 2, d, Dr * 2), dtype=self.cdtype, device=self.device)
                An[0::2, :, 0::2] = Bp
                An[1::2, :, 1::2] = Bm
            new.append(An.contiguous())
        mps.A[l : r + 1] = new
        if self.compress_mode == "direct":
            self._compress_direct(mps, l, r)
        else:
            self._compress_sweep(mps, l, r)
        if normalize:
            mps.norm_center()

    def _compress_direct(self, mps: TorchMPS, l: int, r: int) -> None:
        """Left-to-right SVD sweep over bonds l..r-1; leaves the centre at r."""
        for k in range(l, r):
            Dl, d, Dr = mps.A[k].shape
            U, s, Vh = _svd_truncated(
                mps.A[k].reshape(Dl * d, Dr), self.chi, self.trunc_tol, method=self.svd_method
            )
            mps.A[k] = U.reshape(Dl, d, s.shape[0]).contiguous()
            X = (s[:, None] * Vh).contiguous()
            mps.A[k + 1] = torch.tensordot(X, mps.A[k + 1], dims=([1], [0])).contiguous()
        mps.c = r

    def _compress_sweep(self, mps: TorchMPS, l: int, r: int) -> None:
        """QR left-canonicalisation of l..r-1, then right-to-left SVD compression.

        Leaves the orthogonality centre at l - 1 (or 0).
        """
        for k in range(l, r):
            mps.qr_right(k)
        for k in range(r, l - 1, -1):
            Dl, d, Dr = mps.A[k].shape
            U, s, Vh = _svd_truncated(
                mps.A[k].reshape(Dl, d * Dr), self.chi, self.trunc_tol, method=self.svd_method
            )
            mps.A[k] = Vh.reshape(s.shape[0], d, Dr).contiguous()
            X = (U * s[None, :]).contiguous()
            if k > 0:
                mps.A[k - 1] = torch.tensordot(mps.A[k - 1], X, dims=([2], [0])).contiguous()
        mps.c = l - 1 if l > 0 else 0

    # -- evolution ---------------------------------------------------------
    def _apply_stars(
        self,
        mps: TorchMPS,
        B: float,
        dt: float,
        reverse: bool,
        imaginary: bool = False,
        tau: float | None = None,
    ) -> None:
        """Apply every star once, in MPS order or in reverse order."""
        for meta in self._star_meta[::-1] if reverse else self._star_meta:
            self._apply_star(mps, meta, B, dt, imaginary=imaginary, tau=tau, normalize=True)

    def initial_state(
        self,
        gamma0: float,
        beta0: float,
        steps: int = 60,
        tau: float = 0.005,
        order: str = "reverse",
    ) -> TorchMPS:
        """Ground state at s = 0 by imaginary-time evolution from the +X product state.

        ``order`` sets the star sweep direction per step: "reverse" alternates starting
        in reverse, "forward" alternates starting forward, anything else is always forward.
        """
        mps = TorchMPS.product_plus_x(self.part.dims, self.device, self.cdtype)
        for step in range(steps):
            self._apply_local_ops(mps, self._field_ops(gamma0, 0.0, True, tau), kind="field")
            self._apply_local_ops(mps, self._intra_ops(beta0, 0.0, True, tau), kind="matrix")
            mps.canonicalize(0)
            mps.norm_center()
            reverse = (order == "reverse" and step % 2 == 0) or (
                order == "forward" and step % 2 == 1
            )
            self._apply_stars(mps, beta0, 0.0, reverse, imaginary=True, tau=tau)
            self._apply_local_ops(mps, self._field_ops(gamma0, 0.0, True, tau), kind="field")
            mps.canonicalize(0)
            mps.norm_center()
        return mps

    def _begin_evolution(self, ta: float, sched: Schedule) -> None:
        """Hook called once before the real-time loop (used by the CD subclass)."""

    def step(
        self, mps: TorchMPS, s: float, gamma: float, beta: float, dt: float, reverse: bool
    ) -> None:
        """One real-time step: half field, couplings (intra-block and stars), half field."""
        self._apply_local_ops(mps, self._field_ops(gamma, dt), kind="field")
        self._apply_local_ops(mps, self._intra_ops(beta, dt), kind="matrix")
        self._apply_stars(mps, beta, dt, reverse)
        self._apply_local_ops(mps, self._field_ops(gamma, dt), kind="field")

    def evolve(
        self,
        ta: float,
        sched: Schedule,
        dt_override: float | None = None,
        imag_steps: int = 60,
        tau: float = 0.005,
        imag_order: str = "reverse",
        start_from_imag: bool = True,
        seed_state: TorchMPS | None = None,
        reverse_first: bool = True,
        observe: Callable[[TorchMPS, float], Any] | None = None,
        every: int = 0,
    ) -> TorchMPS:
        """Anneal for ``ta`` ns and return the final MPS.

        The start is ``seed_state``, the imaginary-time ground state at s = 0
        (default) or the +X product state. Star sweeps alternate direction,
        starting in reverse with ``reverse_first``. ``observe(mps, s)`` is called
        every ``every`` intervals if given; its results go to ``self.observations``.
        """
        gamma0, beta0 = gamma_beta(0.0, sched)
        if seed_state is not None:
            mps = seed_state.copy()
        elif start_from_imag:
            t0 = time.time()
            mps = self.initial_state(gamma0, beta0, steps=imag_steps, tau=tau, order=imag_order)
            if self.verbose:
                print(
                    f"  imaginary init {imag_steps}x{tau} ns: {time.time() - t0:.1f}s", flush=True
                )
        else:
            mps = TorchMPS.product_plus_x(self.part.dims, self.device, self.cdtype)
        intervals = self.intervals(ta, dt_override)
        self._begin_evolution(ta, sched)
        self.observations = []
        t0 = time.time()
        count = 0
        for idx, (tstart, tend, dt) in enumerate(intervals):
            s = 0.5 * (tstart + tend) / ta
            gamma, beta = gamma_beta(s, sched)
            if gamma == 0.0:
                break
            self.step(mps, s, gamma, beta, dt, reverse=(idx % 2 == 0) == reverse_first)
            count += 1
            if observe is not None and every and (idx + 1) % every == 0:
                self.observations.append((tend / ta, observe(mps, tend / ta)))
            if self.verbose and (idx + 1) % 25 == 0:
                print(
                    f"  step {idx + 1}/{len(intervals)} t={tend:.3f} "
                    f"({time.time() - t0:.1f}s) chi={max(a.shape[0] for a in mps.A)}",
                    flush=True,
                )
        if self.verbose:
            print(
                f"  real evolution {count} nonzero intervals: {time.time() - t0:.1f}s", flush=True
            )
        return mps

    def correlations(self, mps: TorchMPS, use_double: bool = True) -> np.ndarray:
        """Compute all spin-spin correlations on the torch device."""
        dtype = torch.complex128 if use_double else torch.complex64
        A = [a.detach().to(dtype=dtype).contiguous() for a in mps.A]
        L = self.part.L
        dev = A[0].device
        Lenv: list[torch.Tensor] = [torch.ones((1, 1), dtype=dtype, device=dev)]
        for k in range(L):
            Lenv.append(_propagate_left(Lenv[k], A[k]))
        Renv: list[torch.Tensor] = [torch.ones((1, 1), dtype=dtype, device=dev)]
        for k in range(L - 1, -1, -1):
            Renv.insert(0, _propagate_right(Renv[0], A[k]))
        states = [torch.arange(d, device=dev) for d in self.part.dims]
        # Z on bit p is a bit flip in the X basis: permute the physical index.
        flips = [
            [A[k].index_select(1, states[k] ^ (1 << p)) for p in range(len(self.part.blocks[k]))]
            for k in range(L)
        ]
        C = np.eye(self.part.n_spins(), dtype=np.float64)
        for a in range(L):
            blk_a = self.part.blocks[a]
            LA_a = torch.einsum("lm,msq->lsq", Lenv[a], A[a].conj())
            # same-block pairs
            for p in range(len(blk_a)):
                for q in range(p + 1, len(blk_a)):
                    Aop = A[a].index_select(1, states[a] ^ (1 << p) ^ (1 << q))
                    val = (torch.einsum("lsr,lsq->rq", Aop, LA_a) * Renv[a + 1]).sum()
                    C[blk_a[p], blk_a[q]] = C[blk_a[q], blk_a[p]] = float(val.real.item())
            # cross-block pairs: carry Z_p of block a to the right
            for p in range(len(blk_a)):
                M = torch.einsum("lsr,lsq->rq", flips[a][p], LA_a)
                for b in range(a + 1, L):
                    blk_b = self.part.blocks[b]
                    LA_b = torch.einsum("lm,msq->lsq", M, A[b].conj())
                    for q in range(len(blk_b)):
                        val = (torch.einsum("lsr,lsq->rq", flips[b][q], LA_b) * Renv[b + 1]).sum()
                        C[blk_a[p], blk_b[q]] = C[blk_b[q], blk_a[p]] = float(val.real.item())
                    if b < L - 1:
                        M = torch.einsum("lsr,lsq->rq", A[b], LA_b)
        np.fill_diagonal(C, 1.0)
        return C


def _propagate_left(M: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
    """Carry a left environment through one site with the identity operator."""
    LA = torch.einsum("lm,msq->lsq", M, A.conj())
    return torch.einsum("lsr,lsq->rq", A, LA)


def _propagate_right(Rnext: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
    """Carry a right environment through one site with the identity operator."""
    AR = torch.einsum("lsr,rq->lsq", A, Rnext)
    return torch.einsum("lsq,msq->lm", AR, A.conj())


def run_mps_ccs(
    bench: str,
    seed: int = 0,
    ta: float = 20,
    chi: int = 128,
    trunc_tol: float = 1e-7,
    imag_steps: int = 60,
    tau: float = 0.005,
    verbose: bool = True,
    partition: Partition | None = None,
    optimize_order: bool = True,
    fixed_order: bool = False,
    start_from_imag: bool = True,
    device: str | None = None,
    svd_method: str = "auto",
    compress_mode: str = "sweep",
    order_seed: int = 0,
    precision: str = "float32",
    dt_scale: float = 1.0,
) -> np.ndarray:
    """Run MPS-CCS on one benchmark instance and return its correlation matrix."""
    lat = load_lattice(bench, seed)
    sim = MPSCCSTorch(
        partition if partition is not None else build_partition(bench, seed=seed),
        lat,
        chi=chi,
        trunc_tol=trunc_tol,
        optimize_order=optimize_order,
        order_fixed=fixed_order,
        verbose=verbose,
        device=device,
        svd_method=svd_method,
        compress_mode=compress_mode,
        order_seed=order_seed,
        precision=precision,
        dt_scale=dt_scale,
    )
    mps = sim.evolve(
        ta,
        load_adv1(),
        imag_steps=imag_steps,
        tau=tau,
        start_from_imag=start_from_imag,
    )
    return sim.correlations(mps)
