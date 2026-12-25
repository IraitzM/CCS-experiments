"""GPU/CUDA implementation of blocked MPS-CCS using PyTorch.

This mirrors :class:`css_experiments.mps_ccs.MPSCCS` but stores MPS tensors on
the selected torch device and compresses star MPOs with a direct left-to-right
SVD sweep.  It supports complex64 (default) or complex128 amplitudes, the same schedules, partitions
and star assignment as the CPU implementation, and optional Gram-matrix based
compression for speed experiments.
"""
from __future__ import annotations
import math
import time
import numpy as np

from .mps_ccs import (MPS, MPSCCS, block_intra_unitary, block_field_phase,
                      assign_stars, optimize_block_order)
from .core import gamma_beta


def _get_torch():
    import torch
    return torch


class TorchMPS:
    """Mixed-canonical MPS with tensors of shape ``(Dl, d, Dr)`` on a device."""

    def __init__(self, tensors, center=0, device=None):
        torch = _get_torch()
        if device is None:
            device = tensors[0].device
        self.device = torch.device(device)
        self.A = [t.to(self.device).contiguous() for t in tensors]
        self.c = int(center)
        self.L = len(self.A)

    @classmethod
    def product_plus_x(cls, dims, device, dtype=None):
        torch = _get_torch()
        dev = torch.device(device)
        dtype = dtype or torch.complex64
        tensors = []
        for d in dims:
            a = torch.zeros((1, d, 1), dtype=dtype, device=dev)
            a[0, 0, 0] = 1.0
            tensors.append(a)
        return cls(tensors, center=0, device=dev)

    def copy(self):
        return TorchMPS([a.clone() for a in self.A], self.c, self.device)

    def norm_center(self):
        torch = _get_torch()
        c = self.c
        nrm = torch.linalg.vector_norm(self.A[c])
        if nrm.item() > 0:
            self.A[c] = self.A[c] / nrm
        return float(nrm.item())

    def state_norm_sq(self):
        torch = _get_torch()
        return float((self.A[self.c].abs() ** 2).sum().item())

    def move_center(self, target):
        torch = _get_torch()
        L = self.L
        while self.c < target:
            k = self.c
            A = self.A[k]
            Dl, d, Dr = A.shape
            Q, R = torch.linalg.qr(A.reshape(Dl * d, Dr), mode="reduced")
            self.A[k] = Q.reshape(Dl, d, Q.shape[1]).contiguous()
            self.A[k + 1] = torch.tensordot(R, self.A[k + 1],
                                           dims=([1], [0])).contiguous()
            self.c += 1
        while self.c > target:
            k = self.c
            A = self.A[k]
            Dl, d, Dr = A.shape
            M = A.reshape(Dl, d * Dr)
            Q2, R2 = torch.linalg.qr(M.conj().T, mode="reduced")
            Q = Q2.conj().T
            X = R2.conj().T
            kk = Q.shape[0]
            self.A[k] = Q.reshape(kk, d, Dr).contiguous()
            self.A[k - 1] = torch.tensordot(self.A[k - 1], X,
                                            dims=([2], [0])).contiguous()
            self.c -= 1

    def canonicalize(self, target=0):
        torch = _get_torch()
        for k in range(0, target):
            A = self.A[k]
            Dl, d, Dr = A.shape
            Q, R = torch.linalg.qr(A.reshape(Dl * d, Dr), mode="reduced")
            self.A[k] = Q.reshape(Dl, d, Q.shape[1]).contiguous()
            self.A[k + 1] = torch.tensordot(R, self.A[k + 1],
                                           dims=([1], [0])).contiguous()
        for k in range(self.L - 1, target, -1):
            A = self.A[k]
            Dl, d, Dr = A.shape
            M = A.reshape(Dl, d * Dr)
            Q2, R2 = torch.linalg.qr(M.conj().T, mode="reduced")
            Q = Q2.conj().T
            X = R2.conj().T
            kk = Q.shape[0]
            self.A[k] = Q.reshape(kk, d, Dr).contiguous()
            self.A[k - 1] = torch.tensordot(self.A[k - 1], X,
                                            dims=([2], [0])).contiguous()
        self.c = target


def _truncation_keep(s, chi, trunc_tol, torch):
    """Smallest kk <= chi whose discarded squared weight is <= trunc_tol."""
    s2 = s * s
    total = s2.sum()
    if float(total.item()) <= 0.0:
        return 1
    # tail[j] = sum_{i >= j} s_i^2
    tail = torch.flip(torch.cumsum(torch.flip(s2, [0]), 0), [0])
    n = s.shape[0]
    # find first j >= 1 with tail[j] <= trunc_tol * total
    sup = torch.nonzero(tail <= trunc_tol * total, as_tuple=False)
    if sup.numel() > 0:
        j = int(sup[0].item())
        # j == 0 only possible for total == 0, protected above
        keep = max(1, j)
    else:
        keep = n
    return max(1, min(int(chi), int(keep), n))


def _svd_truncated(M, chi, trunc_tol, method="svd"):
    """Return U, s, Vh of M truncated according to the CCS convention."""
    torch = _get_torch()
    if method == "svd":
        U, s, Vh = torch.linalg.svd(M, full_matrices=False)
        kk = _truncation_keep(s, chi, trunc_tol, torch)
        return U[:, :kk], s[:kk], Vh[:kk, :]
    if method == "eigh":
        m, n = M.shape
        if m >= n:
            G = M.conj().T @ M
            ev, V = torch.linalg.eigh(G)
            ev = torch.flip(ev, [0])
            V = torch.flip(V, [1])
            s = torch.sqrt(torch.clamp(ev, min=0.0))
            kk = _truncation_keep(s, chi, trunc_tol, torch)
            s = s[:kk]
            Vk = V[:, :kk]
            U = (M @ Vk) / torch.clamp(s, min=1e-30)[None, :]
            Vh = Vk.conj().T
        else:
            G = M @ M.conj().T
            ev, U = torch.linalg.eigh(G)
            ev = torch.flip(ev, [0])
            U = torch.flip(U, [1])
            s = torch.sqrt(torch.clamp(ev, min=0.0))
            kk = _truncation_keep(s, chi, trunc_tol, torch)
            s = s[:kk]
            Uk = U[:, :kk]
            Vh = (Uk.conj().T @ M) / torch.clamp(s, min=1e-30)[:, None]
            U = Uk
        return U.contiguous(), s.contiguous(), Vh.contiguous()
    raise ValueError(f"unknown svd method: {method}")


class MPSCCSTorch(MPSCCS):
    """MPS-CCS evolved on a torch device (CUDA recommended)."""

    def __init__(self, partition, lattice, chi=128, trunc_tol=1e-7,
                 optimize_order=True, order_fixed=False, verbose=False,
                 device=None, svd_method="svd", compress_mode="sweep",
                 order_seed=0, precision="float32"):
        torch = _get_torch()
        self.cdtype = {"float32": torch.complex64, "float64": torch.complex128}[precision]
        super().__init__(partition, lattice, chi=chi, trunc_tol=trunc_tol,
                         optimize_order=optimize_order, order_fixed=order_fixed,
                         verbose=verbose, order_seed=order_seed)
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.svd_method = svd_method
        if compress_mode not in ("sweep", "direct"):
            raise ValueError(f"unknown compress_mode: {compress_mode}")
        self.compress_mode = compress_mode
        self._embed_cache = {}
        self._star_meta = [self._prepare_star_meta(s) for s in self.stars]

    # -- local operator construction ----------------------------------------
    def _embed_cache_key(self, d, bit):
        return (d, bit)

    def _indices_for_bit(self, d, bit):
        key = (d, bit)
        if key not in self._embed_cache:
            torch = _get_torch()
            states = torch.arange(d, device=self.device)
            mask = 1 << bit
            base = states & ~mask
            bval = (states >> bit) & 1
            self._embed_cache[key] = (states, base, bval, mask)
        return self._embed_cache[key]

    def _embed_gate(self, d, bit, G):
        """Embed a 2x2 gate G into a d x d local operator on device."""
        torch = _get_torch()
        states, base, bval, mask = self._indices_for_bit(d, bit)
        M = torch.zeros((d, d), dtype=self.cdtype, device=self.device)
        g0 = G[0].to(self.device)
        g1 = G[1].to(self.device)
        M[base, states] = g0[bval]
        M[base | mask, states] = g1[bval]
        return M

    def _projector_pair(self, d, bit):
        torch = _get_torch()
        Gp = torch.full((2, 2), 0.5, dtype=self.cdtype,
                        device=self.device)
        Gm = torch.tensor([[0.5, -0.5], [-0.5, 0.5]],
                          dtype=self.cdtype, device=self.device)
        return self._embed_gate(d, bit, Gp), self._embed_gate(d, bit, Gm)

    def _prepare_star_meta(self, star):
        torch = _get_torch()
        l, r = star["l"], star["r"]
        bc = star["center_block"]
        cl = star["center_local"]
        by_block = {}
        for q, bit, J in star["neighbors"]:
            by_block.setdefault(int(q), []).append((int(bit), float(J)))
        blocks = []
        for k in range(l, r + 1):
            d = self.part.dims[k]
            if k == bc:
                blocks.append(("center", d, cl, None))
            elif k in by_block:
                blocks.append(("neighbors", d, None, by_block[k]))
            else:
                blocks.append(("identity", d, None, None))
        return {"l": l, "r": r, "bc": bc,
                "blocks": blocks,
                "proj": self._projector_pair(self.part.dims[bc], cl)}

    def _star_matrices(self, meta, B, dt, imaginary=False, tau=None):
        torch = _get_torch()
        dev = self.device
        Mplus = []
        Mminus = []
        for kind, d, _, nbrs in meta["blocks"]:
            if kind == "center":
                Mp, Mm = meta["proj"]
                Mplus.append(Mp)
                Mminus.append(Mm)
            elif kind == "neighbors":
                Mp = torch.eye(d, dtype=self.cdtype, device=dev)
                Mm = torch.eye(d, dtype=self.cdtype, device=dev)
                for bit, J in nbrs:
                    if imaginary:
                        alpha = 2.0 * math.pi * B * J * tau
                        ch = math.cosh(alpha)
                        sh = math.sinh(alpha)
                        Gp = torch.tensor([[ch, -sh], [-sh, ch]],
                                          dtype=self.cdtype, device=dev)
                        Gm = torch.tensor([[ch, sh], [sh, ch]],
                                          dtype=self.cdtype, device=dev)
                    else:
                        theta = 2.0 * math.pi * B * J * dt
                        c = math.cos(theta)
                        s = math.sin(theta)
                        Gp = torch.tensor([[c, -1j * s], [-1j * s, c]],
                                          dtype=self.cdtype, device=dev)
                        Gm = torch.tensor([[c, 1j * s], [1j * s, c]],
                                          dtype=self.cdtype, device=dev)
                    Mp = self._embed_gate(d, bit, Gp) @ Mp
                    Mm = self._embed_gate(d, bit, Gm) @ Mm
                Mplus.append(Mp)
                Mminus.append(Mm)
            else:
                Mplus.append(None)
                Mminus.append(None)
        return Mplus, Mminus

    def _apply_local_ops(self, mps, ops, kind="matrix"):
        torch = _get_torch()
        if kind == "field":
            for k, ph in enumerate(ops):
                mps.A[k] = (mps.A[k] * ph.to(self.device)[None, :, None]).contiguous()
        else:
            for k, U in enumerate(ops):
                U = U.to(self.device)
                A = mps.A[k]
                mps.A[k] = torch.einsum("oi,lir->lor", U, A).contiguous()

    def _field_ops(self, gamma, dt_half, imaginary=False, tau=None):
        torch = _get_torch()
        ops = []
        for k, blk in enumerate(self.part.blocks):
            ph = block_field_phase(len(blk), gamma, dt_half,
                                   imaginary=imaginary, tau=tau)
            ops.append(torch.as_tensor(ph, dtype=self.cdtype, device=self.device))
        return ops

    def _intra_ops(self, B, dt, imaginary=False, tau=None):
        torch = _get_torch()
        ops = []
        for k in range(self.part.L):
            U = block_intra_unitary(len(self.part.blocks[k]), self.intra[k],
                                    B, dt, imaginary=imaginary, tau=tau)
            ops.append(torch.as_tensor(U, dtype=self.cdtype,
                                       device=self.device))
        return ops

    # -- star MPO application ----------------------------------------------
    def _apply_star(self, mps, meta, B, dt, imaginary=False, tau=None,
                    normalize=True):
        torch = _get_torch()
        l, r = meta["l"], meta["r"]
        mps.move_center(l)
        Mplus, Mminus = self._star_matrices(meta, B, dt, imaginary=imaginary,
                                            tau=tau)
        new = []
        for idx, k in enumerate(range(l, r + 1)):
            A = mps.A[k]
            Dl, d, Dr = A.shape
            Mp = Mplus[idx]
            Mm = Mminus[idx]
            if Mp is None:
                Bp = A
                Bm = A
            else:
                Bp = torch.einsum("oi,lir->lor", Mp, A).contiguous()
                Bm = torch.einsum("oi,lir->lor", Mm, A).contiguous()
            if k == l:
                # Interleave the sigma channel with the old right bond index,
                # matching the CPU MPO contraction layout.
                An = torch.stack([Bp, Bm], dim=-1).reshape(Dl, d, Dr * 2)
            elif k == r:
                An = torch.stack([Bp, Bm], dim=1).reshape(Dl * 2, d, Dr)
            else:
                An = torch.zeros((Dl * 2, d, Dr * 2), dtype=self.cdtype,
                                 device=self.device)
                An[0::2, :, 0::2] = Bp
                An[1::2, :, 1::2] = Bm
            new.append(An.contiguous())
        mps.A[l:r + 1] = new

        if self.compress_mode == "direct":
            # Direct left-to-right SVD sweep compresses bonds l..r-1 and
            # leaves the orthogonality centre at r.
            for k in range(l, r):
                A = mps.A[k]
                Dl, d, Dr = A.shape
                M = A.reshape(Dl * d, Dr)
                U, s, Vh = _svd_truncated(M, self.chi, self.trunc_tol,
                                          method=self.svd_method)
                kk = s.shape[0]
                mps.A[k] = U.reshape(Dl, d, kk).contiguous()
                X = (s[:, None] * Vh).contiguous()
                mps.A[k + 1] = torch.tensordot(X, mps.A[k + 1],
                                               dims=([1], [0])).contiguous()
            mps.c = r
        else:
            # Same two-pass sweep as the CPU implementation: left-canonicalise
            # the affected span with QR, then compress right-to-left with SVD,
            # leaving the orthogonality centre at l - 1 (or 0).
            for k in range(l, r):
                A = mps.A[k]
                Dl, d, Dr = A.shape
                Q, R = torch.linalg.qr(A.reshape(Dl * d, Dr), mode="reduced")
                mps.A[k] = Q.reshape(Dl, d, Q.shape[1]).contiguous()
                mps.A[k + 1] = torch.tensordot(R, mps.A[k + 1],
                                               dims=([1], [0])).contiguous()
            for k in range(r, l - 1, -1):
                A = mps.A[k]
                Dl, d, Dr = A.shape
                M = A.reshape(Dl, d * Dr)
                U, s, Vh = _svd_truncated(M, self.chi, self.trunc_tol,
                                          method=self.svd_method)
                kk = s.shape[0]
                mps.A[k] = Vh.reshape(kk, d, Dr).contiguous()
                X = (U * s[None, :]).contiguous()
                if k > 0:
                    mps.A[k - 1] = torch.tensordot(mps.A[k - 1], X,
                                                   dims=([2], [0])).contiguous()
            mps.c = l - 1 if l > 0 else 0
        if normalize:
            mps.norm_center()

    # -- evolution ---------------------------------------------------------
    def initial_state(self, gamma0, beta0, steps=60, tau=0.005,
                      order="reverse"):
        mps = TorchMPS.product_plus_x(self.part.dims, self.device, self.cdtype)
        for step in range(steps):
            ops = self._field_ops(gamma0, 0.0, imaginary=True, tau=tau)
            self._apply_local_ops(mps, ops, kind="field")
            ops = self._intra_ops(beta0, 0.0, imaginary=True, tau=tau)
            self._apply_local_ops(mps, ops, kind="matrix")
            mps.canonicalize(0)
            mps.norm_center()
            if order == "reverse":
                stars = self._star_meta[::-1] if (step % 2 == 0) else self._star_meta
            elif order == "forward":
                stars = self._star_meta if (step % 2 == 0) else self._star_meta[::-1]
            else:
                stars = self._star_meta
            for meta in stars:
                self._apply_star(mps, meta, beta0, 0.0, imaginary=True,
                                 tau=tau, normalize=True)
            ops = self._field_ops(gamma0, 0.0, imaginary=True, tau=tau)
            self._apply_local_ops(mps, ops, kind="field")
            mps.canonicalize(0)
            mps.norm_center()
        return mps

    def evolve(self, ta, sched, dt_override=None, imag_steps=60, tau=0.005,
               imag_order="reverse", start_from_imag=True, seed_state=None,
               reverse_first=True):
        gamma0, beta0 = gamma_beta(0.0, sched)
        if seed_state is not None:
            mps = seed_state.copy()
        elif start_from_imag:
            t0 = time.time()
            mps = self.initial_state(gamma0, beta0, steps=imag_steps, tau=tau,
                                     order=imag_order)
            if self.verbose:
                print(f"  imaginary init {imag_steps}x{tau} ns: {time.time()-t0:.1f}s", flush=True)
        else:
            mps = TorchMPS.product_plus_x(self.part.dims, self.device, self.cdtype)
        if dt_override is not None:
            n = int(round(ta / dt_override))
            intervals = [(k * dt_override, (k + 1) * dt_override, dt_override)
                         for k in range(n)]
        else:
            intervals = self.time_steps(ta)
        t0 = time.time()
        count = 0
        for idx, (tstart, tend, dt) in enumerate(intervals):
            tmid = 0.5 * (tstart + tend)
            gamma, beta = gamma_beta(tmid / ta, sched)
            if gamma == 0.0:
                break
            ops = self._field_ops(gamma, dt)
            self._apply_local_ops(mps, ops, kind="field")
            ops = self._intra_ops(beta, dt)
            self._apply_local_ops(mps, ops, kind="matrix")
            rev = (idx % 2 == 0) if reverse_first else (idx % 2 == 1)
            stars = self._star_meta[::-1] if rev else self._star_meta
            for meta in stars:
                self._apply_star(mps, meta, beta, dt, normalize=True)
            ops = self._field_ops(gamma, dt)
            self._apply_local_ops(mps, ops, kind="field")
            count += 1
            if self.verbose and (idx + 1) % 25 == 0:
                maxb = max(a.shape[0] for a in mps.A)
                print(f"  step {idx+1}/{len(intervals)} t={tend:.3f} "
                      f"({time.time()-t0:.1f}s) chi={maxb}", flush=True)
        if self.verbose:
            print(f"  real evolution {count} nonzero intervals: {time.time()-t0:.1f}s", flush=True)
        return mps

    def correlations(self, mps, use_double=True):
        """Compute all spin-spin correlations on the torch device."""
        torch = _get_torch()
        dtype = torch.complex128 if use_double else torch.complex64
        A = [a.detach().to(dtype=dtype).contiguous() for a in mps.A]
        L = self.part.L
        dims = self.part.dims
        dev = A[0].device

        Lenv = [None] * (L + 1)
        Renv = [None] * (L + 1)
        Lenv[0] = torch.ones((1, 1), dtype=dtype, device=dev)
        for k in range(L):
            Lenv[k + 1] = self._propagate_id_torch(Lenv[k], A[k])
        Renv[L] = torch.ones((1, 1), dtype=dtype, device=dev)
        for k in range(L - 1, -1, -1):
            Renv[k] = self._propagate_id_right_torch(Renv[k + 1], A[k])

        # Precompute the local bit-flip operator effect on each MPS tensor.
        flips = []
        for k in range(L):
            d = dims[k]
            states = torch.arange(d, device=dev)
            flips.append([A[k].index_select(1, states ^ (1 << p))
                          for p in range(len(self.part.blocks[k]))])

        N = self.part.n_spins()
        C = np.eye(N, dtype=np.float64)
        for a in range(L):
            blk_a = self.part.blocks[a]
            Aconj_a = A[a].conj()
            LA_a = torch.einsum("lm,msq->lsq", Lenv[a], Aconj_a)
            # same-block pairs
            for p in range(len(blk_a)):
                for q in range(p + 1, len(blk_a)):
                    d = dims[a]
                    states = torch.arange(d, device=dev)
                    perm = states ^ (1 << p) ^ (1 << q)
                    Aop = A[a].index_select(1, perm)
                    M = torch.einsum("lsr,lsq->rq", Aop, LA_a)
                    val = (M * Renv[a + 1]).sum()
                    sa, sb = blk_a[p], blk_a[q]
                    C[sa, sb] = C[sb, sa] = float(val.real.item())
            # cross-block pairs
            for p in range(len(blk_a)):
                M = torch.einsum("lsr,lsq->rq", flips[a][p], LA_a)
                for b in range(a + 1, L):
                    Ab = A[b]
                    LA_b = torch.einsum("lm,msq->lsq", M, Ab.conj())
                    blk_b = self.part.blocks[b]
                    for q in range(len(blk_b)):
                        Nmat = torch.einsum("lsr,lsq->rq", flips[b][q], LA_b)
                        val = (Nmat * Renv[b + 1]).sum()
                        sa, sb = blk_a[p], blk_b[q]
                        C[sa, sb] = C[sb, sa] = float(val.real.item())
                    if b < L - 1:
                        M = torch.einsum("lsr,lsq->rq", Ab, LA_b)
        np.fill_diagonal(C, 1.0)
        return C

    @staticmethod
    def _propagate_id_torch(M, A):
        torch = _get_torch()
        LA = torch.einsum("lm,msq->lsq", M, A.conj())
        return torch.einsum("lsr,lsq->rq", A, LA)

    @staticmethod
    def _propagate_id_right_torch(Rnext, A):
        torch = _get_torch()
        AR = torch.einsum("lsr,rq->lsq", A, Rnext)
        return torch.einsum("lsq,msq->lm", AR, A.conj())


def run_mps_ccs_gpu(bench, seed=0, ta=20, chi=128, trunc_tol=1e-7,
                    imag_steps=60, tau=0.005, verbose=True, partition=None,
                    optimize_order=True, fixed_order=False, start_from_imag=True,
                    seed_state=None, return_mps=False, device=None,
                    svd_method="svd", compress_mode="sweep", order_seed=0,
                    precision="float32", dt_scale=1.0):
    from .data import load_lattice, DATA
    from .core import load_schedule
    lat = load_lattice(bench, seed)
    sched = load_schedule(str(DATA / "ADV1.csv"))
    if partition is None:
        from .mps_ccs import build_partition
        partition = build_partition(bench, seed=seed)
    sim = MPSCCSTorch(partition, lat, chi=chi, trunc_tol=trunc_tol,
                      optimize_order=optimize_order, order_fixed=fixed_order,
                      verbose=verbose, device=device, svd_method=svd_method,
                      compress_mode=compress_mode, order_seed=order_seed,
                      precision=precision)
    sim.dt_scale = dt_scale
    mps = sim.evolve(ta, sched, imag_steps=imag_steps, tau=tau,
                     start_from_imag=start_from_imag, seed_state=seed_state)
    C = sim.correlations(mps)
    if return_mps:
        return C, mps, sim
    return C
