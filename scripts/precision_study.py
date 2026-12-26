"""Where does single precision go wrong in MPS-CCS? Step-by-step diagnostics.

Runs one MPS-CCS anneal on the GPU and records, at checkpoints along the anneal,
the full correlation matrix, the spin-flip parity <prod X>, the norm lost in
each star step and the truncated weight. Comparing a float32 run with a float64
run of the same settings shows when and how the two separate.

    uv run python scripts/precision_study.py --bench cylinder --ta 20 --chi 32 --precision float32
    uv run python scripts/precision_study.py --bench cylinder --ta 20 --chi 32 --precision float64

Output: results/precision/<bench>_<ta>ns_chi<chi>_<precision>[_<variant>]_seed<s>.npz

The diagnostics hook into the engine by wrapping three functions: the truncated
SVD (to add up the discarded weight), torch's QR and SVD (to optionally run them
in float64, ``--factor64``) and ``TorchMPS.norm_center`` (to add up the norm lost).
"""

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

import css_experiments.mps_ccs_torch as mt
from css_experiments.core import gamma_beta
from css_experiments.data import load_adv1, load_lattice, load_reference
from css_experiments.mps_ccs import build_partition
from css_experiments.occcs import relative_error

ROOT = Path(__file__).resolve().parents[1]
STATS = {"trunc": 0.0, "svds": 0, "normloss": 0.0}
OPTIONS: dict = {"driver": None, "factor64": False}
_orig_svd_truncated = mt._svd_truncated
_orig_qr = torch.linalg.qr
_orig_svd = torch.linalg.svd
_orig_norm_center = mt.TorchMPS.norm_center


def _svd_logged(M: torch.Tensor, chi: int, trunc_tol: float, method: str = "svd"):
    """Truncated SVD that also accumulates the discarded weight."""
    if method != "svd":
        return _orig_svd_truncated(M, chi, trunc_tol, method)
    U, s, Vh = torch.linalg.svd(M, full_matrices=False, driver=OPTIONS["driver"])
    kk = mt._truncation_keep(s, chi, trunc_tol)
    s2 = s.double() ** 2
    STATS["trunc"] += float((s2[kk:].sum() / s2.sum()).item())
    STATS["svds"] += 1
    return U[:, :kk], s[:kk], Vh[:kk, :]


def _qr64(A: torch.Tensor, mode: str = "reduced"):
    """QR, in float64 for complex64 input when ``--factor64`` is on."""
    if OPTIONS["factor64"] and A.dtype == torch.complex64:
        Q, R = _orig_qr(A.to(torch.complex128), mode=mode)
        return Q.to(torch.complex64), R.to(torch.complex64)
    return _orig_qr(A, mode=mode)


def _svd64(A: torch.Tensor, full_matrices: bool = True, driver: str | None = None):
    """SVD, in float64 for complex64 input when ``--factor64`` is on."""
    if OPTIONS["factor64"] and A.dtype == torch.complex64:
        U, s, Vh = _orig_svd(A.to(torch.complex128), full_matrices=full_matrices, driver=driver)
        return U.to(torch.complex64), s.to(torch.float32), Vh.to(torch.complex64)
    return _orig_svd(A, full_matrices=full_matrices, driver=driver)


def _norm_center_logged(self: mt.TorchMPS) -> float:
    """``TorchMPS.norm_center`` that also accumulates ``|1 - norm^2|``."""
    n = _orig_norm_center(self)
    STATS["normloss"] += abs(1.0 - n * n)
    return n


def install_hooks(driver: str | None, factor64: bool) -> None:
    """Wrap the engine's SVD, torch's factorisations and the normalisation step."""
    OPTIONS.update(driver=driver, factor64=factor64)
    mt._svd_truncated = _svd_logged
    torch.linalg.qr = _qr64
    torch.linalg.svd = _svd64
    mt.TorchMPS.norm_center = _norm_center_logged


def contract(mps: mt.TorchMPS, signed: bool) -> float:
    """``<psi|psi>``, or the spin-flip parity ``<prod_i X_i>`` with ``signed``, in float64.

    In the X basis each block state carries the sign (-1)^popcount.
    """
    E = torch.ones((1, 1), dtype=torch.complex128, device=mps.device)
    for A in mps.A:
        A = A.to(torch.complex128)
        B = A
        if signed:
            signs = [(-1) ** bin(i).count("1") for i in range(A.shape[1])]
            B = A * torch.tensor(signs, dtype=torch.complex128, device=mps.device)[None, :, None]
        E = torch.einsum("lm,lsr,msq->rq", E, A.conj(), B)
    return float(E.real.item())


def main() -> None:
    """Run one diagnosed anneal and save the checkpoints."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="cylinder")
    ap.add_argument("--ta", type=int, default=20)
    ap.add_argument("--chi", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--precision", default="float32")
    ap.add_argument("--trunc-tol", type=float, default=1e-7)
    ap.add_argument("--checkpoints", type=int, default=20)
    ap.add_argument(
        "--recanon-every",
        type=int,
        default=0,
        help="re-canonicalise the whole MPS every k intervals (0: never)",
    )
    ap.add_argument(
        "--factor64",
        action="store_true",
        help="float32 amplitudes, but every QR and SVD done in float64",
    )
    ap.add_argument(
        "--svd-driver",
        default=None,
        choices=[None, "gesvd", "gesvdj", "gesvda"],
        help="cuSOLVER SVD driver (default: PyTorch's choice, gesvdj on CUDA)",
    )
    ap.add_argument("--variant", default="")
    a = ap.parse_args()
    install_hooks(a.svd_driver, a.factor64)
    sched = load_adv1()
    sim = mt.MPSCCSTorch(
        build_partition(a.bench, seed=a.seed),
        load_lattice(a.bench, a.seed),
        chi=a.chi,
        trunc_tol=a.trunc_tol,
        precision=a.precision,
        svd_method="svd",
    )
    ref = load_reference(a.bench, a.ta, a.seed)

    t0 = time.time()
    mps = sim.initial_state(*gamma_beta(0.0, sched), steps=60, tau=0.005)
    intervals = sim.time_steps(a.ta)
    marks = set(np.linspace(0, len(intervals) - 1, a.checkpoints).round().astype(int))
    rec = {k: [] for k in ("s", "t", "corr", "parity", "norm_err", "trunc", "maxchi", "normloss")}
    for idx, (tstart, tend, dt) in enumerate(intervals):
        s = 0.5 * (tstart + tend) / a.ta
        gamma, beta = gamma_beta(s, sched)
        if gamma != 0.0:
            sim.step(mps, s, gamma, beta, dt, reverse=idx % 2 == 0)
            if a.recanon_every and (idx + 1) % a.recanon_every == 0:
                mps.canonicalize(0)
                mps.norm_center()
        if idx in marks or gamma == 0.0:
            C = sim.correlations(mps)
            rec["s"].append(tend / a.ta)
            rec["t"].append(tend)
            rec["corr"].append(C[np.triu_indices(len(C), 1)])
            rec["parity"].append(contract(mps, signed=True))
            rec["norm_err"].append(abs(1 - contract(mps, signed=False)))
            rec["trunc"].append(STATS["trunc"])
            rec["normloss"].append(STATS["normloss"])
            rec["maxchi"].append(max(A.shape[0] for A in mps.A))
            print(
                f"s={tend / a.ta:.3f} parity={rec['parity'][-1]:+.6f} "
                f"norm_err={rec['norm_err'][-1]:.2e} trunc={STATS['trunc']:.3e} "
                f"normloss={STATS['normloss']:.3e} chi={rec['maxchi'][-1]} "
                f"({time.time() - t0:.0f}s)",
                flush=True,
            )
        if gamma == 0.0:
            break
    err = 100 * relative_error(sim.correlations(mps), ref)
    print(f"final error vs reference: {err:.3f}%  time {time.time() - t0:.0f}s")
    out = ROOT / "results" / "precision"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.bench}_{a.ta}ns_chi{a.chi}_{a.precision}" + (f"_{a.variant}" if a.variant else "")
    arrays: dict[str, Any] = {k: np.array(v) for k, v in rec.items()}
    np.savez(out / f"{tag}_seed{a.seed}.npz", err=err, time=time.time() - t0, **arrays)


if __name__ == "__main__":
    main()
