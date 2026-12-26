"""Run MPS-CCS (on a CUDA GPU or the CPU) and store one file per run.

Example:
    uv run python scripts/run_mps_ccs.py --bench cylinder --ta 2 --chi 128 --seeds 0 1 2 3 4

Each run lands in results/mps/<bench>_<ta>ns/chi<chi>[_order<k>]/seed<NN>.npz with the
relative error, wall time, device and upper-triangular correlations. Existing files are
skipped, so several processes (or machines) can share the work and interrupted jobs resume.
Collect everything with scripts/mps_summary.py.
"""

import argparse
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch

from css_experiments.data import load_reference
from css_experiments.mps_ccs_torch import run_mps_ccs
from css_experiments.occcs import relative_error

ROOT = Path(__file__).resolve().parents[1]


def run_dir(
    bench: str,
    ta: int,
    chi: int,
    order_seed: int,
    outdir: str | Path,
    precision: str = "float32",
    dt_scale: float = 1.0,
    svd: str = "auto",
) -> Path:
    """Output folder of one run configuration.

    Older float32 results (plain "chi128" and so on) used PyTorch's default
    solver; runs with the QR-based driver are tagged "_gesvd".
    """
    if svd == "auto":
        svd = "gesvd" if precision == "float32" else "svd"
    tag = (
        f"chi{chi}"
        + (f"_order{order_seed}" if order_seed else "")
        + ("_f64" if precision == "float64" else "")
        + (f"_dt{dt_scale:g}" if dt_scale != 1.0 else "")
        + (f"_{svd}" if svd != "svd" else "")
    )
    return Path(outdir) / f"{bench}_{ta}ns" / tag


def main() -> None:
    """Run every requested seed that has no result file yet."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, choices=["cylinder", "diamond", "dimer"])
    ap.add_argument("--ta", type=int, required=True, choices=[2, 7, 20])
    ap.add_argument("--chi", type=int, default=128)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--backend", default="gpu", choices=["cpu", "gpu"])
    ap.add_argument(
        "--order-seed",
        type=int,
        default=0,
        help="random seed of the block-order and star-assignment heuristics",
    )
    ap.add_argument(
        "--precision", default="float32", choices=["float32", "float64"], help="amplitude precision"
    )
    ap.add_argument(
        "--dt-scale", type=float, default=1.0, help="scale every step of the paper's time grid"
    )
    ap.add_argument(
        "--svd",
        default="auto",
        choices=["auto", "svd", "gesvd", "gesvdj", "gesvda"],
        help="cuSOLVER SVD driver. auto: gesvd in float32, PyTorch's choice in "
        "float64. svd: always PyTorch's choice (gesvdj, which drifts in float32)",
    )
    ap.add_argument("--outdir", default=str(ROOT / "results" / "mps"))
    a = ap.parse_args()
    d = run_dir(a.bench, a.ta, a.chi, a.order_seed, a.outdir, a.precision, a.dt_scale, a.svd)
    d.mkdir(parents=True, exist_ok=True)
    gpu = a.backend == "gpu"
    device = torch.cuda.get_device_name(0) if gpu else (platform.processor() or "cpu")
    for seed in a.seeds:
        path = d / f"seed{seed:02d}.npz"
        if path.exists():
            print(f"{path} exists, skipping", flush=True)
            continue
        t0 = time.time()
        C = run_mps_ccs(
            a.bench,
            seed=seed,
            ta=a.ta,
            chi=a.chi,
            order_seed=a.order_seed,
            verbose=True,
            precision=a.precision,
            dt_scale=a.dt_scale,
            svd_method=a.svd,
            device="cuda" if gpu else "cpu",
        )
        dt = time.time() - t0
        err = relative_error(C, load_reference(a.bench, a.ta, seed)) * 100.0
        tmp = path.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            err=err,
            time=dt,
            corrs=C[np.triu_indices(C.shape[0], 1)],
            backend=a.backend,
            device=device,
            chi=a.chi,
            order_seed=a.order_seed,
            precision=a.precision,
            dt_scale=a.dt_scale,
            svd=a.svd,
        )
        os.replace(tmp, path)
        print(
            f"{a.bench} {a.ta}ns chi={a.chi} order={a.order_seed} seed {seed}: "
            f"error {err:.4f}% in {dt:.0f}s on {device}",
            flush=True,
        )


if __name__ == "__main__":
    main()
