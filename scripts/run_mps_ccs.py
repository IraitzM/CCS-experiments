"""Run MPS-CCS (CPU numpy or GPU torch backend) and store one file per run.

Example:
    uv run python scripts/run_mps_ccs.py --bench cylinder --ta 2 --chi 128 --seeds 0 1 2 3 4

Each run lands in results/mps/<bench>_<ta>ns/chi<chi>[_order<k>]/seed<NN>.npz with the
relative error, wall time, device and upper-triangular correlations. Existing files are
skipped, so several processes (or machines) can share the work and interrupted jobs resume.
Collect everything with scripts/mps_summary.py.
"""
import argparse, os, platform, time
from pathlib import Path
import numpy as np
from css_experiments.data import load_reference
from css_experiments.occcs import relative_error

ROOT = Path(__file__).resolve().parents[1]


def run_dir(bench, ta, chi, order_seed, outdir, precision="float32", dt_scale=1.0):
    tag = (f"chi{chi}" + (f"_order{order_seed}" if order_seed else "")
           + ("_f64" if precision == "float64" else "")
           + (f"_dt{dt_scale:g}" if dt_scale != 1.0 else ""))
    return Path(outdir) / f"{bench}_{ta}ns" / tag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, choices=["cylinder", "diamond", "dimer"])
    ap.add_argument("--ta", type=int, required=True, choices=[2, 7, 20])
    ap.add_argument("--chi", type=int, default=128)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--backend", default="gpu", choices=["cpu", "gpu"])
    ap.add_argument("--order-seed", type=int, default=0,
                    help="random seed of the block-order and star-assignment heuristics")
    ap.add_argument("--precision", default="float32", choices=["float32", "float64"],
                    help="amplitude precision of the GPU backend")
    ap.add_argument("--dt-scale", type=float, default=1.0,
                    help="scale every step of the paper's time grid (GPU backend)")
    ap.add_argument("--outdir", default=str(ROOT / "results" / "mps"))
    a = ap.parse_args()
    d = run_dir(a.bench, a.ta, a.chi, a.order_seed, a.outdir, a.precision, a.dt_scale)
    d.mkdir(parents=True, exist_ok=True)
    for seed in a.seeds:
        path = d / f"seed{seed:02d}.npz"
        if path.exists():
            print(f"{path} exists, skipping", flush=True)
            continue
        t0 = time.time()
        if a.backend == "gpu":
            import torch
            from css_experiments.mps_ccs_torch import run_mps_ccs_gpu
            device = torch.cuda.get_device_name(0)
            C = run_mps_ccs_gpu(a.bench, seed=seed, ta=a.ta, chi=a.chi,
                                order_seed=a.order_seed, verbose=True,
                                precision=a.precision, dt_scale=a.dt_scale)
        else:
            from css_experiments.mps_ccs import run_mps_ccs
            device = platform.processor() or "cpu"
            C = run_mps_ccs(a.bench, seed=seed, ta=a.ta, chi=a.chi,
                            order_seed=a.order_seed, verbose=True)
        dt = time.time() - t0
        iu = np.triu_indices(C.shape[0], 1)
        err = relative_error(C, load_reference(a.bench, a.ta, seed)) * 100.0
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, err=err, time=dt, corrs=C[iu], backend=a.backend, device=device,
                 chi=a.chi, order_seed=a.order_seed, precision=a.precision,
                 dt_scale=a.dt_scale)
        os.replace(tmp, path)
        print(f"{a.bench} {a.ta}ns chi={a.chi} order={a.order_seed} seed {seed}: "
              f"error {err:.4f}% in {dt:.0f}s on {device}", flush=True)


if __name__ == "__main__":
    main()
