"""Run OC-CCS on one benchmark and store per-seed errors (Table 3 style).

Example (cylinder 2 ns, isolated bath, cores of 16 spins):
    uv run python scripts/run_occcs.py --bench cylinder --ta 2 --dt 0.005 --bath isolated --q 16
Paper settings used for the published table:
    cylinder 7 ns : --ta 7  --dt 0.005 --bath conditional --q 20
    cylinder 20 ns: --ta 20 --dt 0.01  --bath conditional --q 20
    diamond 20 ns : --ta 20 --dt 0.02  --bath conditional --q 24 --seeds 0 1 2 3 4
    dimer 20 ns   : --ta 20 --dt 0.01  --bath conditional --q 20
"""
import argparse, os, time
import numpy as np
from css_experiments.data import load_lattice, load_reference, load_qpu, DATA
from css_experiments.core import load_schedule
from css_experiments.occcs import compute_local_matrices_gpu, analyze, relative_error


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, choices=["cylinder", "diamond", "dimer"])
    ap.add_argument("--ta", type=float, required=True)
    ap.add_argument("--dt", type=float, required=True)
    ap.add_argument("--bath", default="conditional", choices=["isolated", "conditional"])
    ap.add_argument("--q", type=int, required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(20)))
    ap.add_argument("--precision", default="float32", choices=["float32", "float64"])
    ap.add_argument("--mixed-threshold", type=int, default=None,
                    help="float64 for cores smaller than this, float32 for the rest (the paper's scheme)")
    ap.add_argument("--outdir", default="results/occcs")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    sched = load_schedule(str(DATA / "ADV1.csv"))
    tag = (f"{a.bench}_{int(a.ta)}ns_{a.bath}_q{a.q}_dt{a.dt}"
           + ("_f64" if a.precision == "float64" else "")
           + (f"_mixed{a.mixed_threshold}" if a.mixed_threshold else ""))
    path = os.path.join(a.outdir, tag + ".npz")
    errs = {m: [] for m in ("linear", "inverse", "log")}
    pds, qpus, t0 = [], [], time.time()
    for seed in a.seeds:
        lat = load_lattice(a.bench, seed)
        res = compute_local_matrices_gpu(lat, a.ta, a.dt, sched, a.bath, a.q, verbose=False,
                                         precision=a.precision,
                                         mixed_threshold=a.mixed_threshold)
        out = analyze(lat, res)
        ref = load_reference(a.bench, int(a.ta), seed=seed)
        pds.append(out["inverse"][1])
        for m, (C, ok) in out.items():
            errs[m].append(relative_error(C, ref) * 100.0 if C is not None else np.nan)
        qpus.append(relative_error(load_qpu(a.bench, int(a.ta), seed=seed), ref) * 100.0)
        print(f"seed {seed}: " + ", ".join(f"{m} {errs[m][-1]:.4f}%" for m in errs)
              + f", PD {pds[-1]}, QPU {qpus[-1]:.3f}%, {time.time()-t0:.0f}s", flush=True)
        np.savez(path, seeds=np.array(a.seeds[:len(pds)]), pd=np.array(pds),
                 qpu=np.array(qpus), **{k: np.array(v) for k, v in errs.items()})
    print("MEAN " + ", ".join(f"{m} {np.nanmean(v):.4f}%" for m, v in errs.items())
          + f", PD {sum(pds)}/{len(pds)}", flush=True)


if __name__ == "__main__":
    main()
