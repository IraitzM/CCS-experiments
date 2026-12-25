"""CD-assisted anneals on the full 64-spin cylinder with OC-CCS (isolated bath).

For each seed and variant we reconstruct all correlations, take the energy
E = sum_ij J_ij C_ij of the classical problem and compare it with the exact ground-state
energy E_0 (min-sum over the 8 rings). The bare variant is also scored against the
MPS reference, which cross-checks this engine against the Table 3 reproduction.

    uv run python scripts/cd_occcs_full.py --q 12 --seeds 0 1 2 3 4
"""
import argparse, json, time
from pathlib import Path
import numpy as np
from css_experiments.cd import NestedCD, LocalCD
from css_experiments.occcs_cd import compute_local_matrices_cd, cylinder_ground_energy
from css_experiments.occcs import reconstruct, relative_error
from css_experiments.core import load_schedule
from css_experiments.data import DATA, load_lattice, load_reference
from css_experiments.lattices import cylinder_regions

VARIANTS = {
    "bare": lambda lat: (None, 1),
    "var-1": lambda lat: (NestedCD(lat.n, lat.edges, order=1), 1),
    "var-3": lambda lat: (NestedCD(lat.n, lat.edges, order=3), 1),
    "local-1": lambda lat: (LocalCD(lat.n, lat.edges, order=1), 1),
    "local-2": lambda lat: (LocalCD(lat.n, lat.edges, order=2), 4),
    "local-3": lambda lat: (LocalCD(lat.n, lat.edges, order=3), 4),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", type=int, default=12)
    ap.add_argument("--ta", type=float, default=2.0)
    ap.add_argument("--dt", type=float, default=0.005)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--out", default="results/cd/occcs_cylinder.jsonl")
    a = ap.parse_args()
    sched = load_schedule(str(DATA / "ADV1.csv"))
    regions = cylinder_regions(a.q)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if Path(a.out).exists():
        for l in open(a.out):
            r = json.loads(l)
            done.add((r["seed"], r["variant"], r["q"], r["ta"]))
    for seed in a.seeds:
        lat = load_lattice("cylinder", seed)
        e0 = cylinder_ground_energy(lat)
        for name in a.variants:
            if (seed, name, a.q, a.ta) in done:
                continue
            t0 = time.time()
            cd, stride = VARIANTS[name](lat)
            res = compute_local_matrices_cd(lat, regions, a.ta, a.dt, sched, cd=cd,
                                            weight_stride=stride)
            row = dict(seed=seed, variant=name, q=a.q, ta=a.ta, e0=e0,
                       nterms=getattr(cd, "nterms", None), time=time.time() - t0)
            for m in ("inverse", "log", "linear"):
                C, ok = reconstruct([(l, c) for l, c, _ in res], [w for *_, w in res], lat.n, m)
                if C is None:
                    row[m] = None
                    continue
                E = float(sum(J * C[int(i), int(j)] for i, j, J in lat.edges))
                row[m] = dict(energy=E, resid=(E - e0) / abs(e0), pd=bool(ok))
                if name == "bare" and a.ta in (2.0, 7.0, 20.0):
                    row[m]["err_vs_mps"] = 100 * relative_error(C, load_reference("cylinder", int(a.ta), seed))
            print(json.dumps(row), flush=True)
            with open(a.out, "a") as f:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
