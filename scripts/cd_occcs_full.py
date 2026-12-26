"""CD-assisted anneals on the full 64-spin cylinder with OC-CCS (isolated bath).

For each seed and variant we reconstruct all correlations, take the energy
E = sum_ij J_ij C_ij of the classical problem and compare it with the exact ground-state
energy E_0 (min-sum over the 8 rings). The bare variant is also scored against the
MPS reference, which cross-checks this engine against the Table 3 reproduction.

    uv run python scripts/cd_occcs_full.py --q 12 --seeds 0 1 2 3 4
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any

from css_experiments.cd import build_cd
from css_experiments.data import load_adv1, load_lattice, load_reference
from css_experiments.lattices import cylinder_regions
from css_experiments.occcs import reconstruct, relative_error
from css_experiments.occcs_cd import compute_local_matrices_cd, cylinder_ground_energy

VARIANTS = ["bare", "var-1", "var-3", "local-1", "local-2", "local-3"]
# CD weights of the large per-string expansions are evaluated every 4th step
WEIGHT_STRIDE = {"local-2": 4, "local-3": 4}


def done_runs(path: Path) -> set[tuple]:
    """(seed, variant, q, ta) of the rows already in the output file."""
    if not path.exists():
        return set()
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {(r["seed"], r["variant"], r["q"], r["ta"]) for r in rows}


def main() -> None:
    """Run every missing (seed, variant) pair and append one JSON row per run."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", type=int, default=12)
    ap.add_argument("--ta", type=float, default=2.0)
    ap.add_argument("--dt", type=float, default=0.005)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--variants", nargs="+", default=VARIANTS)
    ap.add_argument("--out", default="results/cd/occcs_cylinder.jsonl")
    a = ap.parse_args()
    sched = load_adv1()
    regions = cylinder_regions(a.q)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = done_runs(out)
    for seed in a.seeds:
        lat = load_lattice("cylinder", seed)
        e0 = cylinder_ground_energy(lat)
        for name in a.variants:
            if (seed, name, a.q, a.ta) in done:
                continue
            t0 = time.time()
            cd = build_cd(name, lat.n, lat.edges)
            res = compute_local_matrices_cd(
                lat, regions, a.ta, a.dt, sched, cd=cd, weight_stride=WEIGHT_STRIDE.get(name, 1)
            )
            row: dict[str, Any] = {
                "seed": seed,
                "variant": name,
                "q": a.q,
                "ta": a.ta,
                "e0": e0,
                "nterms": getattr(cd, "nterms", None),
                "time": time.time() - t0,
            }
            for m in ("inverse", "log", "linear"):
                C, ok = reconstruct([(lab, c) for lab, c, _ in res], [w for *_, w in res], lat.n, m)
                if C is None:
                    row[m] = None
                    continue
                E = lat.energy(C)
                rec = {"energy": E, "resid": (E - e0) / abs(e0), "pd": ok}
                if name == "bare" and a.ta in (2.0, 7.0, 20.0):
                    ref = load_reference("cylinder", int(a.ta), seed)
                    rec["err_vs_mps"] = 100 * relative_error(C, ref)
                row[m] = rec
            print(json.dumps(row), flush=True)
            with out.open("a") as f:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
