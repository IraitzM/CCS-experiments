"""Compare counterdiabatic variants exactly on 12-spin slices of the benchmark instances.

Variants:
  bare                 no CD
  var-l                global nested commutators, variational coefficients, order l
  cheb-l               same operators, Chebyshev coefficients (Finzgar et al. PRL 135, 180602)
                       with the window [Delta, omega_max] from a fixed fraction of the local scale
  cheb-oracle-l        Chebyshev with the exact instantaneous gap of the slice
                       (not available at scale)
  local-l              one variational coefficient per Pauli string (Grabarits, Balducci, del Campo)
  floquet-f            first-order CD from modulating Gamma(t) and B(t) in quadrature at f GHz

Usage: OMP_NUM_THREADS=1 uv run python scripts/cd_variants_study.py --workers 6
"""

import argparse
import json
import time
from collections.abc import Callable
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import scipy.sparse.linalg as sla

from cd_small_study import connected_slice
from css_experiments.cd import (
    NestedCD,
    ScheduleFn,
    SmallSystem,
    build_cd,
    schedule_with_derivatives,
)
from css_experiments.data import load_adv1, load_lattice


def oracle_gap_fn(S: SmallSystem, sfun: ScheduleFn, npts: int = 41) -> Callable:
    """Chebyshev window from the exact gap to the first excited state of the same parity.

    Returns ``fn(s, g, b) -> (Delta, omega_max)``, with omega_max the usual local
    scale bound but never below the gap.
    """
    N = 1 << S.n
    flip = np.arange(N) ^ (N - 1)
    grid = np.linspace(0, 1, npts)
    gaps = []
    for s in grid:
        g, b, _, _ = sfun(s)
        vals, vecs = sla.eigsh(g * S.MX + b * S.MZ, k=6, which="SA")
        o = np.argsort(vals)
        vals, vecs = vals[o], vecs[:, o]
        par = [np.vdot(v, v[flip]).real for v in vecs.T]
        same = [k for k in range(1, 6) if np.sign(par[k]) == np.sign(par[0])]
        gaps.append(vals[same[0]] - vals[0] if same else vals[1] - vals[0])
    gaps = np.maximum(np.array(gaps), 1e-3)
    loc = np.zeros(S.n)
    for i, j, J in S.edges:
        loc[i] += abs(J)
        loc[j] += abs(J)
    loc_max = float(loc.max())

    def fn(s: float | None, g: float, b: float) -> tuple[float, float]:
        """Interpolated gap and the matching upper end of the window."""
        d = float(np.interp(s if s is not None else 0.0, grid, gaps))
        return d, max(2.0 * (abs(g) + abs(b) * loc_max), 1.0001 * d)

    return fn


def run_instance(args: tuple) -> list[dict]:
    """Every variant on one (bench, seed) slice; returns one row per variant and anneal time."""
    bench, seed, n, tas, floquet_fs = args
    sched = load_adv1()
    edges = connected_slice(load_lattice(bench, seed), n)
    bare = SmallSystem(n, edges)
    gfn = oracle_gap_fn(bare, schedule_with_derivatives(sched))
    variants = [("bare", None)]
    for kind in ("var", "cheb"):
        variants += [(f"{kind}-{l}", build_cd(f"{kind}-{l}", n, edges)) for l in (1, 2, 3)]
    variants += [
        (f"cheb-oracle-{l}", NestedCD(n, edges, order=l, coeffs="chebyshev", gap_fn=gfn))
        for l in (1, 2, 3)
    ]
    variants += [(f"local-{l}", build_cd(f"local-{l}", n, edges)) for l in (1, 2, 3)]
    rows = []
    e0 = bare.ground_energy()
    for ta in tas:
        runs = [(name, cd, None) for name, cd in variants]
        if ta <= 2:
            runs += [(f"floquet-{f:g}", NestedCD(n, edges, order=1), f) for f in floquet_fs]
        for name, cd, f in runs:
            S = SmallSystem(n, edges, cd=cd)
            t0 = time.time()
            psi, obs = S.evolve(
                ta,
                sched,
                dt=0.005,
                floquet_f=f,
                observe=lambda p, S=S: S.entanglement(p, n // 2),
                every=10,
            )
            rows.append(
                {
                    "bench": bench,
                    "seed": seed,
                    "n": n,
                    "ta": ta,
                    "variant": name,
                    "nterms": getattr(cd, "nterms", None),
                    "p_gs": S.ground_probability(psi),
                    "resid": (S.problem_energy(psi) - e0) / abs(e0),
                    "s_max": max(v for _, v in obs),
                    "time": time.time() - t0,
                }
            )
            print(json.dumps(rows[-1]), flush=True)
    return rows


def main() -> None:
    """Run all slices on a process pool and save the rows as JSON."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--benches", nargs="+", default=["cylinder", "dimer", "diamond"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--tas", nargs="+", type=float, default=[2, 7])
    ap.add_argument("--floquet", nargs="+", type=float, default=[10, 30, 100])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="results/cd/variants_n12.json")
    a = ap.parse_args()
    jobs = [(b, s, a.n, a.tas, a.floquet) for b in a.benches for s in a.seeds]
    with Pool(a.workers) as pool:
        rows = [r for rs in pool.map(run_instance, jobs) for r in rs]
    Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
