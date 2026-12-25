"""Compare counterdiabatic variants exactly on 12-spin slices of the benchmark instances.

Variants:
  bare                 no CD
  var-l                global nested commutators, variational coefficients, order l
  cheb-l               same operators, Chebyshev coefficients (Finzgar et al. PRL 135, 180602)
                       with the window [Delta, omega_max] from a fixed fraction of the local scale
  cheb-oracle-l        Chebyshev with the exact instantaneous gap of the slice (not available at scale)
  local-l              one variational coefficient per Pauli string (Grabarits, Balducci, del Campo)
  floquet-f            first-order CD produced by modulating Gamma(t) and B(t) in quadrature at f GHz

Usage: uv run python scripts/cd_variants_study.py --workers 6
"""
import argparse, json, os, time
from multiprocessing import Pool
import numpy as np


def oracle_gap_fn(S, sfun, npts=41):
    """Exact gap to the first excited state with the ground state's spin-flip parity."""
    import scipy.sparse.linalg as sla
    n, N = S.n, 1 << S.n
    flip = np.arange(N) ^ (N - 1)
    grid = np.linspace(0, 1, npts)
    gaps = []
    for s in grid:
        g, b, _, _ = sfun(s)
        H = g * S.MX + b * S.MZ
        vals, vecs = sla.eigsh(H, k=6, which="SA")
        o = np.argsort(vals); vals, vecs = vals[o], vecs[:, o]
        par = [np.vdot(v, v[flip]).real for v in vecs.T]
        p0 = np.sign(par[0])
        same = [k for k in range(1, 6) if np.sign(par[k]) == p0]
        gaps.append(vals[same[0]] - vals[0] if same else vals[1] - vals[0])
    gaps = np.maximum(np.array(gaps), 1e-3)

    def fn(s, g, b, _S=S):
        d = float(np.interp(s if s is not None else 0.0, grid, gaps))
        return d, max(2.0 * (abs(g) + abs(b) * fn.loc), 1.0001 * d)
    return fn


def run_instance(args):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    bench, seed, n, tas, floquet_fs = args
    from css_experiments.cd import SmallSystem, NestedCD, LocalCD, schedule_with_derivatives
    from css_experiments.core import load_schedule
    from css_experiments.data import DATA, load_lattice
    from cd_small_study import connected_slice
    sched = load_schedule(str(DATA / "ADV1.csv"))
    sfun = schedule_with_derivatives(sched)
    edges = connected_slice(load_lattice(bench, seed), n)
    bare = SmallSystem(n, edges)
    gfn = oracle_gap_fn(bare, sfun)
    variants = [("bare", None)]
    for l in (1, 2, 3):
        variants.append((f"var-{l}", NestedCD(n, edges, order=l)))
    for l in (1, 2, 3):
        variants.append((f"cheb-{l}", NestedCD(n, edges, order=l, coeffs="chebyshev", gap_frac=0.2)))
    for l in (1, 2, 3):
        cd = NestedCD(n, edges, order=l, coeffs="chebyshev", gap_fn=gfn)
        gfn.loc = cd._loc_max
        variants.append((f"cheb-oracle-{l}", cd))
    for l in (1, 2, 3):
        variants.append((f"local-{l}", LocalCD(n, edges, order=l)))
    rows = []
    e0 = bare.ground_energy()
    for ta in tas:
        dt = 0.005
        runs = [(name, cd, None) for name, cd in variants]
        if ta <= 2:
            runs += [(f"floquet-{f:g}", NestedCD(n, edges, order=1), f) for f in floquet_fs]
        for name, cd, f in runs:
            S = SmallSystem(n, edges, cd=cd)
            t0 = time.time()
            psi, obs = S.evolve(ta, sched, dt=dt, floquet_f=f,
                                observe=lambda p: S.entanglement(p, n // 2), every=10)
            rows.append(dict(bench=bench, seed=seed, n=n, ta=ta, variant=name,
                             nterms=getattr(cd, "nterms", None),
                             p_gs=S.ground_probability(psi),
                             resid=(S.problem_energy(psi) - e0) / abs(e0),
                             s_max=max(v for _, v in obs), time=time.time() - t0))
            print(json.dumps(rows[-1]), flush=True)
    return rows


def main():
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
    with open(a.out, "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
