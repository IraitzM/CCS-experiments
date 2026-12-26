"""Exact study of nested-commutator CD terms on small slices of the benchmark instances.

For each slice (a connected subgraph of a real instance) and anneal time we
compare the bare anneal (order 0) with CD orders 1-3 and record:
ground-state probability, residual energy, the largest half-cut entanglement
along the anneal, and the correlation error against the bare-anneal result.

Usage: uv run python scripts/cd_small_study.py --n 12 --benches cylinder dimer diamond
"""

import argparse
import json
import time
from collections import deque
from pathlib import Path

from css_experiments.cd import SmallSystem
from css_experiments.data import load_adv1, load_lattice
from css_experiments.lattices import Lattice
from css_experiments.occcs import relative_error


def connected_slice(lat: Lattice, n: int, start: int = 0) -> list[tuple[int, int, float]]:
    """Edges of the first ``n`` spins reached by breadth-first search, relabelled 0..n-1."""
    nb = lat.neighbours()
    seen, q = [start], deque([start])
    while q and len(seen) < n:
        a = q.popleft()
        for b in sorted(nb[a]):
            if b not in seen and len(seen) < n:
                seen.append(b)
                q.append(b)
    idx = {s: k for k, s in enumerate(seen)}
    return [(idx[a], idx[b], J) for a, b, J in lat.edges if a in idx and b in idx]


def main() -> None:
    """Run every slice, anneal time and CD order, and save the rows as JSON."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--benches", nargs="+", default=["cylinder", "dimer", "diamond"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--tas", nargs="+", type=float, default=[2, 7, 20])
    ap.add_argument("--orders", nargs="+", type=int, default=[0, 1, 2, 3])
    ap.add_argument("--out", default="results/cd/small_study.json")
    a = ap.parse_args()
    sched = load_adv1()
    rows = []
    for bench in a.benches:
        for seed in a.seeds:
            edges = connected_slice(load_lattice(bench, seed), a.n)
            systems = {o: SmallSystem(a.n, edges, order=o) for o in a.orders}
            for ta in a.tas:
                dt = 0.005 if ta <= 7 else 0.01
                C_bare = None
                for o in a.orders:
                    S = systems[o]
                    t0 = time.time()
                    psi, obs = S.evolve(
                        ta,
                        sched,
                        dt=dt,
                        observe=lambda p, S=S: S.entanglement(p, a.n // 2),
                        every=max(1, round(ta / dt / 50)),
                    )
                    C = S.correlations(psi)
                    if o == 0:
                        C_bare = C
                    e0 = S.ground_energy()
                    row = {
                        "bench": bench,
                        "seed": seed,
                        "n": a.n,
                        "ta": ta,
                        "order": o,
                        "p_gs": S.ground_probability(psi),
                        "resid": (S.problem_energy(psi) - e0) / abs(e0),
                        "s_max": max(v for _, v in obs),
                        "corr_change": relative_error(C, C_bare)
                        if o and C_bare is not None
                        else 0.0,
                        "time": time.time() - t0,
                    }
                    rows.append(row)
                    print(json.dumps(row), flush=True)
    Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
