"""Assemble the MPS-CCS error budget at chi = 128 from the saved runs.

Every source is measured the same way: the distance between two correlation
vectors that differ only in that source, divided by the norm of the reference,
so each line reads in the units of eps_C. The lines don't add up to the total
(errors of different origin partly cancel), but they show which source dominates.

    uv run python scripts/error_budget.py          # writes results/budget/budget.md and .json

Runs used (instance seeds present in all the needed folders):
    precision   chi128_gesvd (float32)     vs chi128_f64
    old driver  chi128 (float32, gesvdj)   vs chi128_f64
    time step   chi128_gesvd               vs chi128_dt0.5_gesvd   (f64 pair if that's what exists)
    truncation  chi128_gesvd               vs chi256_gesvd         (f64 pair if that's what exists)
    ordering    spread of eps_C over chi128_gesvd and chi128_order{1..4}_gesvd
    reference   extrapolated chi error of the reference (scripts/reference_convergence.py)
"""

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from css_experiments.data import load_qpu, load_reference
from css_experiments.occcs import relative_distance

ROOT = Path(__file__).resolve().parents[1]
MPS = ROOT / "results" / "mps"
BENCHES = [("cylinder", 2), ("cylinder", 7), ("cylinder", 20), ("diamond", 20), ("dimer", 20)]


def corrs(bench: str, ta: int, run: str, seed: int) -> np.ndarray | None:
    """Correlations of one saved run, or None if it wasn't run."""
    f = MPS / f"{bench}_{ta}ns" / run / f"seed{seed:02d}.npz"
    return np.load(f)["corrs"] if f.exists() else None


def to_reference(c: np.ndarray, bench: str, ta: int, seed: int) -> float:
    """Distance of correlations ``c`` from the reference, in percent of its norm."""
    ref = load_reference(bench, ta, seed)
    return relative_distance(c, ref, ref)


def eps(bench: str, ta: int, seeds: Iterable[int], *runs: str) -> list[float]:
    """Distance from the reference per seed, using the first of ``runs`` that exists."""
    out = []
    for s in seeds:
        c = next((c for r in runs if (c := corrs(bench, ta, r, s)) is not None), None)
        if c is not None:
            out.append(to_reference(c, bench, ta, s))
    return out


def pair(bench: str, ta: int, run_a: str, run_b: str, seeds: Iterable[int]) -> list[float]:
    """Distance between two runs per seed, where both exist."""
    out = []
    for s in seeds:
        a, b = corrs(bench, ta, run_a, s), corrs(bench, ta, run_b, s)
        if a is not None and b is not None:
            out.append(relative_distance(a, b, load_reference(bench, ta, s)))
    return out


def qpu_pair(bench: str, ta: int, seeds: Iterable[int]) -> list[float]:
    """Distance between the Advantage1 and Advantage2 correlations, where both exist."""
    try:
        a1, a2 = load_qpu(bench, ta, adv="adv1"), load_qpu(bench, ta, adv="adv2")
    except FileNotFoundError:
        return []
    n = min(len(a1), len(a2))
    return [relative_distance(a1[s], a2[s], load_reference(bench, ta, s)) for s in seeds if s < n]


def ordering_spread(bench: str, ta: int, seeds: Iterable[int]) -> list[float]:
    """Standard deviation of eps_C over the block-order seeds, per instance with 3 or more."""
    runs = ["chi128_gesvd"] + [f"chi128_order{k}_gesvd" for k in (1, 2, 3, 4)]
    out = []
    for s in seeds:
        e = [x for r in runs for x in eps(bench, ta, [s], r)]
        if len(e) >= 3:
            out.append(float(np.std(e, ddof=1)))
    return out


def fmt(v: float | list[float] | None) -> str:
    """Mean over seeds with the seed count, or "not run"."""
    if v is None or (isinstance(v, list) and not v):
        return "not run"
    if isinstance(v, list):
        return f"{np.mean(v):.2f}" + (f" ({len(v)} seeds)" if len(v) > 1 else "")
    return f"{v:.2f}"


COLUMNS = [
    ("eps_C, chi 128", "total"),
    ("eps_C, chi 256", "total_chi256"),
    ("truncation (128 vs 256)", "truncation"),
    ("grid change (halved)", "timestep"),
    ("ordering (std over 5)", "ordering"),
    ("precision (float32 gesvd vs float64)", "precision"),
    ("old driver (gesvdj vs float64)", "old_driver"),
    ("reference (extrapolated)", "reference"),
    ("QPU vs reference", "qpu"),
    ("Advantage1 vs Advantage2 (20 seeds)", "qpu_adv1_adv2"),
]


def main(seeds: Iterable[int] = range(5)) -> None:
    """Compute every budget line for every benchmark and write the table and JSON."""
    seeds = list(seeds)
    refconv = {
        (r["bench"], r["ta"]): r
        for r in json.loads(
            (ROOT / "results" / "budget" / "reference_convergence.json").read_text()
        )
    }
    rows: list[dict[str, Any]] = []
    for bench, ta in BENCHES:
        # float32 with gesvd matches float64 to ~0.1 points (docs/05-validation.md), so take
        # whichever chi = 128 run exists, preferring float64. The QPU uses the same seeds as
        # the simulations, so the columns compare like for like.
        qpu = [to_reference(load_qpu(bench, ta, s), bench, ta, s) for s in seeds]
        rows.append(
            {
                "bench": bench,
                "ta": ta,
                "total": eps(bench, ta, seeds, "chi128_f64", "chi128_gesvd"),
                "total_chi256": eps(bench, ta, seeds, "chi256_gesvd"),
                "precision": pair(bench, ta, "chi128_gesvd", "chi128_f64", seeds),
                "old_driver": pair(bench, ta, "chi128", "chi128_f64", seeds),
                "timestep": pair(bench, ta, "chi128_gesvd", "chi128_dt0.5_gesvd", seeds)
                or pair(bench, ta, "chi128_f64", "chi128_f64_dt0.5", seeds),
                "truncation": pair(bench, ta, "chi128_gesvd", "chi256_gesvd", seeds)
                or pair(bench, ta, "chi128_f64", "chi256_f64", seeds),
                "timestep_quarter": pair(
                    bench, ta, "chi128_dt0.5_gesvd", "chi128_dt0.25_gesvd", seeds
                ),
                "timestep_chi256": pair(bench, ta, "chi256_gesvd", "chi256_dt0.5_gesvd", seeds),
                "ordering": ordering_spread(bench, ta, seeds),
                "reference": refconv[(bench, ta)]["top_tail_mean"],
                "qpu": float(np.mean(qpu)),
                "qpu_adv1_adv2": qpu_pair(bench, ta, range(20)),
            }
        )
    lines = [
        "# MPS-CCS error budget at chi = 128",
        "",
        "Distances in percent of the reference norm, the units of eps_C. Seed counts in brackets "
        "when more than one.",
        "",
        "| Benchmark | " + " | ".join(head for head, _ in COLUMNS) + " |",
        "|---" * (len(COLUMNS) + 1) + "|",
    ]
    for r in rows:
        cells = " | ".join(fmt(r[key]) for _, key in COLUMNS)
        lines.append(f"| {r['bench']} {r['ta']} ns | {cells} |")
    out = ROOT / "results" / "budget"
    out.mkdir(parents=True, exist_ok=True)
    (out / "budget.md").write_text("\n".join(lines) + "\n")
    (out / "budget.json").write_text(json.dumps(rows, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
