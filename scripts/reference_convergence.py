"""How converged is the MPS reference itself? Error budget, line 1.

The Zenodo record ships the reference correlations at a ladder of bond dimensions.
For each benchmark we measure eps(chi) = ||C_chi - C_top|| / ||C_top|| against the
largest chi, fit a power law eps ~ a chi^-p to the upper rungs, and extrapolate
the distance between the top rung and chi -> infinity. Seeds are treated
separately; we report the mean and the spread.

    uv run python scripts/reference_convergence.py
"""

import json
from pathlib import Path

import numpy as np

from css_experiments.data import BENCH, CORRS_FILE, load_qpu, mps_reference_dir
from css_experiments.occcs import relative_distance

ROOT = Path(__file__).resolve().parents[1]


def rel(a: np.ndarray, b: np.ndarray) -> float:
    """Distance of ``a`` from ``b`` in percent of the norm of ``b``."""
    return relative_distance(a, b, b)


def ladder(bench: str, ta: int) -> dict[int, np.ndarray]:
    """Reference correlations of all seeds at every finite rung, by bond dimension."""
    out = {}
    for p in mps_reference_dir(bench, ta).glob("chi*"):
        f = p / CORRS_FILE
        if f.exists():
            C = np.load(f)["corrs"]
            if np.isfinite(C).all():
                out[int(p.name[3:])] = C
    return dict(sorted(out.items()))


def top_tail(steps: dict[int, list[float]], chis: list[int], s: int) -> float:
    """Extrapolated distance of the top rung from chi -> infinity for one seed.

    Fits eps(chi) ~ a chi^p, measured against the top rung, on the three rungs below
    it; the top's own distance is then about eps(c2) (top / c2)^p for the last rung c2.
    """
    top, c2 = chis[-1], chis[-2]
    x = np.log(np.array(chis[-4:-1], float))
    y = np.log(np.maximum([steps[c][s] for c in chis[-4:-1]], 1e-6))
    p, _ = np.polyfit(x, y, 1)
    return steps[c2][s] * (top / c2) ** p if p < 0 else np.nan


def main() -> None:
    """Measure every benchmark and write results/budget/reference_convergence.json."""
    rows = []
    for bench in ("cylinder", "diamond", "dimer"):
        for ta, chiref in BENCH[bench]["refs"].items():
            L = ladder(bench, ta)
            chis = list(L)
            top = chis[-1]
            n = min(len(L[c]) for c in chis[-4:])
            # distance of the rungs below the top from the top, per seed
            steps = {c: [rel(L[c][s], L[top][s]) for s in range(n)] for c in chis[-4:-1]}
            tails = [top_tail(steps, chis, s) for s in range(n)]
            try:
                q = load_qpu(bench, ta)
                qpu = [rel(q[s], L[chiref][s]) for s in range(min(20, len(q)))]
            except FileNotFoundError:
                qpu = []
            row = {
                "bench": bench,
                "ta": ta,
                "chis": chis,
                "top": top,
                "ref_used": chiref,
                "seeds": n,
                "step_errors": {str(c): float(np.mean(v)) for c, v in steps.items()},
                "top_tail_mean": float(np.nanmean(tails)),
                "top_tail_max": float(np.nanmax(tails)),
                "qpu_vs_ref": float(np.mean(qpu)) if qpu else None,
            }
            rows.append(row)
            print(
                f"{bench:8s} {ta:2d} ns  ladder ..{chis[-4:]}  "
                + "  ".join(f"eps({c})={np.mean(v):.2f}%" for c, v in steps.items())
                + f"  extrapolated error of chi{top}: {row['top_tail_mean']:.2f}% "
                f"(max {row['top_tail_max']:.2f}%)"
                + (f"  QPU-ref {row['qpu_vs_ref']:.2f}%" if qpu else "")
            )
    out = ROOT / "results" / "budget"
    out.mkdir(parents=True, exist_ok=True)
    (out / "reference_convergence.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
