"""Collect results/mps/*/*/seed*.npz into a markdown table (mean over seeds).

uv run python scripts/mps_summary.py > results/mps/summary.md
"""

import sys
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results" / "mps"


def main(root: str | Path = RESULTS) -> None:
    """Print one table row per run folder."""
    print("| Benchmark | Run | Seeds | Errors (%) | Mean error | Mean time | Device |")
    print("|---|---|---|---|---|---|---|")
    for d in sorted(p for p in Path(root).glob("*/*") if p.is_dir()):
        files = sorted(d.glob("seed*.npz"))
        if not files:
            continue
        z = [np.load(f) for f in files]
        errs = [float(x["err"]) for x in z]
        seeds = ",".join(str(int(f.stem[4:])) for f in files)
        dev = "; ".join(sorted({str(x["device"]) for x in z}))
        print(
            f"| {d.parent.name.replace('_', ' ')} | {d.name} | {seeds} | "
            f"{', '.join(f'{e:.2f}' for e in errs)} | {np.mean(errs):.2f}% | "
            f"{np.mean([float(x['time']) for x in z]):.0f} s | {dev} |"
        )


if __name__ == "__main__":
    main(*sys.argv[1:2])
