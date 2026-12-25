"""Collect results/mps/*/*/seed*.npz into a markdown table (mean over seeds)."""
import sys
from pathlib import Path
import numpy as np

root = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "results" / "mps")
print("| Benchmark | Run | Seeds | Errors (%) | Mean error | Mean time | Device |")
print("|---|---|---|---|---|---|---|")
for d in sorted(p for p in root.glob("*/*") if p.is_dir()):
    files = sorted(d.glob("seed*.npz"))
    if not files:
        continue
    z = [np.load(f) for f in files]
    errs = [float(x["err"]) for x in z]
    times = [float(x["time"]) for x in z]
    seeds = [int(f.stem[4:]) for f in files]
    dev = sorted({str(x["device"]) for x in z})
    print(f"| {d.parent.name.replace('_', ' ')} | {d.name} | {','.join(map(str, seeds))} | "
          f"{', '.join(f'{e:.2f}' for e in errs)} | {np.mean(errs):.2f}% | {np.mean(times):.0f} s | {'; '.join(dev)} |")
