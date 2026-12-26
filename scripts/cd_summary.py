"""Summarise the CD small-system study as a markdown table (means over seeds).

uv run python scripts/cd_summary.py [results/cd/small_study_n12.json]
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def main(path: str = "results/cd/small_study_n12.json") -> None:
    """Print one table row per (slice, anneal time, CD order)."""
    rows = json.loads(Path(path).read_text())
    g = defaultdict(list)
    for r in rows:
        g[(r["bench"], r["ta"], r["order"])].append(r)
    print(
        "| Slice | t_a | CD order | P(ground) | Residual energy | Peak entanglement (bits) "
        "| Change in correlations |"
    )
    print("|---|---|---|---|---|---|---|")
    for (bench, ta, order), rs in sorted(g.items()):

        def m(k: str, rs=rs) -> float:
            """Mean of one field over the seeds of this group."""
            return float(np.mean([r[k] for r in rs]))

        change = f"{100 * m('corr_change'):.0f}%" if order else "-"
        print(
            f"| {bench} | {ta:g} ns | {order} | {m('p_gs'):.3f} | {m('resid'):.3f} "
            f"| {m('s_max'):.2f} | {change} |"
        )


if __name__ == "__main__":
    main(*sys.argv[1:2])
