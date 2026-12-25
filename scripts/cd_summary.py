"""Summarise the CD small-system study as a markdown table (means over seeds)."""
import json, sys
from collections import defaultdict
import numpy as np

rows = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "results/cd/small_study_n12.json"))
g = defaultdict(list)
for r in rows:
    g[(r["bench"], r["ta"], r["order"])].append(r)
print("| Slice | t_a | CD order | P(ground) | Residual energy | Peak entanglement (bits) | Change in correlations |")
print("|---|---|---|---|---|---|---|")
for (bench, ta, order), rs in sorted(g.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
    m = lambda k: np.mean([r[k] for r in rs])
    print(f"| {bench} | {ta:g} ns | {order} | {m('p_gs'):.3f} | {m('resid'):.3f} | {m('s_max'):.2f} | "
          + (f"{100*m('corr_change'):.0f}%" if order else "-") + " |")
