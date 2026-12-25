"""Markdown summary of results/cd/variants_n12.json and results/cd/occcs_cylinder.jsonl."""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ORDER = ["bare", "var-1", "var-2", "var-3", "cheb-1", "cheb-2", "cheb-3",
         "cheb-oracle-1", "cheb-oracle-2", "cheb-oracle-3", "local-1", "local-2", "local-3",
         "floquet-10", "floquet-30", "floquet-100"]


def variants_table(rows):
    out = []
    for ta in sorted({r["ta"] for r in rows}):
        out += [f"\n### $t_a$ = {ta:g} ns\n",
                "Means over 3 lattices x 3 seeds. Gain = $P_{gs}$ / bare $P_{gs}$ per instance, then geometric mean.\n",
                "| variant | strings | $P_{gs}$ gain | residual energy | $\\Delta S_{max}$ (bits) |",
                "|---|---|---|---|---|"]
        sub = [r for r in rows if r["ta"] == ta]
        bare = {(r["bench"], r["seed"]): r for r in sub if r["variant"] == "bare"}
        for v in ORDER:
            vs = [r for r in sub if r["variant"] == v]
            if not vs:
                continue
            gain = np.exp(np.mean([np.log(r["p_gs"] / bare[(r["bench"], r["seed"])]["p_gs"]) for r in vs]))
            dS = np.mean([r["s_max"] - bare[(r["bench"], r["seed"])]["s_max"] for r in vs])
            nt = [r["nterms"] for r in vs if r["nterms"]]
            out.append(f"| {v} | {int(np.mean(nt)) if nt else '-'} | {gain:.2f} | "
                       f"{np.mean([r['resid'] for r in vs]):.3f} | {dS:+.2f} |")
    return "\n".join(out)


def occcs_table(rows):
    out = ["| variant | $q$ | seeds | residual energy (inverse) | residual energy (log) | time per seed (s) |",
           "|---|---|---|---|---|---|"]
    groups = defaultdict(list)
    for r in rows:
        groups[(r["q"], r["variant"])].append(r)
    for (q, v), rs in sorted(groups.items(), key=lambda t: (t[0][0], ORDER.index(t[0][1]))):
        def f(m):
            # a reconstruction that wasn't positive definite is stored as None
            ok = [r[m]["resid"] for r in rs if r[m]]
            note = "" if len(ok) == len(rs) else f" ({len(ok)} seeds)"
            return f"{np.mean(ok):.3f}{note}"
        out.append(f"| {v} | {q} | {len(rs)} | {f('inverse')} | {f('log')} | {np.mean([r['time'] for r in rs]):.0f} |")
    bare = [r for r in rows if r["variant"] == "bare" and "err_vs_mps" in (r["inverse"] or {})]
    if bare:
        out.append("\nBare OC-CCS error against the MPS reference (inverse): " +
                   ", ".join(f"q={r['q']} seed {r['seed']}: {r['inverse']['err_vs_mps']:.3f}%" for r in bare))
    return "\n".join(out)


if __name__ == "__main__":
    parts = ["# Counterdiabatic variants\n"]
    p = Path("results/cd/variants_n12.json")
    if p.exists():
        parts += ["## Exact 12-spin slices", variants_table(json.load(open(p)))]
    p = Path("results/cd/occcs_cylinder.jsonl")
    if p.exists():
        parts += ["\n## Full 64-spin cylinder, 2 ns, OC-CCS with isolated cores\n",
                  occcs_table([json.loads(l) for l in open(p)])]
    text = "\n".join(parts) + "\n"
    Path("results/cd/variants.md").write_text(text)
    print(text)
