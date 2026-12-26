"""Markdown summary of results/cd/variants_n12.json and results/cd/occcs_cylinder.jsonl.

uv run python scripts/cd_variants_summary.py     # writes results/cd/variants.md
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ORDER = [
    "bare",
    "var-1", "var-2", "var-3",
    "cheb-1", "cheb-2", "cheb-3",
    "cheb-oracle-1", "cheb-oracle-2", "cheb-oracle-3",
    "local-1", "local-2", "local-3",
    "floquet-10", "floquet-30", "floquet-100",
]  # fmt: skip


def variants_table(rows: list[dict]) -> str:
    """One table per anneal time: gain in ground-state probability and entanglement change."""
    out = []
    for ta in sorted({r["ta"] for r in rows}):
        out += [
            f"\n### $t_a$ = {ta:g} ns\n",
            "Means over 3 lattices x 3 seeds. Gain = $P_{gs}$ / bare $P_{gs}$ per instance, "
            "then geometric mean.\n",
            "| variant | strings | $P_{gs}$ gain | residual energy | $\\Delta S_{max}$ (bits) |",
            "|---|---|---|---|---|",
        ]
        sub = [r for r in rows if r["ta"] == ta]
        bare = {(r["bench"], r["seed"]): r for r in sub if r["variant"] == "bare"}
        for v in ORDER:
            vs = [r for r in sub if r["variant"] == v]
            if not vs:
                continue
            base = [bare[(r["bench"], r["seed"])] for r in vs]
            gain = np.exp(
                np.mean([np.log(r["p_gs"] / b["p_gs"]) for r, b in zip(vs, base, strict=True)])
            )
            dS = np.mean([r["s_max"] - b["s_max"] for r, b in zip(vs, base, strict=True)])
            nt = [r["nterms"] for r in vs if r["nterms"]]
            out.append(
                f"| {v} | {int(np.mean(nt)) if nt else '-'} | {gain:.2f} | "
                f"{np.mean([r['resid'] for r in vs]):.3f} | {dS:+.2f} |"
            )
    return "\n".join(out)


def _mean_resid(rs: list[dict], method: str) -> str:
    """Mean residual energy of one reconstruction; runs that weren't positive definite are None."""
    ok = [r[method]["resid"] for r in rs if r[method]]
    note = "" if len(ok) == len(rs) else f" ({len(ok)} seeds)"
    return f"{np.mean(ok):.3f}{note}"


def occcs_table(rows: list[dict]) -> str:
    """Residual energies of the full-cylinder OC-CCS runs, per core size and variant."""
    out = [
        "| variant | $q$ | seeds | residual energy (inverse) | residual energy (log) "
        "| time per seed (s) |",
        "|---|---|---|---|---|---|",
    ]
    groups = defaultdict(list)
    for r in rows:
        groups[(r["q"], r["variant"])].append(r)
    for (q, v), rs in sorted(groups.items(), key=lambda t: (t[0][0], ORDER.index(t[0][1]))):
        out.append(
            f"| {v} | {q} | {len(rs)} | {_mean_resid(rs, 'inverse')} | {_mean_resid(rs, 'log')} "
            f"| {np.mean([r['time'] for r in rs]):.0f} |"
        )
    bare = [r for r in rows if r["variant"] == "bare" and "err_vs_mps" in (r["inverse"] or {})]
    if bare:
        out.append(
            "\nBare OC-CCS error against the MPS reference (inverse): "
            + ", ".join(
                f"q={r['q']} seed {r['seed']}: {r['inverse']['err_vs_mps']:.3f}%" for r in bare
            )
        )
    return "\n".join(out)


def main() -> None:
    """Assemble both tables into results/cd/variants.md."""
    parts = ["# Counterdiabatic variants\n"]
    p = Path("results/cd/variants_n12.json")
    if p.exists():
        parts += ["## Exact 12-spin slices", variants_table(json.loads(p.read_text()))]
    p = Path("results/cd/occcs_cylinder.jsonl")
    if p.exists():
        rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
        parts += [
            "\n## Full 64-spin cylinder, 2 ns, OC-CCS with isolated cores\n",
            occcs_table(rows),
        ]
    text = "\n".join(parts) + "\n"
    Path("results/cd/variants.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
