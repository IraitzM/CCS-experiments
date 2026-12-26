"""Entanglement and chi convergence of CD anneals with MPS-CCS (2 ns cylinder).

    uv run --group docs python scripts/cd_mps_figure.py    # writes docs/figures/cd_mps_ladder.svg

Reads results/cd/mps/*.npz from scripts/cd_mps_study.py. Left: peak bond entropy
along the anneal against chi. Right: distance between the correlations at chi and
2 chi, in percent of the reference norm, which is what truncation still costs.
Also writes the same numbers as a markdown table, results/cd/mps_ladder.md.
"""

from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from css_experiments.data import load_reference
from css_experiments.occcs import relative_distance
from plot_style import AQUA, BLUE, GRID, INK2, ORANGE, ROOT, YELLOW, save_svg_png, use_style

VARIANTS = [
    ("bare", "bare", BLUE),
    ("var-1", "global variational, order 1", ORANGE),
    ("local-1", "per-string, order 1", AQUA),
    ("local-2", "per-string, order 2", YELLOW),
]
BUDGET_RUNS = ROOT / "results" / "mps" / "cylinder_2ns"


def load() -> dict[tuple[str, int], dict[int, dict]]:
    """Runs keyed by (variant, chi), then by instance seed."""
    R: dict[tuple[str, int], dict[int, dict]] = defaultdict(dict)
    for f in (ROOT / "results" / "cd" / "mps").glob("cylinder_2ns_*.npz"):
        d = dict(np.load(f))
        R[(str(d["variant"]), int(d["chi"]))][int(f.stem.split("seed")[-1])] = d
    return R


def chi_change(R, v: str, c: int, ref: dict[int, np.ndarray]) -> list[float]:
    """Distance between the correlations at chi and 2 chi, per seed with both runs."""
    runs, nxt = R[(v, c)], R.get((v, 2 * c), {})
    dist = [relative_distance(runs[s]["corrs"], nxt[s]["corrs"], ref[s]) for s in runs if s in nxt]
    if not dist and v == "bare" and c == 128:
        # the budget runs (scripts/run_mps_ccs.py) hold the bare chi = 128 and 256 pair
        def corrs(run: str, s: int) -> np.ndarray:
            """Correlations of one budget run."""
            return np.load(BUDGET_RUNS / run / f"seed{s:02d}.npz")["corrs"]

        dist = [
            relative_distance(corrs("chi128_gesvd", s), corrs("chi256_gesvd", s), ref[s])
            for s in range(5)
            if (BUDGET_RUNS / "chi256_gesvd" / f"seed{s:02d}.npz").exists()
        ]
    return dist


def main() -> None:
    """Draw both panels and write the table."""
    R = load()
    ref = {s: load_reference("cylinder", 2, s) for s in range(5)}
    use_style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    lines = [
        "| Variant | $\\chi$ | Residual energy | Peak entropy (bits) | Change to $2\\chi$ (%) "
        "| Seeds | Time (s) |",
        "|---|---|---|---|---|---|---|",
    ]
    for iv, (v, label, col) in enumerate(VARIANTS):
        jit = 2 ** (0.05 * (iv - 1.5))  # small horizontal offset so whiskers don't overlap
        chis = sorted(c for (vv, c) in R if vv == v)
        S, Serr, D, Derr, Dchi = [], [], [], [], []
        for c in chis:
            runs = R[(v, c)]
            ent = [float(d["entropies"].max()) for d in runs.values()]
            S.append(np.mean(ent))
            Serr.append(np.std(ent))
            dist = chi_change(R, v, c, ref)
            if dist:
                D.append(np.mean(dist))
                Derr.append(np.std(dist))
                Dchi.append(c)
            res = [float(d["resid"]) for d in runs.values()]
            change = f"{np.mean(dist):.1f} ± {np.std(dist):.1f}" if dist else ""
            secs = np.mean([float(d["time"]) for d in runs.values()])
            lines.append(
                f"| {label} | {c} | {np.mean(res):.3f} ± {np.std(res):.3f} | {np.mean(ent):.2f} "
                f"| {change} | {len(runs)} | {secs:.0f} |"
            )
        style = {
            "color": col,
            "lw": 2,
            "elinewidth": 1,
            "marker": "o",
            "ms": 6,
            "mec": "white",
            "mew": 1.5,
            "capsize": 0,
        }
        a1.errorbar(np.array(chis) * jit, S, yerr=Serr, label=label, **style)
        if D:
            a2.errorbar(np.array(Dchi) * jit, D, yerr=Derr, **style)
    c = np.array([32, 64, 128, 256])
    a1.plot(c, np.log2(c), color=INK2, lw=1, ls=(0, (2, 2)))
    a1.text(
        42,
        np.log2(42) + 0.45,
        "ceiling $\\log_2\\chi$",
        color=INK2,
        fontsize=8,
        ha="center",
        rotation=22,
    )
    for ax in (a1, a2):
        ax.set_xscale("log", base=2)
        ax.set_xticks(c, [str(x) for x in c])
        ax.set_xlabel("bond dimension $\\chi$")
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    a1.set_ylabel("peak bond entropy (bits)")
    a1.set_ylim(4, 8.2)
    a2.set_ylabel("change from $\\chi$ to $2\\chi$ (% of reference)")
    a2.set_ylim(0, 32)
    a2.legend(*a1.get_legend_handles_labels(), frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    save_svg_png(fig, "cd_mps_ladder")
    (ROOT / "results" / "cd" / "mps_ladder.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
