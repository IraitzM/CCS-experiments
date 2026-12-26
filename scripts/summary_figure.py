"""Figure for the conclusions page: our coherent-core errors against the paper's.

    uv run --group docs python scripts/summary_figure.py   # writes docs/figures/reproduction.svg

Our numbers come from the saved results; the paper's are its Table 3. The QPU marker is
the distance of the King et al. data from the same MPS reference, over seeds 0 to 4.
"""

import matplotlib.pyplot as plt
import numpy as np

from css_experiments.data import load_qpu, load_reference
from css_experiments.occcs import relative_error
from plot_style import BLUE, GRID, INK, INK2, ORANGE, ROOT, save_svg_png, use_style

BENCHES = [
    ("cylinder", 2, "cylinder 2 ns"),
    ("cylinder", 7, "cylinder 7 ns"),
    ("cylinder", 20, "cylinder 20 ns"),
    ("diamond", 20, "diamond 20 ns"),
    ("dimer", 20, "dimer 20 ns"),
]
# OC-CCS runs behind page 3, with the paper's precision scheme
OCCCS_RUNS = [
    "cylinder_2ns_isolated_q16",
    "cylinder_7ns_conditional_q20_dt0.005_mixed15",
    "cylinder_20ns_conditional_q20_dt0.01",
    "diamond_20ns_conditional_q24_dt0.02",
    "dimer_20ns_conditional_q20_dt0.01_f64",
]
# Table 3 of arXiv:2612.39709: best OC-CCS reconstruction and MPS-CCS at chi = 128
PAPER_OCCCS = [0.3159, 0.4189, 7.9186, 9.1018, 33.2371]
PAPER_MPS = [11.50, 5.2161, 1.0469, 1.6679, 1.2268]
SEEDS = range(5)


def occcs_best(run: str) -> float:
    """Mean error of the inverse reconstruction, or of the log one where it isn't PD."""
    d = np.load(ROOT / "results" / "occcs" / f"{run}.npz")
    return float(np.mean(d["inverse"]) if np.isfinite(d["inverse"]).all() else np.mean(d["log"]))


def mps_mean(bench: str, ta: int, run: str) -> float:
    """Mean MPS-CCS error over seeds 0 to 4 of one run folder."""
    d = ROOT / "results" / "mps" / f"{bench}_{ta}ns" / run
    return float(np.mean([np.load(d / f"seed{s:02d}.npz")["err"] for s in SEEDS]))


def qpu_mean(bench: str, ta: int) -> float:
    """Mean distance of the QPU correlations from the MPS reference, seeds 0 to 4."""
    errs = [relative_error(load_qpu(bench, ta, s), load_reference(bench, ta, s)) for s in SEEDS]
    return 100 * float(np.mean(errs))


def main() -> None:
    """Draw the two panels side by side, one row per benchmark."""
    use_style()
    qpu = [qpu_mean(b, ta) for b, ta, _ in BENCHES]
    panels = [
        (
            "OC-CCS, best reconstruction",
            [occcs_best(r) for r in OCCCS_RUNS],
            PAPER_OCCCS,
            None,
        ),
        (
            r"MPS-CCS at $\chi = 128$",
            [mps_mean(b, ta, "chi128_f64") for b, ta, _ in BENCHES],
            PAPER_MPS,
            [mps_mean(b, ta, "chi256_gesvd") for b, ta, _ in BENCHES],
        ),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True)
    y = np.arange(len(BENCHES))[::-1]
    for ax, (title, ours, paper, ours256) in zip(axes, panels, strict=True):
        ax.scatter(qpu, y, marker="|", s=260, linewidths=2, color=INK2, label="QPU vs reference")
        ax.scatter(
            paper,
            y,
            s=110,
            facecolors="none",
            edgecolors=INK,
            linewidths=1.5,
            label="paper",
            zorder=3,
        )
        ax.scatter(
            ours,
            y,
            s=46,
            color=BLUE,
            edgecolors="white",
            linewidths=1,
            zorder=4,
            label="ours",
        )
        if ours256:
            ax.scatter(
                ours256,
                y,
                s=46,
                color=ORANGE,
                edgecolors="white",
                linewidths=1,
                zorder=4,
                label=r"ours at $\chi = 256$ (MPS-CCS only)",
            )
        ax.set_xscale("log")
        ax.set_xlim(0.2, 60)
        ax.set_xticks([0.3, 1, 3, 10, 30], ["0.3%", "1%", "3%", "10%", "30%"])
        ax.minorticks_off()
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0, labelcolor=INK)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.set_xlabel(r"error $\epsilon_C$ against the MPS reference (log scale)")
    axes[0].set_yticks(y, [label for *_, label in BENCHES])
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save_svg_png(fig, "reproduction")


if __name__ == "__main__":
    main()
