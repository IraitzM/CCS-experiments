"""Figure of the MPS-CCS error budget, from results/budget/budget.json.

    uv run --group docs python scripts/budget_figure.py     # writes docs/figures/error_budget.svg

One panel per benchmark, on a shared log axis in percent of the reference norm.
A dot is the mean over seeds and its whisker spans the seeds; the solid line is the
total eps_C at chi = 128, the dotted line the same at chi = 256, and the dashed line
is the QPU's distance from the reference.
"""

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from plot_style import BLUE, GRID, INK, INK2, ORANGE, ROOT, save_svg_png, use_style

ROWS = [
    ("truncation", "Truncation (χ 128 → 256)"),
    ("timestep", "Grid change (halved)"),
    ("ordering", "Block ordering (std of 5)"),
    ("precision", "float32 vs float64"),
    ("reference", "Reference (extrapolated)"),
]


def draw_panel(ax: Axes, r: dict) -> None:
    """One benchmark: a dot and whisker per error source, and the three reference lines."""
    y = np.arange(len(ROWS))[::-1]
    for yi, (key, _) in zip(y, ROWS, strict=True):
        v = r.get(key)
        v = [v] if isinstance(v, int | float) else (v or [])
        if not v or max(v) < 0.01:
            label = "not run" if not v else "below 0.01"
            ax.text(0.012, yi, label, va="center", fontsize=8, color=INK2)
            continue
        if len(v) > 1:
            ax.plot(
                [min(v), max(v)], [yi, yi], color=BLUE, lw=2, solid_capstyle="round", alpha=0.45
            )
        ax.plot(np.mean(v), yi, "o", ms=6, color=BLUE, mec="white", mew=1.5, zorder=3)
    tot = np.mean(r["total"])
    t256 = np.mean(r["total_chi256"]) if r.get("total_chi256") else float("nan")
    ax.axvline(tot, color=INK, lw=1.5)
    ax.axvline(r["qpu"], color=ORANGE, lw=1.5, ls=(0, (4, 2)))
    if np.isfinite(t256):
        ax.axvline(t256, color=INK, lw=1.2, ls=(0, (1, 1.5)))
    ax.set_title(
        f"$\\epsilon_C$ at χ 128: {tot:.1f} (solid), at χ 256: {t256:.1f} (dotted)   "
        f"QPU {r['qpu']:.1f} (dashed)",
        loc="right",
        fontsize=7.5,
        color=INK2,
    )
    ax.set_title(
        f"{r['bench']} {r['ta']} ns  ({len(r['total'])} seeds)",
        loc="left",
        fontsize=9,
        color=INK,
        fontweight="bold",
    )
    ax.set_yticks(y, [lab for _, lab in ROWS])
    ax.set_ylim(-0.6, len(ROWS) + 0.2)
    ax.set_xscale("log")
    ax.set_xlim(0.01, 30)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)


def main() -> None:
    """Draw every benchmark of the budget and save the figure."""
    rows = json.loads((ROOT / "results" / "budget" / "budget.json").read_text())
    use_style(**{"ytick.color": INK})
    fig, axes = plt.subplots(len(rows), 1, figsize=(7.2, 1.25 * len(rows) + 0.6), sharex=True)
    for ax, r in zip(axes, rows, strict=True):
        draw_panel(ax, r)
    axes[-1].set_xlabel("distance in percent of the reference norm (log scale)")
    axes[-1].xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}"))
    fig.tight_layout(h_pad=0.6)
    save_svg_png(fig, "error_budget")


if __name__ == "__main__":
    main()
