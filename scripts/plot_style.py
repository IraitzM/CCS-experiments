"""Palette and export helpers shared by the figure scripts (validated reference palette)."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "docs" / "figures"

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID, FAINT = "#191919", "#666666", "#e6e6e6", "#c8c8c8"


def use_style(**extra) -> None:
    """Recessive axes and text inks for the docs figures; ``extra`` overrides rcParams."""
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.edgecolor": INK2,
            "axes.labelcolor": INK,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "svg.fonttype": "none",
            **extra,
        }
    )


def save_svg_png(fig: Figure, name: str) -> Path:
    """Write ``docs/figures/<name>.svg`` and a PNG twin at 130 dpi; return the SVG path."""
    out = FIGURES / f"{name}.svg"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=130)
    print("wrote", out)
    return out
