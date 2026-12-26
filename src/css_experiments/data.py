"""Access to the public benchmark data.

The data come from A. D. King, "Beyond-classical computation in quantum
simulation", Zenodo, doi:10.5281/zenodo.14063693 (2024). Run
``scripts/download_data.py`` to fetch them into ``data/``, or point the
``CSS_DATA`` environment variable at an existing copy.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from .core import Schedule, load_schedule
from .lattices import Lattice, load_instance

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("CSS_DATA", ROOT / "data")).expanduser()
CORRS_FILE = "correlations_uppertriangular_20_seeds.npz"

BENCH: dict[str, dict[str, Any]] = {
    "cylinder": {
        "dir": "2d_(8, 8)_precision256",
        "name": "cylinder",
        "refs": {2: 1024, 7: 1024, 20: 724},
    },
    "diamond": {
        "dir": "diamond_(5, 5, 8)_precision256",
        "name": "diamond",
        "refs": {20: 1024},
    },
    "dimer": {
        "dir": "3ddimer_(3, 3, 3)_precision256",
        "ref_dir": "3d_(3, 3, 3)_precision256",
        "name": "dimer",
        "refs": {20: 724},
    },
}


def load_lattice(bench: str, seed: int) -> Lattice:
    """Coupling graph of one benchmark instance."""
    p = DATA / "instances" / BENCH[bench]["dir"] / f"seed{seed:02d}.npz"
    return load_instance(str(p), BENCH[bench]["name"])


def load_adv1() -> Schedule:
    """The Advantage1 annealing schedule (s, Gamma, B) used by every benchmark."""
    return load_schedule(str(DATA / "ADV1.csv"))


def _correlation_dir(bench: str) -> str:
    """Folder name of a benchmark's correlations (the dimer uses the 3D folder)."""
    return BENCH[bench].get("ref_dir", BENCH[bench]["dir"])


def mps_reference_dir(bench: str, ta: int) -> Path:
    """Folder that holds one ``chi<N>`` subfolder per rung of the MPS reference."""
    return DATA / "correlations" / "mps" / _correlation_dir(bench) / f"{ta}ns"


def _load_corrs(path: Path, seed: int | None) -> np.ndarray:
    """Upper-triangular correlations of all 20 seeds, or of one seed."""
    corrs = np.load(path)["corrs"]
    return corrs if seed is None else corrs[seed]


def load_reference(bench: str, ta: int, seed: int | None = None) -> np.ndarray:
    """MPS reference correlations at the bond dimension the paper scores against."""
    chi = BENCH[bench]["refs"][ta]
    return _load_corrs(mps_reference_dir(bench, ta) / f"chi{chi}" / CORRS_FILE, seed)


def load_qpu(bench: str, ta: int, seed: int | None = None, adv: str = "adv2") -> np.ndarray:
    """Correlations measured on the quantum annealer (``adv1`` or ``adv2``)."""
    path = DATA / "correlations" / "qpu" / adv / _correlation_dir(bench) / f"{ta}ns" / CORRS_FILE
    return _load_corrs(path, seed)
