"""Access to the public benchmark data.

The data come from A. D. King, "Beyond-classical computation in quantum
simulation", Zenodo, doi:10.5281/zenodo.14063693 (2024). Run
``scripts/download_data.py`` to fetch them into ``data/``, or point the
``CSS_DATA`` environment variable at an existing copy.
"""
from __future__ import annotations
import os
from pathlib import Path
import numpy as np
from .lattices import Lattice, load_instance

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("CSS_DATA", ROOT / "data")).expanduser()

BENCH = {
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
    d = BENCH[bench]["dir"]
    p = DATA / "instances" / d / f"seed{seed:02d}.npz"
    return load_instance(str(p), BENCH[bench]["name"])


def load_reference(bench: str, ta: int, seed: int = None):
    d = BENCH[bench].get("ref_dir", BENCH[bench]["dir"])
    chi = BENCH[bench]["refs"][ta]
    p = DATA / "correlations" / "mps" / d / f"{ta}ns" / f"chi{chi}" / \
        "correlations_uppertriangular_20_seeds.npz"
    corrs = np.load(p)["corrs"]
    return corrs if seed is None else corrs[seed]


def load_qpu(bench: str, ta: int, seed: int = None, adv: str = "adv2"):
    d = BENCH[bench].get("ref_dir", BENCH[bench]["dir"])
    p = DATA / "correlations" / "qpu" / adv / d / f"{ta}ns" / \
        "correlations_uppertriangular_20_seeds.npz"
    corrs = np.load(p)["corrs"]
    return corrs if seed is None else corrs[seed]


def load_higher_chi(bench: str, ta: int, chi: int):
    d = BENCH[bench].get("ref_dir", BENCH[bench]["dir"])
    p = DATA / "correlations" / "mps" / d / f"{ta}ns" / f"chi{chi}" / \
        "correlations_uppertriangular_20_seeds.npz"
    return np.load(p)["corrs"]
