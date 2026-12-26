"""Fetch the benchmark data from Zenodo and unpack it into data/.

Source: A. D. King, "Beyond-classical computation in quantum simulation",
Zenodo, doi:10.5281/zenodo.14063693 (2024). Three files are needed:

    instances.zip     -> data/instances/      (spin-glass couplings, 20 seeds each)
    correlations.zip  -> data/correlations/   (MPS reference and QPU correlations)
    src.zip           -> data/ADV1.csv        (the annealing schedule only)

Usage:
    uv run python scripts/download_data.py
    uv run python scripts/download_data.py --from-dir ~/Downloads   # zips fetched by hand

Zenodo sometimes answers scripted requests with 403. If that happens, download
the three zips in a browser from https://doi.org/10.5281/zenodo.14063693 and
use --from-dir.
"""

import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

RECORD = "14063693"
FILES = ["instances.zip", "correlations.zip", "src.zip"]
ROOT = Path(__file__).resolve().parents[1]
SCHEDULE = "src/quenchlib/schedules/ADV1.csv"


def fetch(name: str, dest: Path) -> None:
    """Download one file of the Zenodo record."""
    url = f"https://zenodo.org/records/{RECORD}/files/{name}?download=1"
    print(f"downloading {url}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "css-experiments-data-fetch"})
    with urllib.request.urlopen(req) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f)


def extract(zpath: Path, out: Path, top: str) -> None:
    """Extract members under ``top/`` into ``out/top``, skipping macOS clutter."""
    with zipfile.ZipFile(zpath) as z:
        members = [
            m
            for m in z.namelist()
            if m.startswith(top + "/") and ".DS_Store" not in m and "__MACOSX" not in m
        ]
        z.extractall(out, members)
    print(f"  {zpath.name}: {len(members)} entries -> {out / top}")


def main() -> None:
    """Fetch the zips if needed and unpack the parts we use."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-dir", type=Path, help="folder that already holds the three zips")
    ap.add_argument("--out", type=Path, default=ROOT / "data")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    src = a.from_dir.expanduser() if a.from_dir else a.out / "_zips"
    src.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        if not (src / name).exists():
            if a.from_dir:
                sys.exit(f"{name} not found in {src}")
            try:
                fetch(name, src / name)
            except Exception as e:
                sys.exit(
                    f"download failed ({e}). Fetch the zips in a browser from "
                    "https://doi.org/10.5281/zenodo.14063693 and rerun with --from-dir."
                )
    extract(src / "instances.zip", a.out, "instances")
    extract(src / "correlations.zip", a.out, "correlations")
    with zipfile.ZipFile(src / "src.zip") as z:
        (a.out / "ADV1.csv").write_bytes(z.read(SCHEDULE))
    print(f"  src.zip: {SCHEDULE} -> {a.out / 'ADV1.csv'}")
    print("done")


if __name__ == "__main__":
    main()
