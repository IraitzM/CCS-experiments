# Data

This folder isn't tracked by git. Fill it with

```bash
uv run python scripts/download_data.py
```

which downloads three files from A. D. King, *Beyond-classical computation in quantum simulation*, Zenodo, [doi:10.5281/zenodo.14063693](https://doi.org/10.5281/zenodo.14063693) (2024) and unpacks them like this:

| From | To | What |
|---|---|---|
| `instances.zip` | `data/instances/` | spin-glass couplings $i$, $j$, $J_{ij}$, 20 seeds per lattice |
| `correlations.zip` | `data/correlations/` | MPS reference and QPU correlations, upper-triangular order |
| `src.zip` | `data/ADV1.csv` | the ADV1 annealing schedule (columns $s$, $\Gamma$, $J$) |

If Zenodo refuses scripted downloads (it sometimes answers 403), download the zips in a browser and run `uv run python scripts/download_data.py --from-dir ~/Downloads`. To use a copy stored elsewhere, set `CSS_DATA=/path/to/data`.

The same record also contains D-Wave's instance generators (`src.zip`, package `quenchlib`), MPS samples and PEPS data, which we don't use.
