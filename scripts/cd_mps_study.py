"""Entanglement and accuracy of CD-assisted anneals on full lattices, with MPS-CCS.

For one instance and one CD variant, runs MPS-CCS with the CD strings inside the
evolution and records along the anneal: the entanglement entropy across every
bond of the MPS (in bits) and the bond dimensions. At the end it stores the
correlations, the energy of the classical problem E = sum J_ij C_ij and, for the
cylinder, the residual energy against the exact ground state.

    uv run python scripts/cd_mps_study.py --bench cylinder --ta 2 --chi 128 --variant var-1 --seed 0

Output: results/cd/mps/<bench>_<ta>ns_chi<chi>_<variant>_seed<s>.npz
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from css_experiments.cd import build_cd
from css_experiments.data import load_adv1, load_lattice, load_reference
from css_experiments.mps_ccs import build_partition
from css_experiments.mps_ccs_cd import MPSCCSTorchCD
from css_experiments.mps_ccs_torch import TorchMPS
from css_experiments.occcs import relative_error
from css_experiments.occcs_cd import cylinder_ground_energy

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ["bare", "var-1", "cheb-1", "local-1", "var-2", "local-2"]


def bond_entropies(mps: TorchMPS) -> np.ndarray:
    """Von Neumann entropy (bits) across every bond, from a canonical sweep in float64."""
    m = mps.copy()
    m.A = [a.to(torch.complex128) for a in m.A]
    m.canonicalize(0)
    out = []
    for k in range(m.L - 1):
        Dl, d, Dr = m.A[k].shape
        U, s, Vh = torch.linalg.svd(m.A[k].reshape(Dl * d, Dr), full_matrices=False)
        p = (s**2) / (s**2).sum()
        p = p[p > 1e-16]
        out.append(float(-(p * torch.log2(p)).sum().item()))
        m.A[k] = U.reshape(Dl, d, -1)
        m.A[k + 1] = torch.tensordot(s[:, None] * Vh, m.A[k + 1], dims=([1], [0]))
    return np.array(out)


def main() -> None:
    """Run one instance and variant, then save the observations."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="cylinder")
    ap.add_argument("--ta", type=int, default=2)
    ap.add_argument("--chi", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variant", default="bare", choices=VARIANTS)
    ap.add_argument("--precision", default="float32")
    ap.add_argument("--checkpoints", type=int, default=40)
    a = ap.parse_args()
    out = ROOT / "results" / "cd" / "mps"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{a.bench}_{a.ta}ns_chi{a.chi}_{a.variant}_seed{a.seed}.npz"
    if path.exists():
        print(path, "exists")
        return
    lat = load_lattice(a.bench, a.seed)
    t0 = time.time()
    sim = MPSCCSTorchCD(
        build_partition(a.bench, seed=a.seed),
        lat,
        cd=build_cd(a.variant, lat.n, lat.edges),
        chi=a.chi,
        precision=a.precision,
        verbose=True,
    )
    every = max(1, len(sim.time_steps(a.ta)) // a.checkpoints)
    mps = sim.evolve(
        a.ta,
        load_adv1(),
        observe=lambda m, s: (bond_entropies(m), [t.shape[0] for t in m.A]),
        every=every,
    )
    C = sim.correlations(mps)
    E = lat.energy(C)
    e0 = cylinder_ground_energy(lat) if a.bench == "cylinder" else np.nan
    resid = (E - e0) / abs(e0)
    err_ref = 100 * relative_error(C, load_reference(a.bench, a.ta, a.seed))
    obs = sim.observations
    S = np.array([o[0] for _, o in obs])
    np.savez(
        path,
        corrs=C[np.triu_indices(lat.n, 1)],
        energy=E,
        e0=e0,
        resid=resid,
        err_vs_bare_ref=err_ref,
        s=np.array([s for s, _ in obs]),
        entropies=S,
        bonds=np.array([o[1] for _, o in obs]),
        nstrings=len(sim.strings),
        time=time.time() - t0,
        chi=a.chi,
        variant=a.variant,
    )
    print(
        f"{a.bench} {a.ta}ns chi={a.chi} {a.variant} seed {a.seed}: E={E:.3f} E0={e0:.3f} "
        f"resid={resid:.4f} maxS={S.max():.2f} bits  vs bare reference {err_ref:.2f}%  "
        f"({len(sim.strings)} strings, {time.time() - t0:.0f}s)"
    )


if __name__ == "__main__":
    main()
