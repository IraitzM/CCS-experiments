# 1. The experiment and the question

[Contents](README.md) · Next: [How coherent-core simulation works](02-method.md)

## The experiment

King et al. ([*Science* 388, 199 (2025)](https://doi.org/10.1126/science.ado6285)) ran fast quantum anneals on a D-Wave Advantage2 processor. Each run starts with all spins in the ground state of a strong transverse field, sweeps the field down while the spin-glass couplings are switched on, and ends after an annealing time $t_a$ of 2, 7 or 20 ns. Then every spin is read out in the $Z$ basis. Repeating this many times gives the correlation matrix

```math
C_{ij} = \langle Z_i Z_j \rangle
```

for every pair of spins. The paper's claim was that these correlations are hard to predict classically, because a fast anneal through a glassy landscape builds a lot of entanglement. They backed it with large tensor-network simulations, whose results are published alongside the QPU data.

## The question

Pérez, Bermejo and Cerezo ([arXiv:2612.39709](https://arxiv.org/abs/2612.39709)) asked how much of that dynamics really needs to be simulated. Their answer, *coherent-core simulation* (CCS), is the subject of [page 2](02-method.md). Our goals were:

1. **Reproduce** their two methods, OC-CCS and MPS-CCS, independently, and match the numbers in their Tables 3 and 4.
2. **Understand the numerics** well enough to say where any remaining difference comes from.
3. **Extend** the setting with counterdiabatic driving, which changes the anneal itself, and ask whether a CD-assisted anneal ends closer to the ground state and is cheaper to simulate.

## The benchmarks

The five benchmarks use the three lattices of the King et al. experiment. The cylinder is run at 2, 7 and 20 ns, the other two at 20 ns. Each lattice comes with 20 random spin-glass instances ("seeds") with couplings $J_{ij}$ on the bonds.

<p align="center">
  <img src="https://arxiv.org/html/2612.39709v1/Fig_topologies.svg" alt="Figure 2 of arXiv:2612.39709: (a) cylinder with 64 spins and 120 bonds, (b) diamond cubic lattice with 50 spins and 80 bonds, (c) dimerized cubic lattice with 54 spins and 117 bonds" width="700">
</p>

*The three lattices: (a) the cylinder, 64 spins and 120 bonds, periodic around its circumference; (b) the diamond cubic lattice, 50 spins and 80 bonds; (c) the dimerized cubic lattice, 54 spins and 117 bonds, with the bonds inside each dimer in orange. Dashed lines are bonds across periodic boundaries. Figure 2 from F. T. B. Pérez, P. Bermejo and M. Cerezo, [arXiv:2612.39709](https://arxiv.org/abs/2612.39709) (2026), reproduced by link from arXiv.*

| Benchmark | Spins | Bonds | $t_a$ | Notes |
|---|---|---|---|---|
| cylinder 2 ns | 64 | 120 | 2 ns | 8 rings of 8 spins, periodic around each ring |
| cylinder 7 ns | 64 | 120 | 7 ns | |
| cylinder 20 ns | 64 | 120 | 20 ns | |
| diamond 20 ns | 50 | 80 | 20 ns | the paper uses seeds 0 to 4 for OC-CCS |
| dimer 20 ns | 54 | 117 | 20 ns | called "dimerized cubic" in the paper |

## The Hamiltonian

The anneal follows

```math
H(s) = -\Gamma(s) \sum_i X_i + B(s) \sum_{\langle ij \rangle} J_{ij} Z_i Z_j , \qquad s = t / t_a \in [0, 1],
```

where $X_i$ and $Z_i$ are Pauli matrices on spin $i$, the sum $\langle ij \rangle$ runs over the bonds, $\Gamma(s)$ is the transverse field and $B(s)$ the coupling strength. Both come from the ADV1 schedule of the Advantage2 processor: $\Gamma$ starts large and goes to zero, $B$ grows. The state starts in the ground state of $H(0)$, essentially all spins along $+X$.

Later pages use a compact notation for the two operators,

```math
\bar X = -\sum_i X_i, \qquad \bar Z = \sum_{\langle ij \rangle} J_{ij} Z_i Z_j, \qquad H = \Gamma \bar X + B \bar Z .
```

## Units and conventions

Energies are in GHz and times in ns. $\Gamma(s)$ and $B(s)$ are the columns $(s, \Gamma, J)$ of `ADV1.csv` from the Zenodo record. Its README notes that the schedule is written with $\hbar$, so $\Gamma$ and $J$ need a factor of $2\pi$. We supply it by evolving with $e^{-2\pi i H t}$, that is, with $\hbar = 1/(2\pi)$.

## How we score a prediction

Every method on the following pages produces a predicted correlation matrix $C$. We compare it with the reference $C_{\mathrm{ref}}$, a high bond dimension MPS simulation from the King et al. data: $\chi_{\mathrm{ref}} = 1024$ for the cylinder at 2 and 7 ns and for the diamond lattice, and $\chi_{\mathrm{ref}} = 724$ for the cylinder and dimer at 20 ns (paper, Appendix A). The score is the paper's metric, the relative correlation error

```math
\epsilon_C = \frac{\Vert C - C_{\mathrm{ref}} \Vert}{\Vert C_{\mathrm{ref}} \Vert},
```

with the Frobenius norm taken over the upper triangle ($i < j$). Errors are quoted in percent. The QPU correlations are in the same record, so each OC-CCS result file also stores the QPU's own error against the reference for comparison.

## Where the data come from

Instances, MPS references, QPU correlations and the ADV1 schedule all come from A. D. King, *Beyond-classical computation in quantum simulation*, Zenodo, [doi:10.5281/zenodo.14063693](https://doi.org/10.5281/zenodo.14063693) (2024). We don't redistribute any of it. `scripts/download_data.py` rebuilds the local `data/` folder from the record's `instances.zip`, `correlations.zip` and `src.zip`, and we checked that it reproduces byte for byte the files behind our results. [`data/README.md`](../data/README.md) has the details, including what to do when Zenodo refuses scripted downloads.

One trap for anyone reading the raw record: the dimer reference and QPU data live under `3d_(3, 3, 3)_precision256`, while the dimer instances are under `3ddimer_(3, 3, 3)_precision256`.

---

[Contents](README.md) · Next: [How coherent-core simulation works](02-method.md)
