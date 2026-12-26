# 2. How coherent-core simulation works

Previous: [The experiment and the question](01-background.md) · [Contents](README.md) · Next: [Reproducing OC-CCS](03-oc-ccs-results.md)

This page explains the two methods of Pérez, Bermejo and Cerezo ([arXiv:2612.39709](https://arxiv.org/abs/2612.39709)) as we implemented them, where each one runs out of hardware, and which file does what.

## The idea

During a short anneal, information can only travel a finite distance. A spin at one end of the cylinder can't "know" about a coupling at the other end before the anneal is over. So the correlation between two nearby spins depends mostly on the couplings in a neighbourhood around them. That neighbourhood is a **coherent core**. Coherent-core simulation (CCS) uses this in two ways, sketched in Figure 1 of the paper.

<p align="center">
  <img src="https://arxiv.org/html/2612.39709v1/fig1_cores.svg" alt="Figure 1 of arXiv:2612.39709: (a) two overlapping coherent cores R and S on a cylindrical lattice, (b) reconstruction of correlations between spins 1, 2 and 3, (c) disjoint cores on a ring linked by an MPS with bond dimension at most chi" width="800">
</p>

*Panel (a): two overlapping coherent cores, $R$ and $S$, on the cylinder lattice drawn flat. Their shared spins $R \cap S$ are shown in dark blue. Panel (b): the local correlations are glued into one matrix. Linear OC-CCS only correlates spins that share a core, while the inverse and logarithmic versions can also link spins 1 and 3 through their common neighbour 2. Panel (c): MPS-CCS splits the lattice into disjoint cores, each kept exactly, and joins them with MPS bonds of dimension at most $\chi$. Figure 1 from F. T. B. Pérez, P. Bermejo and M. Cerezo, [arXiv:2612.39709](https://arxiv.org/abs/2612.39709) (2026), reproduced by link from arXiv.*

## OC-CCS: overlapping cores

**1. Choose the cores.** For a maximum size $q$ (16 to 24 here), list every region of the lattice with a simple shape and at most $q$ spins: rectangles of rings on the cylinder, boxes on the cubic lattices (`lattices.py`, `get_regions`). These are the cores $R$ of panel (a).

**2. Give each core a weight.** Inclusion-exclusion weights make every pair of spins count once in total. Going from the largest regions to the smallest,

```math
w_R = 1 - \sum_{S \supsetneq R} w_S ,
```

so a maximal core has weight 1 and a region that sits inside several larger ones gets a negative weight that cancels the double counting. Only regions with $w_R \neq 0$ need to be simulated. On the cylinder with $q = 12$ that leaves 880 cores, between 3 and 12 spins each.

**3. Evolve each core exactly.** Each core is a state vector of $2^q$ amplitudes, evolved under $H(s)$ restricted to the core with a second-order Trotter splitting (half field, all couplings, half field). The spins just outside a core form its *bath*. In an *isolated* bath we simply drop the couplings that leave the core. In a *conditional* bath, each boundary spin is assumed to follow its instantaneous local field, conditioned on the state of the core spins it touches. That adds state-dependent terms to the core evolution, and the paper uses it at 7 and 20 ns. At the end we read off the core's correlation matrix $C_R$.

**4. Glue the pieces.** The local matrices are combined with the weights in one of three ways, panel (b):

```math
\text{linear: } C = \sum_R w_R\, C_R, \qquad
\text{inverse: } C^{-1} \approx \sum_R w_R\, C_R^{-1}, \qquad
\text{log: } \log C \approx \sum_R w_R \log C_R ,
```

with each $C_R$ embedded in the full matrix and zero elsewhere. The inverse and log versions are then rescaled to a unit diagonal. They need every $C_R$, and the sum, to be positive definite (PD). When the inverse sum isn't PD the method has no answer for that instance, which happens at 20 ns. The inverse and log versions also correlate spins that never share a core, which is why they beat the linear version.

The cost is $2^q$ amplitudes times the number of time steps times the number of cores. Cores are independent, so the GPU runs many of them in parallel.

## MPS-CCS: one blocked matrix product state

**1. Blocks.** Group the spins into small blocks of 2 or 3 spins, so each block has local dimension $d = 4$ or 8. These are the disjoint cores of panel (c). The cylinder and dimer partitions follow the lattice structure; for the diamond lattice we had to design our own (`build_partition` in `mps_ccs.py`).

**2. Order.** Arrange the blocks along a line and write the whole 50 to 64 spin state as an MPS in the $X$ basis, which is natural since the state starts along $+X$. The block order matters a lot, because every coupling between blocks that are far apart along the line has to be carried through all the bonds in between. We choose it to minimise the total coupling strength times the distance it spans: an exact minimum linear arrangement when there are at most 18 blocks (the diamond lattice), simulated annealing for the 24 blocks of the cylinder (`optimize_block_order`). The dimer keeps the natural order of its partition.

**3. Time step.** Each Trotter step applies the field, the couplings inside each block, and then the couplings between blocks as *star* MPOs: one block coupled to several others at once (`assign_stars`). After each star the MPS is brought back to canonical form, and an SVD keeps at most $\chi$ singular values per bond. The bond dimension $\chi$ is the only approximation beyond the Trotter splitting.

**4. Start and finish.** The initial state is the ground state of $H(0)$, prepared with 60 short imaginary-time steps of 0.005 ns. At the end we contract the MPS to get all $\langle Z_i Z_j \rangle$.

The time grid follows the paper: steps of 0.005 ns at 2 and 7 ns, and at 20 ns steps of 0.025 ns up to 9 ns, 0.05 ns up to 11 ns and 0.1 ns after that. That coarse tail turns out to matter, see [page 5](05-validation.md).

## Hardware limits

The two methods hit different walls.

| | OC-CCS | MPS-CCS |
|---|---|---|
| What grows | core size $q$ | bond dimension $\chi$ |
| Memory | one state of $2^q$ complex amplitudes per core: in float32, $q = 20$ is 8 MiB, $q = 24$ is 128 MiB, $q = 30$ is 8 GiB | tensors of $\chi^2 d$ amplitudes. A star briefly doubles the bond, so the largest SVD is about $(2 \chi d) \times (2 \chi)$. $\chi = 128$ needs tens of MiB, $\chi = 1024$ a few GiB |
| Time | $2^q \times$ steps $\times$ cores. $q = 20$ on the cylinder takes 45 s per instance on a laptop RTX 4060 | about $\chi^3 d$ per star and step in principle. Cylinder 2 ns at $\chi = 128$ takes 31 min on a CPU and 4 min on the RTX 4060 in float32. On an H100, going from $\chi = 128$ to 256 only doubled the wall time, because small SVDs leave the GPU underused |
| Where it breaks | $q$ above about 30 on a single 80 GB GPU. Long anneals need large cores because correlations spread further | long anneals build more entanglement, so a fixed $\chi$ loses accuracy. In float32 they need the QR-based SVD driver ([page 5](05-validation.md)) |
| Good hardware | any GPU with 8 GB for $q \le 24$ | a 48 GB card such as an A6000 for $\chi = 256$ in float32; float64 needs twice the memory |

A rule of thumb: OC-CCS is the cheap and accurate tool at 2 ns and degrades at 20 ns, where the inverse reconstruction stops being PD. MPS-CCS is the tool for long anneals.

## How this repository implements it

| File | Role |
|---|---|
| `src/css_experiments/lattices.py` | lattice geometries, region enumeration, inclusion-exclusion weights |
| `src/css_experiments/core.py`, `core_conditional.py` | CPU reference evolution of one core, isolated or conditional |
| `src/css_experiments/cuda_engine.py`, `csrc/ccs_kernels.cu` | fused CUDA kernels that evolve many cores at once. Compiled on first use, in float32 (default) or float64 (`precision="float64"`) |
| `src/css_experiments/occcs.py` | OC-CCS driver, the three reconstructions, the error metric |
| `src/css_experiments/mps_ccs.py` | MPS-CCS set-up: partitions, block order, stars, block operators, time grid |
| `src/css_experiments/mps_ccs_torch.py` | the MPS-CCS engine in PyTorch, on a CUDA GPU (default) or the CPU, in complex64 or complex128 |
| `src/css_experiments/data.py` | loaders for the Zenodo data |
| `scripts/run_occcs.py`, `scripts/run_mps_ccs.py` | command-line drivers that save one result file per run or seed |

The counterdiabatic extension adds `cd.py`, `occcs_cd.py` and `mps_ccs_cd.py`, described on [page 6](06-cd-theory.md) and [page 7](07-cd-results.md). How to run everything is on [page 8](08-running.md).

---

Previous: [The experiment and the question](01-background.md) · [Contents](README.md) · Next: [Reproducing OC-CCS](03-oc-ccs-results.md)
