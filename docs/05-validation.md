# 5. Validation and numerical lessons

Previous: [Reproducing MPS-CCS](04-mps-ccs-results.md) · [Contents](README.md) · Next: [Counterdiabatic driving: the ideas](06-cd-theory.md)

The results on pages 3, 4 and 7 rest on the checks below. Along the way, four lessons turned out to matter for the conclusions, so they get their own sections: the GPU SVD driver in float32, the time grid at 20 ns, the accuracy of the reference itself, and an error budget that puts all the sources side by side.

## The checks

All automated checks use small synthetic lattices, so they run without the Zenodo data: `uv run python -m unittest discover -s tests -t .` (16 tests, about 30 s once the CUDA kernels are compiled; the first run compiles them). GPU tests skip themselves on machines without CUDA, and the CI workflow runs the rest on every push.

| Check | Result | Where |
|---|---|---|
| MPS-CCS on the CPU (float32) against exact float64 Trotter evolution, 8 spins, no truncation | $3 \times 10^{-6}$ max correlation difference | `test_cpu_matches_exact_without_truncation` |
| MPS-CCS GPU against CPU, same system | below $10^{-4}$ | `test_gpu_matches_cpu` |
| MPS-CCS GPU in float64 against exact Trotter, same system | $6 \times 10^{-8}$, against $7 \times 10^{-6}$ in float32 | `test_gpu_float64_matches_exact_closely` |
| CUDA core kernel against the CPU core evolution | below $10^{-4}$ in float32, below $10^{-9}$ in float64 | `test_isolated_core_matches_cpu`, `test_double_precision_core_matches_cpu_closely` |
| Pauli algebra of the CD code: commutators, traces, locality of the strings | exact | `test_commutator_and_inner`, `test_gauge_strings_are_local` |
| First-order CD on one spin, which is exact there (variational, Chebyshev with the exact gap, per-string) | ground-state probability above 0.9999 | three tests in `test_cd.py` |
| Higher CD orders and per-string coefficients help on a 3-spin chain; Floquet modulation approaches first-order CD | as expected | `test_higher_orders_help_on_a_chain`, `test_local_coefficients`, `test_floquet_modulation_approaches_first_order_cd` |
| OC-CCS core engine with CD strings against the exact small-system simulator, 6 spins | below $10^{-5}$ (the two codes prepare the initial state with different solvers) | `test_single_core_matches_small_system` |

Checks we ran by hand, once:

| Check | Result |
|---|---|
| MPS-CCS imaginary-time initial state against the exact ground state | state difference $10^{-8}$ |
| MPS-CCS GPU against exact Trotter, 16-spin cylinder slice, 40 steps, no truncation, float32 | $1.9 \times 10^{-3}$. Round-off accumulating over steps, which foreshadowed the next section |
| CD core engine against `SmallSystem` on a 10-spin slice of a real instance (bare, second-order global, first-order local) | $3 \times 10^{-7}$ |
| OC-CCS with CD terms, $q = 12$, against the exact 16-spin evolution | 0.07% to 0.20% correlation error ([page 7](07-cd-results.md)) |
| `scripts/download_data.py` against the data used for the results | byte-identical files |

## Lesson 1: single precision is fine, the default GPU SVD is not

Our OC-CCS kernels and our first MPS-CCS runs used float32, which is the natural choice on a GPU. For OC-CCS it barely matters: in float64 one dimer instance becomes positive definite, as in the paper, nothing else moves by more than 0.003 percentage points, and the paper's own mix of precisions reproduces its last digits ([page 3](03-oc-ccs-results.md)).

Our first float32 MPS-CCS runs were a different story. At 7 and 20 ns they were off by up to ten times, and more bond dimension made the error *worse*, which is the opposite of what truncation error does:

| Cylinder 20 ns, seed 0 | $\chi = 128$ | 256 | 512 |
|---|---|---|---|
| float32, first version | 5.13% | 9.09% | 9.41% |
| float64 | 0.61% | 0.71% | |

The paper propagates its MPS amplitudes in single precision too, and reaches 1.05% at cylinder 20 ns, so float32 as such couldn't be the problem. To find what was, `scripts/precision_study.py` runs one anneal and records, step by step, how much norm each star step loses and how much weight the truncation actually discards. In float64 the two agree, as they should. In our float32 runs the norm loss was about 70 times the discarded weight: something other than truncation was eating the state. Doing every QR and SVD in float64 while keeping float32 amplitudes made the excess disappear, which pointed at the matrix factorisations.

The culprit is PyTorch's default SVD on CUDA. For matrices of our sizes it calls cuSOLVER's Jacobi solver (`gesvdj`), and in single precision the singular vectors it returns are orthogonal only to about $10^{-3}$. cuSOLVER's QR-based solver (`gesvd`) gets about $3 \times 10^{-5}$ on the same matrices:

| complex64 matrix | `gesvdj` (PyTorch default) | `gesvd` |
|---|---|---|
| $64 \times 256$ | $7 \times 10^{-5}$ | $8 \times 10^{-6}$ |
| $256 \times 512$ | $1.2 \times 10^{-3}$ | $2.8 \times 10^{-5}$ |
| $512 \times 1024$ | $3.8 \times 10^{-3}$ | $4.2 \times 10^{-5}$ |

*Orthogonality error $\lVert U^\dagger U - I \rVert$ of the left singular vectors, for random matrices with an MPS-like decaying spectrum, on an RTX 4060.*

Every star step does several SVDs and an anneal has hundreds to thousands of steps, so the error compounds. It also grows with matrix size, which is why larger $\chi$ made things worse. Switching the driver fixes it, with the amplitudes still in float32:

| Seed 0, $\chi = 128$ | float32, `gesvdj` | float32, `gesvd` | float64 |
|---|---|---|---|
| cylinder 2 ns | 7.44% | 7.83% | 7.82% |
| cylinder 7 ns | 9.16% | 4.73% | 4.71% |
| cylinder 20 ns | 5.13% | 0.60% | 0.61% |
| diamond 20 ns | 9.17% | 5.86% | 5.78% |
| dimer 20 ns | 3.56% | 0.98% | 1.04% |

So the paper's choice of single precision is sound. The backend now picks `gesvd` automatically for float32 on CUDA (`--svd auto`, the default), and a regression test checks the orthogonality. Float32 with `gesvd` is also several times faster than float64: cylinder 20 ns at $\chi = 128$ takes 6 minutes on a laptop RTX 4060. The tables on [page 4](04-mps-ccs-results.md) were computed in float64 before we found this, and the float32 runs above agree with them: over seeds 0 to 4, $\epsilon_C$ differs by at most 0.13 percentage points on any seed. At 2 ns the old float32 number happened to land closer to the paper; that was luck, since the SVD noise could push the error either way.

## Lesson 2: at 20 ns, grid and bond dimension must be refined together

The 20 ns runs use the paper's variable time grid (its Appendix D.2): steps of 0.025 ns up to 9 ns, 0.05 ns up to 11 ns and 0.1 ns after that. `--dt-scale 0.5` halves every step and `--dt-scale 0.25` quarters it. Over seeds 0 to 4, in float32 with the QR-based SVD driver:

| Mean $\epsilon_C$, seeds 0 to 4 | Paper grid, $\chi = 128$ | Paper grid, $\chi = 256$ | Half step, $\chi = 128$ | Half step, $\chi = 256$ | Quarter step, $\chi = 128$ |
|---|---|---|---|---|---|
| cylinder 20 ns | 0.71% | 0.63% | 0.64% | **0.29%** | 1.23% |
| diamond 20 ns | 7.07% | 2.54% | 6.93% | 2.66% | 6.73% |
| dimer 20 ns | 1.15% | 1.37% | 1.31% | **0.27%** | 1.70% |

Refining one thing alone gains little. A finer grid at $\chi = 128$ doesn't help, and the quarter step makes the cylinder and the dimer worse. A larger $\chi$ on the paper's grid helps the diamond, whose error is mostly truncation, but not the dimer. Only the two together take the cylinder and the dimer below 0.3%.

The likely reason is that every step ends with a truncation, so more steps mean more truncations. At fixed $\chi$ a finer grid trades a smaller step error for more accumulated truncation error, and the two roughly cancel. So at 20 ns, getting below about 0.5% needs both a finer grid and $\chi \ge 256$. The paper's own 20 ns numbers use its grid, so they carry the same limit. The paper notes a related limit on the reference side: for the cylinder at 20 ns, the published reference correlations at $\chi_{\mathrm{ref}} = 512$ and 724 coincide, so their convergence can't be checked that way either.

## Lesson 3: at 2 ns the reference is the limit

Every error on these pages is measured against the MPS reference, so how good is the reference? The Zenodo record ships it at a ladder of bond dimensions, which lets us measure its convergence directly (`scripts/reference_convergence.py`). For each benchmark we compare each rung with the top one, fit a power law in $\chi$ per seed, and extrapolate how far the top rung still is from $\chi \to \infty$:

| Benchmark | Reference used | Change from the next rung down | Extrapolated error of the reference | QPU against the reference (20 seeds) |
|---|---|---|---|---|
| cylinder 2 ns | $\chi = 1024$ | 0.84% (from 724) | 0.38% (up to 0.75% on one seed) | 6.76% |
| cylinder 7 ns | $\chi = 1024$ | 0.27% (from 724) | 0.10% | 4.44% |
| cylinder 20 ns | $\chi = 724$ | 0.00% (from 512) | below 0.01% | 6.06% |
| diamond 20 ns | $\chi = 1024$ | 0.11% (from 724) | 0.04% | 6.78% |
| dimer 20 ns | $\chi = 724$ | 0.07% (from 512) | 0.02% | 4.27% |

At 2 ns the reference is still moving: its own estimated error, about 0.4%, is as large as the best coherent-core error against it (OC-CCS, 0.316%). Below that level, a better simulation can't be told apart from a worse one using this reference. At 7 and 20 ns the reference's bond-dimension error is 0.1% or less, well below every simulation error on these pages, so there the comparisons are limited by the simulations themselves. Two caveats: the extrapolation covers only the reference's bond dimension, not its own time step or integrator, and the power-law fit uses three rungs, so take the numbers as estimates within a factor of 2. In every case the QPU's distance from the reference, 4 to 7%, is ten or more times larger than the reference's own uncertainty.

## Lesson 4: the error budget

With the reference pinned down, we can split the MPS-CCS error into its sources. For each benchmark and each of seeds 0 to 4 we ran MPS-CCS at $\chi = 128$ and changed one thing at a time: $\chi = 256$, half the time step, four other block orderings, and float64 in place of float32. Each source below is the distance between the two runs, in percent of the reference norm (the units of $\epsilon_C$), as a mean and spread over the five seeds. Most runs were on Lambda (`sky/jobs_budget*.txt`), a few seed-0 runs on a laptop, and `scripts/error_budget.py` builds the table.

| Benchmark | $\epsilon_C$, $\chi = 128$ | $\epsilon_C$, $\chi = 256$ | Truncation ($\chi$ 128 to 256) | Grid change (halved) | Block ordering (std of 5) | float32 against float64 | Reference | QPU against reference |
|---|---|---|---|---|---|---|---|---|
| cylinder 2 ns | 10.1 ± 3.2 | 2.2 ± 0.6 | 8.8 ± 3.1 | 2.2 ± 0.6 | 1.0 ± 0.7 | 0.26 | 0.38 | 6.8 |
| cylinder 7 ns | 6.2 ± 2.8 | 2.5 ± 1.1 | 4.1 ± 1.8 | 1.8 ± 0.3 | 0.32 ± 0.23 | 0.23 | 0.10 | 4.8 |
| cylinder 20 ns | 0.71 ± 0.22 | 0.63 ± 0.11 | 0.53 ± 0.43 | 0.60 ± 0.10 | 0.04 | 0.04 | below 0.01 | 6.0 |
| diamond 20 ns | 7.1 ± 3.0 | 2.5 ± 1.6 | 4.7 ± 1.7 | 0.85 ± 0.46 | 0.06 | 0.32 | 0.04 | 6.0 |
| dimer 20 ns | 1.2 ± 0.4 | 1.4 ± 0.4 | 1.4 ± 0.5 | 1.1 ± 0.3 | 0.02 | 0.08 | 0.02 | 4.3 |

![MPS-CCS error budget](figures/error_budget.svg)

*One panel per benchmark, on a log axis. A dot is the mean over five seeds and its whisker spans them. The solid line is $\epsilon_C$ at $\chi = 128$, the dotted line $\epsilon_C$ at $\chi = 256$, and the dashed line the QPU's distance from the reference, all over the same seeds.*

Four things stand out.

1. **Truncation dominates at 2 and 7 ns and on the diamond.** There the step from $\chi = 128$ to 256 moves the correlations by most of $\epsilon_C$. At 20 ns on the cylinder and the dimer, truncation and the grid change are about the same size. Precision (once the SVD driver is fixed) and the reference are ten or more times smaller, and the block ordering only matters at 2 ns.
2. **$\chi = 128$ can't referee the QPU at short times, $\chi = 256$ can.** At 2 and 7 ns and on the diamond, $\chi = 128$ is as far from the reference as the QPU is, so on its own it can't say which of the two is closer to the true dynamics. At $\chi = 256$ the error drops to 2.2 to 2.5%, two to three times below the QPU. At 20 ns on the cylinder and the dimer, $\chi = 128$ is already 4 to 8 times closer to the reference than the QPU.
3. **The "grid change" line is mostly truncation noise.** A pure time-step error would shrink when the step is halved again, and $\epsilon_C$ would fall. Instead, at $\chi = 128$ halving the step raises $\epsilon_C$ at 7 ns (6.3% to 7.4%), and a quarter step raises it at 20 ns (Lesson 2). Each grid takes a different path through the truncations, so this line measures how sensitive the truncated run is to its own history, not the step size.
4. **The QPU's deviation is partly systematic.** At 7 ns Advantage1 and Advantage2 agree to 1.4% while both sit 4.4 to 4.7% from the reference. At 20 ns they differ by 12%, and Advantage1 is twice as far from the reference as Advantage2 (13.4% against 6.1%, over 20 seeds).

A source we haven't put in is shot noise on the QPU side: it needs the number of reads behind each published correlation matrix, which the data release doesn't state.

---

Previous: [Reproducing MPS-CCS](04-mps-ccs-results.md) · [Contents](README.md) · Next: [Counterdiabatic driving: the ideas](06-cd-theory.md)
