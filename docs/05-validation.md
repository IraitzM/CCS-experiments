# 5. Validation and numerical lessons

Previous: [Reproducing MPS-CCS](04-mps-ccs-results.md) · [Contents](README.md) · Next: [Counterdiabatic driving: the ideas](06-cd-theory.md)

The results on pages 3, 4 and 7 rest on the checks below. Along the way, two numerical effects turned out to be large enough to change the conclusions, so they get their own sections: float32 round-off in MPS-CCS, and the time grid at 20 ns.

## The checks

All automated checks use small synthetic lattices, so they run without the Zenodo data: `uv run python -m unittest discover -s tests -t .` (13 tests, about 30 s once the CUDA kernels are compiled; the first run compiles them). GPU tests skip themselves on machines without CUDA, and the CI workflow runs the rest on every push.

| Check | Result | Where |
|---|---|---|
| MPS-CCS on the CPU against exact float64 Trotter evolution, 8 spins, no truncation | $3 \times 10^{-7}$ max correlation difference | `test_cpu_matches_exact_without_truncation` |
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

## Lesson 1: our MPS-CCS needs double precision

Our OC-CCS kernels and our first MPS-CCS runs used float32, which is the natural choice on a GPU. For OC-CCS it barely matters: in float64 one dimer instance becomes positive definite, as in the paper, nothing else moves by more than 0.003 percentage points, and the paper's own mix of precisions reproduces its last digits ([page 3](03-oc-ccs-results.md)).

Our MPS-CCS is different. Each time step does an SVD on every bond, and the 7 and 20 ns anneals take 490 to 1400 steps. The round-off of each SVD is small, but it accumulates, and by the end of a long anneal it is larger than the truncation error we are trying to measure. The clearest sign was that more bond dimension made the error *worse*:

| Cylinder 20 ns, seed 0 | $\chi = 128$ | 256 | 512 |
|---|---|---|---|
| float32 | 5.13% | 9.09% | 9.41% |
| float64 | 0.61% | 0.71% | |

And across the whole $\chi = 128$ table, mean over seeds 0 to 4:

| Benchmark | Ours, float32 | Ours, float64 | Paper (float32) |
|---|---|---|---|
| cylinder 2 ns | 9.91% | 10.12% | 11.50% |
| cylinder 7 ns | 11.34% | 6.23% | 5.22% |
| cylinder 20 ns | 4.32% | 0.71% | 1.05% |
| diamond 20 ns | 8.50% | 7.07% | 1.67% |
| dimer 20 ns | 8.40% | 1.15% | 1.23% |

At 2 ns, with 400 steps and a large truncation error, the two precisions agree within the seed-to-seed spread. At 7 and 20 ns our float32 is off by up to a factor of seven.

Here is the catch: the paper propagates its MPS amplitudes in single precision too, and evaluates only the final correlations in double precision, exactly as our float32 path does. Yet its float32 numbers at 20 ns are as good as our float64 ones. So it isn't float32 as such that fails, it is *our* float32 implementation, which accumulates round-off much faster than the authors'. We haven't pinned down why. Candidates are the parity symmetry sectors the paper keeps in its QR and SVD steps (they make each decomposition smaller), the order in which stars are applied and the bond re-canonicalised, and the GPU SVD routine. Until that is found, the GPU backend takes `--precision float64`, and every table number uses it. We had earlier seen a $10^{-3}$ float32 drift on 16 spins and judged it harmless; at 64 spins and hundreds of steps it isn't.

## Lesson 2: the 20 ns time grid sets a floor

Even in float64, the 20 ns error stopped improving between $\chi = 128$ and 256 (cylinder 0.61% to 0.71%, dimer 1.04% to 1.98%). The 20 ns runs use the paper's variable time grid (its Appendix D.2): steps of 0.025 ns up to 9 ns, 0.05 ns up to 11 ns and 0.1 ns after that. With `--dt-scale 0.5`, which halves every step, the expected order comes back:

| Seed 0 | Paper grid, $\chi = 128$ | Paper grid, $\chi = 256$ | Half step, $\chi = 128$ | Half step, $\chi = 256$ |
|---|---|---|---|---|
| cylinder 20 ns | 0.61% | 0.71% | 0.44% | 0.32% |
| dimer 20 ns | 1.04% | 1.98% | 0.86% | |

So at 20 ns and $\chi \ge 128$ the time-step error is as large as the truncation error, and the two don't simply add, which is how $\chi = 128$ can look better than 256 on the coarse grid. Any claim of convergence below about 1% at 20 ns needs a finer grid than the paper's. The paper's own 20 ns numbers use the same grid, so they carry the same floor. The paper notes a related limit on the reference side: for the cylinder at 20 ns, the published reference correlations at $\chi_{\mathrm{ref}} = 512$ and 724 coincide, so their convergence can't be checked that way either.

---

Previous: [Reproducing MPS-CCS](04-mps-ccs-results.md) · [Contents](README.md) · Next: [Counterdiabatic driving: the ideas](06-cd-theory.md)
