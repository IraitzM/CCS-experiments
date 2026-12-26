# Documentation

This folder tells the story of the project in order: what experiment is being simulated, how coherent-core simulation works, what we reproduced from the paper, what we learnt about the numerics along the way, and how the counterdiabatic extension turned out. Each page links to the next one, so you can read it front to back, or jump straight to the part you need.

## Reading order

| # | Page | What you'll find |
|---|---|---|
| 1 | [The experiment and the question](01-background.md) | The D-Wave quench experiment, the three lattices, the Hamiltonian, units, the error metric and where the data come from |
| 2 | [How coherent-core simulation works](02-method.md) | OC-CCS and MPS-CCS step by step, their hardware limits, and how this repository implements them |
| 3 | [Reproducing OC-CCS](03-oc-ccs-results.md) | Paper Table 3, OC-CCS rows: matched to 0.001 percentage points once the precision matches the paper's |
| 4 | [Reproducing MPS-CCS](04-mps-ccs-results.md) | Paper Tables 3 and 4, MPS-CCS rows: the $\chi = 128$ table, convergence in $\chi$, the time grid and block ordering |
| 5 | [Validation and numerical lessons](05-validation.md) | The checks behind every claim, and four numerical lessons: the GPU SVD driver, the 20 ns time grid, the reference's own error and the error budget |
| 6 | [Counterdiabatic driving: the ideas](06-cd-theory.md) | Gauge potentials, nested commutators, four ways to choose the coefficients, and CD inside coherent cores |
| 7 | [Counterdiabatic driving: the results](07-cd-results.md) | Exact 12-spin studies, the comparison of variants, and CD-assisted anneals on the full 64-spin cylinder |
| 8 | [Running everything](08-running.md) | Setup, data, tests, the command behind every number, and rented GPUs with SkyPilot on Lambda |
| 9 | [Conclusions](09-conclusions.md) | What was achieved, in three figures |
| | [References](references.md) | Every paper, dataset and tool we cite |

## The short version

King et al. annealed 50 to 64 spin glasses on a D-Wave QPU for 2, 7 and 20 ns and measured the final spin-spin correlations. Pérez, Bermejo and Cerezo showed that a classical computer can predict those correlations by simulating only *coherent cores* of the dynamics, either as many overlapping state vectors (OC-CCS) or as a blocked matrix product state (MPS-CCS).

**Reproduction.** We wrote both methods from scratch in Python, CUDA and PyTorch. All OC-CCS errors of the paper's Table 3 come out within 0.001 percentage points once our cores use the same mix of single and double precision as the paper ([page 3](03-oc-ccs-results.md)). The MPS-CCS row at $\chi = 128$ matches or beats the paper on four of five benchmarks; the fifth (diamond lattice) depends on a block partition we had to invent ([page 4](04-mps-ccs-results.md)).

**Four numerical lessons.** Single precision is fine for MPS-CCS, as the paper says, but not with PyTorch's default GPU SVD, whose errors pile up over a long anneal and made our first float32 runs up to ten times worse. At 20 ns, getting below about 0.5% needs a finer time grid than the paper's and $\chi \ge 256$ together. At 2 ns the MPS reference is itself uncertain by about 0.4%, as much as the best coherent-core error against it. And an error budget over five seeds puts every source side by side: truncation dominates at short times, and there $\chi = 128$ is as far from the reference as the QPU, while $\chi = 256$ is two to three times closer ([page 5](05-validation.md)).

**Extension.** Adding counterdiabatic (CD) terms makes a 2 ns anneal end much closer to the ground state. On the full 64-spin cylinder, third-order CD cuts the residual energy by 2.0× with global coefficients and by 3.2× with per-string coefficients. The gain fades at longer anneal times, and CD lowers the entanglement only slightly, so it doesn't make the simulation cheaper ([page 7](07-cd-results.md)).

## Where the evidence lives

| Claim | Data | Script |
|---|---|---|
| OC-CCS errors, per seed | `results/occcs/*.npz` | `scripts/run_occcs.py` |
| MPS-CCS errors and correlations, per seed | `results/mps/<bench>_<ta>ns/<run>/seedNN.npz`, summary in `results/mps/summary.md` | `scripts/run_mps_ccs.py`, `scripts/mps_summary.py` |
| CD on 12-spin slices | `results/cd/small_study_n12.*`, `results/cd/variants_n12.json` | `scripts/cd_small_study.py`, `scripts/cd_variants_study.py` |
| CD on the full cylinder | `results/cd/occcs_cylinder.jsonl` | `scripts/cd_occcs_full.py` |
| Summaries of the CD runs | `results/cd/small_study_n12.md`, `results/cd/variants.md` | `scripts/cd_summary.py`, `scripts/cd_variants_summary.py` |
| Reference convergence | `results/budget/reference_convergence.json` | `scripts/reference_convergence.py` |
| Error budget | `results/budget/budget.md`, `results/budget/budget.json`, `docs/figures/error_budget.svg` | `scripts/error_budget.py`, `scripts/budget_figure.py` |
| Reproduction summary figure | `docs/figures/reproduction.svg` | `scripts/summary_figure.py` |
| CD with MPS-CCS, $\chi$ ladder | `results/cd/mps/*.npz`, `results/cd/mps_ladder.md` | `scripts/cd_mps_study.py`, `scripts/cd_mps_figure.py` |
| Run logs | `results/logs/` | |

Follow-up work (plan, literature, pending steps to extend the work, a summary for the paper's authors and a draft short communication) is in [research/](research/plan.md); the open items are listed in [research/next-steps.md](research/next-steps.md).

Back to the [project README](../README.md).
