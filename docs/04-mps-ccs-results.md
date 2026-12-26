# 4. Reproducing MPS-CCS

Previous: [Reproducing OC-CCS](03-oc-ccs-results.md) · [Contents](README.md) · Next: [Validation and numerical lessons](05-validation.md)

**Verdict: reproduced.** At $\chi = 128$ our MPS-CCS matches or beats the paper's mean error on four of the five benchmarks. The diamond lattice is four times worse, which we trace to the block partition we had to invent for it. Our first float32 runs were far off at 7 and 20 ns. The cause turned out to be PyTorch's default GPU SVD, not single precision as such; with a different cuSOLVER driver float32 matches float64 to within 0.13 points on every seed, see [page 5](05-validation.md).

Every number on this page is float64 (`--precision float64`) unless marked otherwise, because we computed the tables before finding the SVD problem. They were computed on a rented H100 PCIe with ten jobs sharing the card, so a run alone is faster.

## $\chi = 128$, seeds 0 to 4 (paper Table 3)

| Benchmark | Seed 0 | 1 | 2 | 3 | 4 | Mean | Paper mean | QPU | Time per seed |
|---|---|---|---|---|---|---|---|---|---|
| cylinder 2 ns | 7.82% | 14.41% | 6.33% | 11.16% | 10.89% | **10.12%** | 11.50% | 6.79% | 820 s |
| cylinder 7 ns | 4.71% | 6.25% | 3.37% | 6.17% | 10.67% | **6.23%** | 5.2161% | 4.82% | 3202 s |
| cylinder 20 ns | 0.61% | 0.83% | 0.48% | 0.61% | 1.04% | **0.71%** | 1.0469% | 5.98% | 1009 s |
| diamond 20 ns | 5.78% | 11.44% | 8.80% | 4.31% | 5.00% | **7.07%** | 1.6679% | 6.04% | 1077 s |
| dimer 20 ns | 1.04% | 1.24% | 0.99% | 0.69% | 1.79% | **1.15%** | 1.2268% | 4.32% | 1626 s |

The QPU column is the error of the QPU's correlations for the same five seeds, for scale.

- **Cylinder 2 and 20 ns and the dimer match or beat the paper.** Cylinder 7 ns is one point above, well within the seed-to-seed spread.
- **At 20 ns MPS-CCS is far better than OC-CCS** (0.71% against 7.9% for the cylinder with log reconstruction, [page 3](03-oc-ccs-results.md)), and far better than the QPU. At 2 ns it is the other way round: $\chi = 128$ isn't enough there, and OC-CCS wins.
- **The diamond lattice is the exception.** It is the one benchmark whose block partition is our own heuristic rather than the paper's. At $\chi = 256$ the five-seed mean drops from 7.07% to 2.54% (seed 0: 5.78% to 1.82%), so the method works, it just needs a larger bond dimension with our partition.
- **Speed.** In float32 with the QR-based SVD driver on a laptop RTX 4060, cylinder 2 ns seed 0 takes 251 s (7.83%), against 1664 s in the paper. On the H100, float64 runs took 1.1 to 1.6 times as long as the same float32 runs.

## Error against $\chi$, seed 0 (paper Table 4)

| Benchmark | $\chi = 16$ | 32 | 64 | 128 | 256 | 256, mean of seeds 0 to 4 |
|---|---|---|---|---|---|---|
| cylinder 2 ns | 45.12% | 32.95% | 17.43% | 7.82% | 2.63% | 2.22% |
| cylinder 7 ns | | | | 4.71% | 2.26% | 2.49% |
| cylinder 20 ns | | | | 0.61% | 0.71% | 0.63% |
| diamond 20 ns | 82.63% | 38.50% | 17.74% | 5.78% | 1.82% | 2.54% |
| dimer 20 ns | 37.22% | 11.56% | 2.96% | 1.04% | 1.98% | 1.37% |

*Seed 0 in float64; the last column is float32 with the QR-based SVD driver, from the [error budget](05-validation.md) runs.*

At 2 and 7 ns the error falls steadily with $\chi$. For cylinder 2 ns the paper reports 61.592% at $\chi = 32$ and 11.267% at $\chi = 128$: our ordering is much better at small $\chi$ and about the same at 128. A float32 run at $\chi = 512$ for cylinder 2 ns, with the old SVD driver, gives 2.19%.

At 20 ns a larger $\chi$ alone barely helps: over five seeds the cylinder goes from 0.71% to 0.63% and the dimer *rises* from 1.15% to 1.37%. On the paper's grid, the error left at these bond dimensions comes as much from the time steps as from truncation. With half the time step, $\chi = 256$ brings both below 0.3%. [Page 5](05-validation.md) has the details.

Figure 5 of the paper puts its Table 4 numbers on an error against wall time plot. Panel (a) is cylinder 2 ns, where the paper's $\chi = 128$ point sits near 11% at about 1600 s.

<p align="center">
  <img src="https://arxiv.org/html/2612.39709v1/fig4_performance.svg" alt="Figure 5 of arXiv:2612.39709: relative correlation error against prediction wall time for the five benchmarks, comparing inverse OC-CCS, MPS-CCS at several bond dimensions, tensor networks and Advantage2" width="800">
</p>

*Error $\epsilon_C$ against prediction wall time for one disorder realization of each benchmark. Circles are inverse OC-CCS and squares are MPS-CCS at $\chi = 32$, 64 and 128 (also 16 for the diamond lattice). Horizontal lines mark the Advantage2 QPU and the tensor-network simulations the paper compares with. Figure 5 from F. T. B. Pérez, P. Bermejo and M. Cerezo, [arXiv:2612.39709](https://arxiv.org/abs/2612.39709) (2026), reproduced by link from arXiv.*

## Why finite-$\chi$ numbers differ from the paper

At fixed $\chi$ the error depends strongly on how spins are grouped into blocks and on the order of the blocks along the MPS ([page 2](02-method.md)). The paper's reproducibility archive, with its exact partitions and orderings, wasn't available to us. Our block order comes from our own heuristics, and for the diamond lattice so does the partition. Read our finite-$\chi$ numbers as "same method, different ordering".

How much does the ordering matter? The block order and the assignment of couplings to stars both use randomised heuristics. Changing their seed (`--order-seed 1` to 4; float32 with the old SVD driver, which is harmless at these small $\chi$; instance seed 0) gives:

| Benchmark | $\chi$ | Order seeds 0 to 4 | Range |
|---|---|---|---|
| cylinder 2 ns | 32 | 31.67, 32.32, 34.79, 38.03, 32.28% | 6.4 points |
| cylinder 2 ns | 64 | 16.76, 17.07, 18.87, 21.76, 17.31% | 5.0 points |
| diamond 20 ns | 32 | 36.52, 35.71, 34.63, 36.81, 36.50% | 2.2 points |
| dimer 20 ns | 32 | 9.03, 9.19, 8.84, 9.37% (order seed 0 not run) | 0.5 points |

So ordering moves the error by a few points at small $\chi$. That is real but much smaller than the gap to the paper at $\chi = 32$ (61.6% for cylinder 2 ns), so the paper's own partitions would still be needed to match Table 4 point by point.

## Where the runs are

Every run is one file per seed in `results/mps/<bench>_<ta>ns/<run>/seedNN.npz`, where `<run>` is `chi<chi>` plus `_order<k>` for a different ordering seed, `_f64` for float64, `_dt<f>` for a scaled time grid and `_gesvd` for float32 with the QR-based SVD driver. Each file holds the error, the wall time, the correlations and the device. Folders with neither `_f64` nor `_gesvd` hold the first float32 runs, made with PyTorch's default SVD and kept as evidence for [page 5](05-validation.md). `uv run python scripts/mps_summary.py > results/mps/summary.md` lists everything. The job lists we ran on the cloud are `sky/jobs_f64_tables.txt`, `sky/jobs_dt.txt`, the error budget's `sky/jobs_budget*.txt` and, for the first float32 batch, `sky/jobs_next_steps.txt`.

---

Previous: [Reproducing OC-CCS](03-oc-ccs-results.md) · [Contents](README.md) · Next: [Validation and numerical lessons](05-validation.md)
