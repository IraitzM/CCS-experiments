# 9. Conclusions

Previous: [Running everything](08-running.md) · [Contents](README.md) · Next: [References](references.md)

What the project achieved, in three pictures. The details and the evidence are on the pages linked from each section.

## 1. Both methods reproduce the paper

<p align="center">
  <img src="figures/reproduction.svg" alt="Two dot plots, one row per benchmark, error on a log axis. Left, OC-CCS: our dots sit inside the paper's rings on all five benchmarks. Right, MPS-CCS at chi 128: our dots sit next to the paper's on the cylinder and dimer benchmarks and to the right of it on the diamond; our chi 256 dots are lower everywhere except the dimer. A grey tick marks the QPU's distance from the reference in each row" width="760">
</p>

*Mean error against the MPS reference, on a log axis. The paper's values are from its Table 3; ours are from `results/` (OC-CCS over all seeds, MPS-CCS over seeds 0 to 4). The grey tick is how far the QPU data sit from the same reference. Drawn by `scripts/summary_figure.py`.*

- **OC-CCS matches to 0.001 percentage points** on all five benchmarks, once the cores use the paper's mix of single and double precision ([page 3](03-oc-ccs-results.md)).
- **MPS-CCS at $\chi = 128$ matches or beats the paper on four of five benchmarks.** The diamond lattice is the exception, because we had to invent its block partition. At $\chi = 256$ it drops to 2.5% ([page 4](04-mps-ccs-results.md)).
- **Where OC-CCS works (2 and 7 ns), it is 10 to 20 times closer to the reference than the QPU.** At 20 ns the cores are too small to capture the long-range correlations, and MPS-CCS takes over.

## 2. The error budget says which digits to trust

<p align="center">
  <img src="figures/error_budget.svg" alt="MPS-CCS error budget, one panel per benchmark on a log axis, with the error sources as dots against lines for chi 128, chi 256 and the QPU" width="760">
</p>

*Every error source of MPS-CCS side by side, over five seeds ([page 5](05-validation.md)).*

- **Truncation dominates.** At 2 and 7 ns and on the diamond, $\chi = 128$ is as far from the reference as the QPU is, so it can't referee the hardware. $\chi = 256$ is two to three times closer.
- **Single precision is fine, but not with PyTorch's default GPU SVD.** Its Jacobi solver made our first float32 runs up to ten times worse. With the QR-based driver, float32 agrees with float64.
- **The reference has its own error.** At cylinder 2 ns it is uncertain by about 0.4%, as large as the best coherent-core error against it.
- **At 20 ns, getting below 0.5% needs half the paper's time step and $\chi = 256$ together.** Either one alone gains little.

## 3. Counterdiabatic driving helps the anneal, not the simulation

<p align="center">
  <img src="figures/cd_full_cylinder.svg" alt="Residual energy at 2 ns for the bare anneal and five CD variants, on 12-spin slices and on the full 64-spin cylinder; every CD variant lowers it, per-string coefficients the most" width="620">
</p>

*Residual energy at 2 ns on the 64-spin cylinder, lower is better ([page 7](07-cd-results.md)).*

- **CD gets a 2 ns anneal much closer to the ground state.** On the full cylinder, third-order CD cuts the residual energy by 2.0 times with global coefficients and by 3.2 times with one coefficient per Pauli string.
- **The gain fades with anneal time,** because the CD term scales with the sweep rate. It is large at 2 ns and only a few percent at 20 ns.

<p align="center">
  <img src="figures/cd_mps_ladder.svg" alt="Left: peak bond entropy against chi, slightly lower with CD. Right: change of the correlations when chi doubles, slightly smaller with CD" width="680">
</p>

*Peak entanglement and $\chi$ convergence of MPS-CCS with and without CD ([page 7](07-cd-results.md)).*

- **CD lowers the entanglement only slightly** (0.3 to 0.6 bits), while each step costs 4 to 35 times more. So CD doesn't make these anneals cheaper to simulate classically.
- **Producing the useful CD terms on hardware is the real obstacle.** They contain $Y$ operators, and generating them from the existing $X$ and $Z$ controls needs modulation at tens of GHz.

## In one paragraph

Coherent-core simulation is reproducible from the paper and its data alone: both methods land on the published numbers, and the one gap traces back to a missing block partition. Comparing any method with the King et al. data needs an error budget, because at short anneal times the truncation error, the reference's own error and the QPU's distance are all of the same size. Counterdiabatic terms improve fast anneals markedly, but they don't make them easier to simulate. What's still open is collected in [research/next-steps.md](research/next-steps.md).

---

Previous: [Running everything](08-running.md) · [Contents](README.md) · Next: [References](references.md)
