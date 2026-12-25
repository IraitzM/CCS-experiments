# 9. Next steps

Previous: [Running everything](08-running.md) · [Contents](README.md) · Next: [References](references.md)

What's done, what's open, and where the extension could go. Open items are roughly in order of value for effort.

## Done

- **OC-CCS Table 3**, all five benchmarks, to 0.001 percentage points, including the paper's mixed-precision scheme ([page 3](03-oc-ccs-results.md)).
- **MPS-CCS Table 3 row at $\chi = 128$**, all five benchmarks in float64, and **Table 4** from $\chi = 16$ to 256, on a rented H100 ([page 4](04-mps-ccs-results.md)).
- **Block ordering sensitivity**, four extra orderings at $\chi = 32$ and 64 ([page 4](04-mps-ccs-results.md)).
- **The 20 ns floor** traced to the paper's time grid ([page 5](05-validation.md)).
- **Counterdiabatic extension**: global, Chebyshev and per-string coefficients and Floquet modulation on exact slices, and CD inside OC-CCS cores on the full cylinder, up to third order ([page 7](07-cd-results.md)).
- **Housekeeping**: tests in CI on every push, MIT licence.

## Finish the reproduction

1. **Why our float32 MPS-CCS drifts.** The paper propagates in single precision and still reaches 1.05% at cylinder 20 ns; our float32 path gets 4.3% and needs float64 ([page 5](05-validation.md)). Compare the two paths step by step on a 20-spin system against exact evolution, and try parity symmetry sectors (next item), a different SVD routine and re-orthogonalising more often. Fixing it would make the large runs up to 1.6 times cheaper.
2. **Symmetry sectors in MPS-CCS.** The paper keeps parity sectors in its QR and SVD steps. Adding them would roughly halve the cost of each SVD, and might be what keeps the paper's float32 stable.
3. **The diamond partition.** Diamond 20 ns at $\chi = 128$ is four times the paper's error (7.1% against 1.7%), and $\chi = 256$ brings seed 0 down to 1.8%. Try other partitions of the diamond lattice, or ask the authors for theirs. Their partitions and orderings would also let us match Table 4 point by point.
4. **A finer time grid at 20 ns.** The paper's grid puts a floor of about 0.5 to 1% under the 20 ns errors. Rerun the 20 ns tables with `--dt-scale 0.5` (about 1.5 times the cost) and check convergence with 0.25.

## Grow the counterdiabatic extension

5. **The other lattices at full scale.** Repeat the full-scale CD runs on the diamond and dimer lattices. They need an exact or near-exact ground energy for the residual, for example from a MaxSAT or branch-and-bound solver, since our ring dynamic program only works for the cylinder.
6. **CD with MPS-CCS.** At 7 and 20 ns OC-CCS isn't accurate enough, so CD at those times needs MPS-CCS with the CD strings as extra MPOs. The strings act on up to six spins across two or three blocks, which fits the star structure.
7. **Slower, realistic Floquet.** Our quadrature modulation needs tens of GHz at 2 ns. Combine it with longer anneals, or with the higher-order constructions of Petiziol, Mintert and Wimberger, to see how much survives at modulation rates of hundreds of MHz.
8. **Performance guarantees in practice.** Finžgar et al. bound the error of the Chebyshev expansion in terms of the gap. We haven't checked how tight that bound is on these spin glasses.

---

Previous: [Running everything](08-running.md) · [Contents](README.md) · Next: [References](references.md)
