# 7. Counterdiabatic driving: the results

Previous: [Counterdiabatic driving: the ideas](06-cd-theory.md) · [Contents](README.md) · Next: [Running everything](08-running.md)

**Verdict.** At 2 ns, CD makes the anneal end much closer to the ground state, and the gain survives on the full 64-spin cylinder: third-order CD cuts the residual energy there by 2.0× with global coefficients and by 3.2× with per-string coefficients, the best of the four schemes. [Page 6](06-cd-theory.md) shows what the CD terms look like and why they help. At 20 ns CD barely matters. And CD doesn't make coherent-core simulation meaningfully cheaper.

All energies on this page are residual energies $(E - E_0)/\lvert E_0 \rvert$ of the classical spin-glass problem: 0 means the anneal ended in the ground state. $P_0$ is the probability of the ground state, and $S_{\max}$ the largest half-cut entanglement entropy reached during the anneal.

## Step 1: global CD on exact 12-spin slices

We first took connected 12-spin slices of the real instances (seeds 0 to 2 of each lattice), and evolved them exactly with global variational CD of orders 1 to 3 (`scripts/cd_small_study.py`, summary in `results/cd/small_study_n12.md`). The last column of the full table measures how far the CD-assisted final correlations sit from the bare-anneal ones.

<details>
<summary>Full table: every slice, anneal time and CD order</summary>

| Slice | $t_a$ | CD order | $P(\text{ground})$ | Residual energy | Peak entanglement (bits) | Change in correlations |
|---|---|---|---|---|---|---|
| cylinder | 2 ns | 0 | 0.020 | 0.443 | 3.73 | - |
| cylinder | 2 ns | 1 | 0.040 | 0.325 | 3.63 | 33% |
| cylinder | 2 ns | 2 | 0.080 | 0.229 | 3.46 | 73% |
| cylinder | 2 ns | 3 | 0.139 | 0.164 | 3.21 | 109% |
| cylinder | 7 ns | 0 | 0.201 | 0.140 | 3.08 | - |
| cylinder | 7 ns | 1 | 0.216 | 0.130 | 3.02 | 4% |
| cylinder | 7 ns | 2 | 0.243 | 0.115 | 2.91 | 10% |
| cylinder | 7 ns | 3 | 0.284 | 0.098 | 2.78 | 17% |
| cylinder | 20 ns | 0 | 0.600 | 0.042 | 2.18 | - |
| cylinder | 20 ns | 1 | 0.603 | 0.041 | 2.17 | 0% |
| cylinder | 20 ns | 2 | 0.608 | 0.040 | 2.16 | 1% |
| cylinder | 20 ns | 3 | 0.616 | 0.039 | 2.14 | 2% |
| diamond | 2 ns | 0 | 0.020 | 0.420 | 3.57 | - |
| diamond | 2 ns | 1 | 0.049 | 0.260 | 3.44 | 40% |
| diamond | 2 ns | 2 | 0.088 | 0.173 | 3.30 | 73% |
| diamond | 2 ns | 3 | 0.122 | 0.133 | 3.19 | 95% |
| diamond | 7 ns | 0 | 0.144 | 0.120 | 3.11 | - |
| diamond | 7 ns | 1 | 0.158 | 0.108 | 3.07 | 5% |
| diamond | 7 ns | 2 | 0.179 | 0.093 | 3.02 | 11% |
| diamond | 7 ns | 3 | 0.200 | 0.082 | 2.95 | 16% |
| diamond | 20 ns | 0 | 0.388 | 0.034 | 2.39 | - |
| diamond | 20 ns | 1 | 0.391 | 0.033 | 2.38 | 1% |
| diamond | 20 ns | 2 | 0.396 | 0.033 | 2.37 | 1% |
| diamond | 20 ns | 3 | 0.402 | 0.032 | 2.35 | 3% |
| dimer | 2 ns | 0 | 0.035 | 0.242 | 3.87 | - |
| dimer | 2 ns | 1 | 0.051 | 0.179 | 3.81 | 17% |
| dimer | 2 ns | 2 | 0.067 | 0.154 | 3.71 | 31% |
| dimer | 2 ns | 3 | 0.090 | 0.132 | 3.58 | 47% |
| dimer | 7 ns | 0 | 0.281 | 0.071 | 3.27 | - |
| dimer | 7 ns | 1 | 0.292 | 0.068 | 3.24 | 2% |
| dimer | 7 ns | 2 | 0.303 | 0.066 | 3.20 | 4% |
| dimer | 7 ns | 3 | 0.318 | 0.062 | 3.14 | 8% |
| dimer | 20 ns | 0 | 0.726 | 0.017 | 2.31 | - |
| dimer | 20 ns | 1 | 0.728 | 0.017 | 2.31 | 0% |
| dimer | 20 ns | 2 | 0.730 | 0.016 | 2.30 | 0% |
| dimer | 20 ns | 3 | 0.733 | 0.016 | 2.29 | 1% |

</details>

The pattern is the same on all three lattices:

- **At 2 ns, CD helps a lot.** Third order cuts the residual energy by 1.8× (dimer) to 3.2× (diamond) and multiplies the ground-state probability by 2.5 to 7. On the cylinder, a 2 ns anneal with third-order CD ends about as close to the ground state as a bare 7 ns anneal.
- **Each order adds roughly the same improvement,** and the fit stays stable up to order 3.
- **At 20 ns, CD barely matters** (a few percent). The gauge term scales as $\dot s = 1/t_a$, and what is left at 20 ns comes from small gaps that a local expansion can't fix. Grabarits, Balducci and del Campo make the same point.
- **The final correlations change a lot at 2 ns** (up to a 109% relative change at third order), which is the caveat of [page 6](06-cd-theory.md) in numbers: a CD-assisted anneal is a different experiment.

## Step 2: four ways to choose the coefficients

Next we compared the four coefficient schemes of [page 6](06-cd-theory.md) on the same nine slices, at 2 and 7 ns (`scripts/cd_variants_study.py`, summary in `results/cd/variants.md`). The $P_0$ gain is the ground-state probability divided by the bare value, per instance, averaged geometrically; the other columns are plain means. $\Delta S_{\max}$ is the change in peak entanglement against the bare anneal.

| Variant | Order | Fitted coefficients | 2 ns: $P_0$ gain | 2 ns: residual energy | 2 ns: $\Delta S_{\max}$ (bits) | 7 ns: $P_0$ gain | 7 ns: residual energy | 7 ns: $\Delta S_{\max}$ (bits) |
|---|---|---|---|---|---|---|---|---|
| bare | - | - | 1.00 | 0.368 | +0.00 | 1.00 | 0.110 | +0.00 |
| global variational | 1 | 1 | 1.91 | 0.255 | -0.07 | 1.07 | 0.102 | -0.05 |
| global variational | 2 | 2 | 3.16 | 0.185 | -0.20 | 1.17 | 0.091 | -0.11 |
| global variational | 3 | 3 | 4.57 | 0.143 | -0.37 | 1.29 | 0.081 | -0.20 |
| Chebyshev | 1 | none, fixed | 1.54 | 0.301 | -0.06 | 1.03 | 0.107 | -0.02 |
| Chebyshev | 2 | none, fixed | 3.90 | 0.201 | -0.31 | 1.16 | 0.094 | -0.12 |
| Chebyshev | 3 | none, fixed | 5.67 | 0.216 | -0.40 | 1.39 | 0.084 | -0.26 |
| Chebyshev, exact gap | 1 | none, fixed | 1.60 | 0.294 | -0.06 | 1.03 | 0.107 | -0.02 |
| Chebyshev, exact gap | 2 | none, fixed | 4.24 | 0.189 | -0.34 | 1.21 | 0.089 | -0.15 |
| Chebyshev, exact gap | 3 | none, fixed | 6.68 | 0.208 | -0.47 | 1.56 | 0.066 | -0.39 |
| per-string variational | 1 | 29 | 6.69 | 0.150 | -0.20 | 1.52 | 0.079 | -0.13 |
| per-string variational | 2 | 97 | 15.24 | 0.065 | -0.85 | 2.21 | 0.048 | -0.54 |
| per-string variational | 3 | 344 | 22.23 | 0.036 | -1.33 | 2.90 | 0.031 | -0.88 |
| Floquet, 10 GHz | 1 | 1 | 1.52 | 0.349 | +0.08 |  |  |  |
| Floquet, 30 GHz | 1 | 1 | 1.78 | 0.263 | -0.03 |  |  |  |
| Floquet, 100 GHz | 1 | 1 | 1.81 | 0.264 | -0.03 |  |  |  |

- **Per-string coefficients win by a wide margin.** First order, with nothing but $Y_i Z_j$ terms, already beats third-order global CD. Third order multiplies the ground-state probability by 22 at 2 ns and cuts the residual energy tenfold.
- **Chebyshev and variational coefficients are close.** Chebyshev puts more weight on the ground state (higher gain) but leaves a little more residual energy at third order, because the polynomial is tuned to the gap rather than to the whole spectrum. Knowing the exact gap helps only modestly. Its real strengths, the error guarantee and needing no fit, matter more on hardware than in simulation.
- **Floquet modulation works, but only fast.** At 30 GHz the modulated anneal recovers most of the first-order gain (1.78 against 1.91), with modulation amplitudes up to about 2.6 GHz, half the peak transverse field. At 10 GHz the higher-order corrections eat a third of it. Both rates are far beyond what annealer control lines can do today.

## Step 3: the full 64-spin cylinder

Slices of 12 spins have many boundary spins with few neighbours, so we checked whether the gains survive on the real lattice. With the CD strings inside OC-CCS cores ([page 6](06-cd-theory.md)), we ran CD-assisted 2 ns anneals on the full cylinder, seeds 0 to 4, with $q = 12$ isolated cores (`scripts/cd_occcs_full.py`).

**Is OC-CCS accurate for CD anneals?** On a 16-spin piece of the cylinder that we can also evolve exactly, $q = 12$ OC-CCS reproduces the CD-assisted correlations to 0.07% (per-string order 1), 0.16% (per-string order 2) and 0.20% (global order 3) with inverse reconstruction. The bare anneal gets 0.001%. On the full lattice, repeating seed 0 with $q = 16$ cores changes no residual energy by more than 0.002. And the bare rows agree with the MPS reference to 0.5 to 0.95% in correlations, as in Table 3.

| Variant | Residual energy (inverse) | Residual energy (log) | Reduction | Time per seed (RTX 4060) |
|---|---|---|---|---|
| bare | 0.455 | 0.456 | | 33 s |
| global variational, order 1 | 0.354 | 0.356 | 1.3× | 33 s |
| global variational, order 3 | 0.222 | 0.223 | 2.0× | 154 s |
| per-string, order 1 | 0.301 | 0.303 | 1.5× | 35 s |
| per-string, order 2 | 0.191\* | 0.196 | 2.4× | 146 s |
| per-string, order 3 | 0.147\* | 0.141 | 3.2× | 251 s |

\* The inverse reconstruction needs a positive-definite combined matrix, and with strong per-string CD a few seeds miss it: seed 4 at order 2, seeds 2 and 4 at order 3. Those inverse means are over the remaining seeds (4 and 2), so for these rows the log column, defined on all five seeds, is the fairer one, and the reduction is computed from it. Order 3 uses a weight stride of 4, like order 2.

Third-order per-string CD is the best variant on the full lattice too: it brings the residual energy from 0.456 to 0.141, 37% below third-order global CD, for about 7.5 times the cost of a bare run.

<p align="center">
  <img src="figures/cd_full_cylinder.svg" alt="Horizontal bar chart of residual energy for six variants, bare anneal and global and per-string CD of several orders, comparing 12-spin cylinder slices simulated exactly with the full 64-spin cylinder simulated with OC-CCS. Every CD variant lowers the residual energy in both, but per-string coefficients gain much less on the full lattice than on the slices" width="650">
</p>

*Residual energy at 2 ns on the cylinder: exact 12-spin slices (seeds 0 to 2) against the full 64-spin lattice with OC-CCS and log reconstruction (seeds 0 to 4). CD helps in both, and per-string coefficients win in both, but by much less on the full lattice.*

- **The 2 ns gains survive at 64 spins.** Third-order global CD halves the residual energy, close to the factor on the cylinder slices (2.0 against 2.7).
- **Per-string coefficients still win, by less.** At equal order 3, per-string CD ends 37% below global CD (0.141 against 0.223), against a factor of 3 on the cylinder slices (0.052 against 0.164). Even second-order per-string CD beats third-order global CD (0.196 against 0.223). Small slices have many boundary spins with few neighbours, and per-string coefficients can adapt to them. In the bulk of the lattice the local environments look more alike, so a single global coefficient loses less. The 16-spin check rules out the core reconstruction as the cause.

## Does CD make simulation cheaper?

On 12-spin slices, global CD lowers the peak entanglement by 0.3 to 0.5 bits and per-string CD by up to 1.3 bits. To see whether that survives at full size, MPS-CCS now runs with the CD strings inside the evolution (`src/css_experiments/mps_ccs_cd.py`). A Hermitian Pauli string $Q$ with $Q^2 = I$ evolves as $e^{-iaQ} = \cos a\, I - i \sin a\, Q$, a sum of two product operators, which is exactly the shape of a star. So strings across blocks reuse the star machinery and strings inside one block become local matrices. Half of the CD strings go before the couplings and half after, in reverse order, which keeps the splitting second order in the time step. `tests/test_mps_ccs_cd.py` checks this against exact evolution on 8 spins.

We then ran the 64-spin cylinder at 2 ns at $\chi$ = 32, 64 and 128 with five seeds, plus $\chi = 256$ for first-order per-string CD (two seeds) and $\chi$ = 32 and 64 for second-order per-string CD (three seeds), on Lambda (`sky/jobs_cd_part*.txt`, `scripts/cd_mps_study.py`):

![Entanglement and chi convergence with CD](figures/cd_mps_ladder.svg)

*Left: the largest bond entropy reached during the anneal. Right: how much the correlations change when $\chi$ doubles, in percent of the reference norm. Points are means over seeds and whiskers are one standard deviation. The bare point at $\chi = 128$ on the right uses the $\chi = 128$ and 256 runs of the [error budget](05-validation.md).*

| | $\chi$ | Residual energy | Peak entropy (bits) | Change to $2\chi$ | Run time |
|---|---|---|---|---|---|
| bare | 128 | 0.447 | 5.90 | 8.8% | 860 s |
| global variational, order 1 | 128 | 0.352 | 5.60 | | 3650 s |
| per-string, order 1 | 128 | 0.300 | 5.48 | 6.3% | 3650 s |
| bare | 64 | 0.423 | 5.35 | 18.3% | 600 s |
| per-string, order 2 | 64 | 0.186 | 4.77 | | 14150 s |

(Run times are on a shared A6000, with 12 jobs per GPU.) The answer is the same as on the small slices: CD lowers the entanglement, but not by enough to pay for itself.

- **The entanglement drops, modestly.** At $\chi = 128$, first-order CD lowers the peak entropy by 0.3 to 0.4 bits, and at $\chi = 64$ second-order per-string CD lowers it by 0.6 bits. At $\chi = 32$ every variant sits near the ceiling and the difference is below 0.2 bits.
- **Truncation still costs about as much.** Doubling $\chi$ from 128 moves the correlations by 6.3% with per-string CD against 8.8% bare, and by 15 to 17% against 18% from $\chi = 64$. CD runs converge a little faster in $\chi$, but every variant still needs $\chi \ge 256$ for errors of a few percent at 2 ns.
- **Each step costs more.** First-order CD adds 240 strings to the 120 couplings and makes a run 4 to 6 times slower, and second-order per-string CD (1120 strings, up to 3 spins each) 24 to 35 times slower. That is far more than the less than a doubling of $\chi$ the lower entanglement would save.
- **Low $\chi$ biases the energy down.** The residual energy grows with $\chi$ for every variant (0.398, 0.423 and 0.447 bare at $\chi$ = 32, 64 and 128) and approaches what OC-CCS with $q = 12$ gives on the same five seeds (0.455 bare, 0.354 global and 0.301 per-string, order 1). So low-$\chi$ MPS makes any anneal look better than it is. The CD gain itself is stable: at every $\chi$, first-order per-string CD cuts the residual energy by about a third, as OC-CCS also finds.

So pure CD does not make these anneals easy to simulate with coherent cores: it makes them better and only slightly less entangled. The next question is what happens with system size and CD order at a fixed target error, as planned in [direction 1](research/plan.md).

## What we take from it

- CD is worth it for fast anneals: at 2 ns it cuts the distance to the ground state of a 64-spin spin glass by a factor of 2 to 3, with terms that act on at most six spins.
- Giving each Pauli string its own coefficient is the most effective choice we tried, and it stays cheap to compute because all the matrices are precomputed once.
- The obstacle is hardware, not physics. The useful terms contain $Y$ operators, and producing them from the existing $X$ and $Z$ controls needs modulation at tens of GHz. The [pending steps](research/next-steps.md) list what we'd try.

## Reproduce

```bash
uv run python scripts/cd_small_study.py --n 12 --seeds 0 1 2 --out results/cd/small_study_n12.json   # ~30 min, CPU
uv run python scripts/cd_summary.py results/cd/small_study_n12.json
uv run python scripts/cd_variants_study.py --workers 9      # ~45 min on 9 CPU cores
uv run python scripts/cd_occcs_full.py --q 12               # ~55 min on a laptop GPU
uv run python scripts/cd_variants_summary.py                # writes results/cd/variants.md
uv run python scripts/cd_mps_study.py --bench cylinder --ta 2 --chi 128 --variant local-1 --seed 0   # one point of the chi ladder, ~1 h on a GPU
uv run --group docs python scripts/cd_mps_figure.py         # figure and results/cd/mps_ladder.md
```

---

Previous: [Counterdiabatic driving: the ideas](06-cd-theory.md) · [Contents](README.md) · Next: [Running everything](08-running.md)
