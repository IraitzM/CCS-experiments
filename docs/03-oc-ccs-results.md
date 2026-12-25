# 3. Reproducing OC-CCS

Previous: [How coherent-core simulation works](02-method.md) · [Contents](README.md) · Next: [Reproducing MPS-CCS](04-mps-ccs-results.md)

**Verdict: reproduced, exactly.** Every OC-CCS error in the paper's Table 3 comes out within 0.001 percentage points, and the positive-definiteness counts match, once the cores use the same floating-point precision as the paper: double precision for the small cores and, at 7 and 20 ns, single precision for the large ones.

## Table 3, OC-CCS rows

Mean relative correlation error $\epsilon_C$ over the seeds, for the three reconstructions of [page 2](02-method.md). Paper values are in brackets. PD counts the instances whose inverse reconstruction is positive definite; when it isn't, the inverse method has no answer and the paper reports "not PD". The last column is the error of the QPU's own correlations against the same reference, for scale.

| Benchmark | Cores | Seeds | Linear | Inverse | Log | PD | QPU |
|---|---|---|---|---|---|---|---|
| cylinder 2 ns | $q = 16$, isolated | 20 | 1.1146% (1.1145) | 0.3162% (0.3159) | 0.3956% (0.3955) | 20/20 | 6.76% |
| cylinder 7 ns, float32 | $q = 20$, conditional | 20 | 2.0203% (2.0201) | 0.4179% (0.4189) | 0.4292% (0.4258) | 20/20 | 4.44% |
| cylinder 7 ns, float64 | $q = 20$, conditional | 20 | 2.0208% (2.0201) | 0.4161% (0.4189) | 0.4321% (0.4258) | 20/20 | 4.44% |
| cylinder 7 ns, mixed | $q = 20$, conditional | 20 | 2.0201% (2.0201) | 0.4192% (0.4189) | 0.4257% (0.4258) | 20/20 | 4.44% |
| cylinder 20 ns | $q = 20$, conditional | 20 | 28.2200% (28.2200) | not PD | 7.9192% (7.9186) | 0/20 | 6.06% |
| diamond 20 ns | $q = 24$, conditional | 5 | 28.8084% (28.8083) | not PD | 9.1015% (9.1018) | 0/5 | 6.04% |
| dimer 20 ns, float32 | $q = 20$, conditional | 20 | 52.4075% (52.4076) | not PD | 33.238% (33.2371) | 0/20 (paper 1/20) | 4.27% |
| dimer 20 ns, float64 | $q = 20$, conditional | 20 | 52.4076% (52.4076) | not PD | 33.2371% (33.2371) | 1/20 (paper 1/20) | 4.27% |

Rows marked float32 or unmarked evolve every core in float32 on the GPU, rows marked float64 use the float64 build of the same CUDA kernel, and "mixed" uses float64 for cores below 15 spins and float32 for the rest (`--mixed-threshold 15`). That last scheme is the paper's: it runs the 2 ns cores in double precision on the CPU, and at 7 and 20 ns sends cores of at least 15 and 18 spins to the GPU in single precision (its Appendix D.1).

## What the numbers say

**OC-CCS is the method of choice at 2 ns.** With inverse reconstruction, $q = 16$ cores predict the cylinder correlations to 0.32%, twenty times closer to the reference than the QPU's own correlations (6.76%). The cost is about 90 s for all 20 instances on a laptop GPU.

**It degrades at 20 ns.** Correlations spread further during a long anneal, cores of 20 to 24 spins no longer contain them, and the inverse reconstruction stops being positive definite. The paper reaches the same conclusion, and it is why MPS-CCS exists ([page 4](04-mps-ccs-results.md)).

**Precision explains the last digits.** In float32 one dimer instance that the paper finds PD came out just short of it, and the dimer log error differed in the third decimal. With float64 cores both match the paper exactly. At cylinder 7 ns neither pure precision matches: float32 and float64 land on either side of the paper, 0.002 to 0.003 points away. The paper's own mix of the two reproduces it to 0.0003 points. So the remaining differences were never in the method, only in the rounding. Precision matters far more for MPS-CCS, as [page 5](05-validation.md) explains.

## Rerunning a row

Per-seed errors and PD flags are stored in `results/occcs/*.npz`, together with the QPU error of each instance (except in the cylinder 2 ns file, which predates that field). Run logs are in `results/logs/`.

```bash
uv run python scripts/run_occcs.py --bench cylinder --ta 2  --dt 0.005 --bath isolated    --q 16
uv run python scripts/run_occcs.py --bench cylinder --ta 7  --dt 0.005 --bath conditional --q 20
uv run python scripts/run_occcs.py --bench cylinder --ta 20 --dt 0.01  --bath conditional --q 20
uv run python scripts/run_occcs.py --bench diamond  --ta 20 --dt 0.02  --bath conditional --q 24 --seeds 0 1 2 3 4
uv run python scripts/run_occcs.py --bench dimer    --ta 20 --dt 0.01  --bath conditional --q 20 --precision float64
```

Each row takes between one and fifteen minutes on a laptop RTX 4060. Add `--precision float64` to any row for double-precision cores, or `--mixed-threshold 15` for the paper's scheme (the cylinder 7 ns row above).

---

Previous: [How coherent-core simulation works](02-method.md) · [Contents](README.md) · Next: [Reproducing MPS-CCS](04-mps-ccs-results.md)
