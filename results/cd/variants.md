# Counterdiabatic variants

## Exact 12-spin slices

### $t_a$ = 2 ns

Means over 3 lattices x 3 seeds. Gain = $P_{gs}$ / bare $P_{gs}$ per instance, then geometric mean.

| variant | strings | $P_{gs}$ gain | residual energy | $\Delta S_{max}$ (bits) |
|---|---|---|---|---|
| bare | - | 1.00 | 0.368 | +0.00 |
| var-1 | - | 1.91 | 0.255 | -0.07 |
| var-2 | - | 3.16 | 0.185 | -0.20 |
| var-3 | - | 4.57 | 0.143 | -0.37 |
| cheb-1 | - | 1.54 | 0.301 | -0.06 |
| cheb-2 | - | 3.90 | 0.201 | -0.31 |
| cheb-3 | - | 5.67 | 0.216 | -0.40 |
| cheb-oracle-1 | - | 1.60 | 0.294 | -0.06 |
| cheb-oracle-2 | - | 4.24 | 0.189 | -0.34 |
| cheb-oracle-3 | - | 6.68 | 0.208 | -0.47 |
| local-1 | 28 | 6.69 | 0.150 | -0.20 |
| local-2 | 97 | 15.24 | 0.065 | -0.85 |
| local-3 | 344 | 22.23 | 0.036 | -1.33 |
| floquet-10 | - | 1.52 | 0.349 | +0.08 |
| floquet-30 | - | 1.78 | 0.263 | -0.03 |
| floquet-100 | - | 1.81 | 0.264 | -0.03 |

### $t_a$ = 7 ns

Means over 3 lattices x 3 seeds. Gain = $P_{gs}$ / bare $P_{gs}$ per instance, then geometric mean.

| variant | strings | $P_{gs}$ gain | residual energy | $\Delta S_{max}$ (bits) |
|---|---|---|---|---|
| bare | - | 1.00 | 0.110 | +0.00 |
| var-1 | - | 1.07 | 0.102 | -0.05 |
| var-2 | - | 1.17 | 0.091 | -0.11 |
| var-3 | - | 1.29 | 0.081 | -0.20 |
| cheb-1 | - | 1.03 | 0.107 | -0.02 |
| cheb-2 | - | 1.16 | 0.094 | -0.12 |
| cheb-3 | - | 1.39 | 0.084 | -0.26 |
| cheb-oracle-1 | - | 1.03 | 0.107 | -0.02 |
| cheb-oracle-2 | - | 1.21 | 0.089 | -0.15 |
| cheb-oracle-3 | - | 1.56 | 0.066 | -0.39 |
| local-1 | 28 | 1.52 | 0.079 | -0.13 |
| local-2 | 97 | 2.21 | 0.048 | -0.54 |
| local-3 | 344 | 2.90 | 0.031 | -0.88 |

## Full 64-spin cylinder, 2 ns, OC-CCS with isolated cores

| variant | $q$ | seeds | residual energy (inverse) | residual energy (log) | time per seed (s) |
|---|---|---|---|---|---|
| bare | 12 | 5 | 0.455 | 0.456 | 33 |
| var-1 | 12 | 5 | 0.354 | 0.356 | 33 |
| var-3 | 12 | 5 | 0.222 | 0.223 | 154 |
| local-1 | 12 | 5 | 0.301 | 0.303 | 35 |
| local-2 | 12 | 5 | 0.191 (4 seeds) | 0.196 | 146 |
| local-3 | 12 | 5 | 0.147 (2 seeds) | 0.141 | 251 |
| bare | 16 | 1 | 0.487 | 0.487 | 417 |
| var-1 | 16 | 1 | 0.385 | 0.386 | 419 |
| var-3 | 16 | 1 | 0.249 | 0.249 | 2150 |
| local-1 | 16 | 1 | 0.323 | 0.323 | 423 |
| local-2 | 16 | 1 | 0.212 | 0.212 | 979 |

Bare OC-CCS error against the MPS reference (inverse): q=12 seed 0: 0.517%, q=12 seed 1: 0.951%, q=12 seed 2: 0.738%, q=12 seed 3: 0.574%, q=12 seed 4: 0.650%, q=16 seed 0: 0.258%
