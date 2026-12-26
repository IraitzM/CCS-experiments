| Benchmark | Run | Seeds | Errors (%) | Mean error | Mean time | Device |
|---|---|---|---|---|---|---|
| cylinder 20ns | chi128 | 0,1,2,3,4 | 5.13, 3.56, 3.52, 3.33, 6.06 | 4.32% | 768 s | NVIDIA H100 PCIe |
| cylinder 20ns | chi128_dt0.25_gesvd | 0,1,2,3,4 | 1.13, 1.11, 0.87, 1.02, 2.05 | 1.23% | 5492 s | NVIDIA RTX A6000; Quadro RTX 6000 |
| cylinder 20ns | chi128_dt0.5_gesvd | 0,1,2,3,4 | 0.43, 0.80, 0.27, 0.38, 1.31 | 0.64% | 2340 s | NVIDIA GeForce RTX 4060 Laptop GPU; NVIDIA RTX A6000 |
| cylinder 20ns | chi128_f64 | 0,1,2,3,4 | 0.61, 0.83, 0.48, 0.61, 1.04 | 0.71% | 1009 s | NVIDIA H100 PCIe |
| cylinder 20ns | chi128_f64_dt0.5 | 0 | 0.44 | 0.44% | 1723 s | NVIDIA H100 PCIe |
| cylinder 20ns | chi128_gesvd | 0,1,2,3,4 | 0.60, 0.83, 0.49, 0.60, 1.03 | 0.71% | 1099 s | NVIDIA GeForce RTX 4060 Laptop GPU; NVIDIA RTX A6000 |
| cylinder 20ns | chi128_order1_gesvd | 0,1,2,3,4 | 0.64, 0.86, 0.54, 0.63, 0.98 | 0.73% | 1336 s | NVIDIA RTX A6000 |
| cylinder 20ns | chi128_order2_gesvd | 0,1,2,3,4 | 0.71, 0.83, 0.51, 0.61, 1.04 | 0.74% | 1330 s | NVIDIA RTX A6000 |
| cylinder 20ns | chi128_order3_gesvd | 0,1,2,3,4 | 0.68, 0.84, 0.53, 0.68, 1.19 | 0.78% | 1336 s | NVIDIA RTX A6000 |
| cylinder 20ns | chi128_order4_gesvd | 0,1,2,3,4 | 0.62, 0.88, 0.49, 0.63, 1.04 | 0.73% | 1328 s | NVIDIA RTX A6000 |
| cylinder 20ns | chi256 | 0 | 9.09 | 9.09% | 1215 s | NVIDIA H100 PCIe |
| cylinder 20ns | chi256_dt0.5_gesvd | 0,1,2,3,4 | 0.34, 0.26, 0.24, 0.24, 0.35 | 0.29% | 4009 s | NVIDIA RTX A6000; Quadro RTX 6000 |
| cylinder 20ns | chi256_f64 | 0 | 0.71 | 0.71% | 1826 s | NVIDIA H100 PCIe |
| cylinder 20ns | chi256_f64_dt0.5 | 0 | 0.32 | 0.32% | 2204 s | NVIDIA H100 PCIe |
| cylinder 20ns | chi256_gesvd | 0,1,2,3,4 | 0.71, 0.65, 0.49, 0.76, 0.53 | 0.63% | 2653 s | NVIDIA RTX A6000; Quadro RTX 6000 |
| cylinder 20ns | chi512 | 0 | 9.41 | 9.41% | 1437 s | NVIDIA H100 PCIe |
| cylinder 2ns | chi128 | 0,1,2,3,4 | 7.44, 14.15, 6.46, 10.55, 10.92 | 9.91% | 233 s | NVIDIA GeForce RTX 4060 Laptop GPU |
| cylinder 2ns | chi128_cpu | 0 | 7.86 | 7.86% | 1888 s | laptop CPU |
| cylinder 2ns | chi128_dt0.5_gesvd | 0,1,2,3,4 | 7.29, 12.71, 5.91, 9.83, 10.16 | 9.18% | 2081 s | NVIDIA GeForce RTX 4060 Laptop GPU; NVIDIA RTX A6000; Quadro RTX 6000 |
| cylinder 2ns | chi128_f64 | 0,1,2,3,4 | 7.82, 14.41, 6.33, 11.16, 10.89 | 10.12% | 820 s | NVIDIA H100 PCIe |
| cylinder 2ns | chi128_gesvd | 0,1,2,3,4 | 7.83, 14.37, 6.31, 11.19, 10.76 | 10.09% | 715 s | NVIDIA GeForce RTX 4060 Laptop GPU; NVIDIA RTX A6000 |
| cylinder 2ns | chi128_order1_gesvd | 0,1,2,3,4 | 8.71, 17.53, 6.82, 6.86, 10.20 | 10.02% | 859 s | NVIDIA RTX A6000 |
| cylinder 2ns | chi128_order2_gesvd | 0,1,2,3,4 | 9.82, 13.97, 6.23, 6.83, 10.92 | 9.55% | 884 s | NVIDIA RTX A6000 |
| cylinder 2ns | chi128_order3_gesvd | 0,1,2,3,4 | 9.52, 13.32, 6.26, 7.86, 9.91 | 9.37% | 886 s | NVIDIA RTX A6000 |
| cylinder 2ns | chi128_order4_gesvd | 0,1,2,3,4 | 8.67, 14.87, 6.12, 8.18, 10.85 | 9.74% | 907 s | NVIDIA RTX A6000 |
| cylinder 2ns | chi16 | 0 | 43.36 | 43.36% | 232 s | NVIDIA H100 PCIe |
| cylinder 2ns | chi16_f64 | 0 | 45.12 | 45.12% | 157 s | NVIDIA H100 PCIe |
| cylinder 2ns | chi256 | 0 | 3.16 | 3.16% | 1025 s | NVIDIA H100 PCIe |
| cylinder 2ns | chi256_f64 | 0 | 2.63 | 2.63% | 1748 s | NVIDIA H100 PCIe |
| cylinder 2ns | chi256_gesvd | 0,1,2,3,4 | 2.62, 2.88, 1.50, 1.67, 2.42 | 2.22% | 2077 s | NVIDIA RTX A6000; Quadro RTX 6000 |
| cylinder 2ns | chi32 | 0 | 31.67 | 31.67% | 289 s | NVIDIA H100 PCIe |
| cylinder 2ns | chi32_cpu | 0 | 32.25 | 32.25% | 104 s | laptop CPU |
| cylinder 2ns | chi32_f64 | 0 | 32.95 | 32.95% | 229 s | NVIDIA H100 PCIe |
| cylinder 2ns | chi32_order1 | 0 | 32.32 | 32.32% | 385 s | NVIDIA H100 PCIe |
| cylinder 2ns | chi32_order2 | 0 | 34.79 | 34.79% | 400 s | NVIDIA H100 PCIe |
| cylinder 2ns | chi32_order3 | 0 | 38.03 | 38.03% | 422 s | NVIDIA H100 PCIe |
| cylinder 2ns | chi32_order4 | 0 | 32.28 | 32.28% | 462 s | NVIDIA H100 PCIe |
| cylinder 2ns | chi512 | 0 | 2.19 | 2.19% | 1704 s | NVIDIA H100 PCIe |
| cylinder 2ns | chi64 | 0 | 16.76 | 16.76% | 392 s | NVIDIA H100 PCIe |
| cylinder 2ns | chi64_f64 | 0 | 17.43 | 17.43% | 486 s | NVIDIA H100 PCIe |
| cylinder 2ns | chi64_order1 | 0 | 17.07 | 17.07% | 563 s | NVIDIA H100 PCIe |
| cylinder 2ns | chi64_order2 | 0 | 18.87 | 18.87% | 599 s | NVIDIA H100 PCIe |
| cylinder 2ns | chi64_order3 | 0 | 21.76 | 21.76% | 585 s | NVIDIA H100 PCIe |
| cylinder 2ns | chi64_order4 | 0 | 17.31 | 17.31% | 590 s | NVIDIA H100 PCIe |
| cylinder 7ns | chi128 | 0,1,2,3,4 | 9.16, 12.59, 7.79, 11.92, 15.24 | 11.34% | 2036 s | NVIDIA H100 PCIe |
| cylinder 7ns | chi128_dt0.5_gesvd | 0,1,2,3,4 | 5.97, 6.89, 4.74, 7.18, 12.22 | 7.40% | 7968 s | NVIDIA RTX A6000; Quadro RTX 6000 |
| cylinder 7ns | chi128_f64 | 0,1,2,3,4 | 4.71, 6.25, 3.37, 6.17, 10.67 | 6.23% | 3202 s | NVIDIA H100 PCIe |
| cylinder 7ns | chi128_gesvd | 0,1,2,3,4 | 4.73, 6.25, 3.38, 6.26, 10.78 | 6.28% | 4058 s | NVIDIA GeForce RTX 4060 Laptop GPU; NVIDIA RTX A6000; Quadro RTX 6000 |
| cylinder 7ns | chi128_order1_gesvd | 0,1,2,3,4 | 4.66, 6.33, 3.29, 6.14, 11.03 | 6.29% | 4562 s | NVIDIA RTX A6000; Quadro RTX 6000 |
| cylinder 7ns | chi128_order2_gesvd | 0,1,2,3,4 | 5.65, 5.68, 3.39, 6.25, 10.99 | 6.39% | 4621 s | NVIDIA RTX A6000; Quadro RTX 6000 |
| cylinder 7ns | chi128_order3_gesvd | 0,1,2,3,4 | 5.73, 5.23, 3.39, 5.55, 11.10 | 6.20% | 3911 s | NVIDIA RTX A6000 |
| cylinder 7ns | chi128_order4_gesvd | 0,1,2,3,4 | 4.68, 5.27, 3.38, 5.62, 10.96 | 5.98% | 4660 s | NVIDIA RTX A6000; Quadro RTX 6000 |
| cylinder 7ns | chi256 | 0 | 18.16 | 18.16% | 4177 s | NVIDIA H100 PCIe |
| cylinder 7ns | chi256_f64 | 0 | 2.26 | 2.26% | 5573 s | NVIDIA H100 PCIe |
| cylinder 7ns | chi256_gesvd | 0,1,2,3,4 | 2.32, 2.44, 1.48, 1.96, 4.25 | 2.49% | 6243 s | NVIDIA RTX A6000 |
| diamond 20ns | chi128 | 0,1,2,3,4 | 9.17, 8.49, 12.14, 7.06, 5.65 | 8.50% | 982 s | NVIDIA H100 PCIe |
| diamond 20ns | chi128_dt0.25_gesvd | 0,1,2,3,4 | 6.47, 9.90, 8.18, 4.20, 4.88 | 6.73% | 6237 s | NVIDIA RTX A6000; Quadro RTX 6000 |
| diamond 20ns | chi128_dt0.5_gesvd | 0,1,2,3,4 | 6.19, 10.70, 8.51, 4.29, 4.98 | 6.93% | 2784 s | NVIDIA GeForce RTX 4060 Laptop GPU; NVIDIA RTX A6000; Quadro RTX 6000 |
| diamond 20ns | chi128_f64 | 0,1,2,3,4 | 5.78, 11.44, 8.80, 4.31, 5.00 | 7.07% | 1077 s | NVIDIA H100 PCIe |
| diamond 20ns | chi128_gesvd | 0,1,2,3,4 | 5.86, 11.33, 8.76, 4.40, 4.98 | 7.07% | 1297 s | NVIDIA GeForce RTX 4060 Laptop GPU; NVIDIA RTX A6000 |
| diamond 20ns | chi128_order1_gesvd | 0,1,2,3,4 | 5.76, 11.45, 8.88, 4.38, 4.98 | 7.09% | 1450 s | NVIDIA RTX A6000 |
| diamond 20ns | chi128_order2_gesvd | 0,1,2,3,4 | 5.81, 11.27, 8.85, 4.40, 4.97 | 7.06% | 1465 s | NVIDIA RTX A6000 |
| diamond 20ns | chi128_order3_gesvd | 0,1,2,3,4 | 5.74, 11.03, 8.83, 4.40, 4.98 | 7.00% | 1462 s | NVIDIA RTX A6000 |
| diamond 20ns | chi128_order4_gesvd | 0,1,2,3,4 | 5.74, 11.53, 8.94, 4.40, 4.97 | 7.12% | 1472 s | NVIDIA RTX A6000 |
| diamond 20ns | chi16 | 0 | 80.86 | 80.86% | 327 s | NVIDIA H100 PCIe |
| diamond 20ns | chi16_f64 | 0 | 82.63 | 82.63% | 244 s | NVIDIA H100 PCIe |
| diamond 20ns | chi256 | 0 | 14.72 | 14.72% | 1743 s | NVIDIA H100 PCIe |
| diamond 20ns | chi256_dt0.5_gesvd | 0,1,2,3,4 | 2.14, 5.06, 2.65, 1.72, 1.73 | 2.66% | 6252 s | NVIDIA RTX A6000; Quadro RTX 6000 |
| diamond 20ns | chi256_f64 | 0 | 1.82 | 1.82% | 2694 s | NVIDIA H100 PCIe |
| diamond 20ns | chi256_gesvd | 0,1,2,3,4 | 1.83, 5.34, 2.44, 1.56, 1.53 | 2.54% | 2436 s | NVIDIA RTX A6000 |
| diamond 20ns | chi32 | 0 | 36.52 | 36.52% | 502 s | NVIDIA H100 PCIe |
| diamond 20ns | chi32_f64 | 0 | 38.50 | 38.50% | 341 s | NVIDIA H100 PCIe |
| diamond 20ns | chi32_order1 | 0 | 35.71 | 35.71% | 627 s | NVIDIA H100 PCIe |
| diamond 20ns | chi32_order2 | 0 | 34.63 | 34.63% | 655 s | NVIDIA H100 PCIe |
| diamond 20ns | chi32_order3 | 0 | 36.81 | 36.81% | 677 s | NVIDIA H100 PCIe |
| diamond 20ns | chi32_order4 | 0 | 36.50 | 36.50% | 679 s | NVIDIA H100 PCIe |
| diamond 20ns | chi512 | 0 | 16.66 | 16.66% | 4050 s | NVIDIA H100 PCIe |
| diamond 20ns | chi64 | 0 | 15.37 | 15.37% | 763 s | NVIDIA H100 PCIe |
| diamond 20ns | chi64_f64 | 0 | 17.74 | 17.74% | 735 s | NVIDIA H100 PCIe |
| dimer 20ns | chi128 | 0,1,2,3,4 | 3.56, 8.74, 7.25, 8.85, 13.61 | 8.40% | 1362 s | NVIDIA H100 PCIe |
| dimer 20ns | chi128_dt0.25_gesvd | 0,1,2,3,4 | 1.67, 2.39, 0.93, 1.28, 2.26 | 1.70% | 6865 s | NVIDIA RTX A6000 |
| dimer 20ns | chi128_dt0.5_gesvd | 0,1,2,3,4 | 0.95, 1.95, 0.47, 1.11, 2.06 | 1.31% | 3240 s | NVIDIA GeForce RTX 4060 Laptop GPU; NVIDIA RTX A6000 |
| dimer 20ns | chi128_f64 | 0,1,2,3,4 | 1.04, 1.24, 0.99, 0.69, 1.79 | 1.15% | 1626 s | NVIDIA H100 PCIe |
| dimer 20ns | chi128_f64_dt0.5 | 0 | 0.86 | 0.86% | 2363 s | NVIDIA H100 PCIe |
| dimer 20ns | chi128_gesvd | 0,1,2,3,4 | 0.98, 1.26, 0.97, 0.69, 1.84 | 1.15% | 1862 s | NVIDIA GeForce RTX 4060 Laptop GPU; NVIDIA RTX A6000 |
| dimer 20ns | chi128_order1_gesvd | 0,1,2,3,4 | 0.97, 1.26, 0.97, 0.70, 1.86 | 1.15% | 2283 s | NVIDIA RTX A6000 |
| dimer 20ns | chi128_order2_gesvd | 0,1,2,3,4 | 0.94, 1.23, 0.93, 0.70, 1.84 | 1.13% | 2178 s | NVIDIA RTX A6000 |
| dimer 20ns | chi128_order3_gesvd | 0,1,2,3,4 | 0.93, 1.28, 0.93, 0.69, 1.84 | 1.13% | 2205 s | NVIDIA RTX A6000 |
| dimer 20ns | chi128_order4_gesvd | 0,1,2,3,4 | 0.97, 1.24, 0.91, 0.69, 1.84 | 1.13% | 2170 s | NVIDIA RTX A6000 |
| dimer 20ns | chi16 | 0 | 37.07 | 37.07% | 627 s | NVIDIA H100 PCIe |
| dimer 20ns | chi16_f64 | 0 | 37.22 | 37.22% | 327 s | NVIDIA H100 PCIe |
| dimer 20ns | chi256 | 0 | 9.11 | 9.11% | 2131 s | NVIDIA H100 PCIe |
| dimer 20ns | chi256_dt0.5_gesvd | 0,1,2,3,4 | 0.16, 0.20, 0.17, 0.19, 0.62 | 0.27% | 6282 s | NVIDIA RTX A6000; Quadro RTX 6000 |
| dimer 20ns | chi256_f64 | 0 | 1.98 | 1.98% | 3322 s | NVIDIA H100 PCIe |
| dimer 20ns | chi256_gesvd | 0,1,2,3,4 | 1.99, 1.22, 1.37, 1.42, 0.85 | 1.37% | 3869 s | NVIDIA RTX A6000; Quadro RTX 6000 |
| dimer 20ns | chi32 | 0 | 9.49 | 9.49% | 887 s | NVIDIA H100 PCIe |
| dimer 20ns | chi32_f64 | 0 | 11.56 | 11.56% | 518 s | NVIDIA H100 PCIe |
| dimer 20ns | chi32_order1 | 0 | 9.03 | 9.03% | 1025 s | NVIDIA H100 PCIe |
| dimer 20ns | chi32_order2 | 0 | 9.19 | 9.19% | 985 s | NVIDIA H100 PCIe |
| dimer 20ns | chi32_order3 | 0 | 8.84 | 8.84% | 976 s | NVIDIA H100 PCIe |
| dimer 20ns | chi32_order4 | 0 | 9.37 | 9.37% | 922 s | NVIDIA H100 PCIe |
| dimer 20ns | chi64 | 0 | 5.78 | 5.78% | 1169 s | NVIDIA H100 PCIe |
| dimer 20ns | chi64_f64 | 0 | 2.96 | 2.96% | 950 s | NVIDIA H100 PCIe |
