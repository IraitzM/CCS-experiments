#!/usr/bin/env bash
# Error budget, precision line: float32 with the QR-based SVD driver against the
# float64 runs already in results/mps (seed 0, chi = 128).
set -e
cd "$(dirname "$0")/.."
for spec in "cylinder 2" "cylinder 7" "diamond 20" "dimer 20" "cylinder 20"; do
  set -- $spec
  uv run python scripts/run_mps_ccs.py --bench $1 --ta $2 --chi 128 --seeds 0 --backend gpu --svd gesvd
done
