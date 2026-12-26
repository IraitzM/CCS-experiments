#!/usr/bin/env bash
# Error budget for MPS-CCS at chi = 128, instance seed 0, float32 with the QR-based SVD:
# time step (half grid), block ordering (order seeds 1-4), and one chi = 256 check.
set -e
cd "$(dirname "$0")/.."
run() { uv run python scripts/run_mps_ccs.py --backend gpu --seeds ${SEEDS:-0} "$@"; }
for b in "cylinder 2" "cylinder 20" "diamond 20" "dimer 20" "cylinder 7"; do
  set -- $b
  run --bench $1 --ta $2 --chi 128 --dt-scale 0.5
done
run --bench cylinder --ta 20 --chi 256
for o in 1 2 3 4; do
  for b in "cylinder 2" "cylinder 20" "diamond 20" "dimer 20" "cylinder 7"; do
    set -- $b
    run --bench $1 --ta $2 --chi 128 --order-seed $o
  done
done
