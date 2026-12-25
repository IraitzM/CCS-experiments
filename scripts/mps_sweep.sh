#!/usr/bin/env bash
# MPS-CCS row of the paper's Table 3: chi=128, seeds 0-4, every benchmark, GPU backend, float64.
# Seeds already stored in results/mps/ are skipped, so the sweep can be resumed.
#   nohup scripts/mps_sweep.sh > results/logs/mps_sweep_chi128.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
for job in "cylinder 2" "dimer 20" "diamond 20" "cylinder 20" "cylinder 7"; do
  set -- $job
  PYTHONUNBUFFERED=1 uv run python scripts/run_mps_ccs.py --bench "$1" --ta "$2" --chi 128 \
      --seeds 0 1 2 3 4 --backend gpu --precision float64 2>&1 | grep --line-buffered -v " step "
done
