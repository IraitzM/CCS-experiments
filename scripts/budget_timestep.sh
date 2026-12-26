#!/usr/bin/env bash
# Error budget, time-step line: OC-CCS at the paper's step and at half of it.
# Cores are exact apart from the time step, so the difference isolates the Trotter error.
set -e
cd "$(dirname "$0")/.."
run() { uv run python scripts/run_occcs.py "$@" --outdir results/budget/timestep; }
run --bench cylinder --ta 2  --dt 0.005  --bath isolated    --q 16
run --bench cylinder --ta 2  --dt 0.0025 --bath isolated    --q 16
run --bench dimer    --ta 20 --dt 0.01   --bath conditional --q 20 --seeds 0 1 2 3 4
run --bench dimer    --ta 20 --dt 0.005  --bath conditional --q 20 --seeds 0 1 2
run --bench cylinder --ta 7  --dt 0.005  --bath conditional --q 20 --seeds 0 1 2 3 4 --mixed-threshold 15
run --bench cylinder --ta 7  --dt 0.0025 --bath conditional --q 20 --seeds 0 1 2 3 4 --mixed-threshold 15
