# 8. Running everything

Previous: [Counterdiabatic driving: the results](07-cd-results.md) · [Contents](README.md) · Next: [Conclusions](09-conclusions.md)

## Setup

Dependencies are managed with [uv](https://docs.astral.sh/uv/) and Python 3.12. The GPU paths need an NVIDIA card. OC-CCS also needs a CUDA toolkit with `nvcc` matching the PyTorch build, because it compiles `csrc/ccs_kernels.cu` on first use (via `torch.utils.cpp_extension` and ninja). MPS-CCS and the CD engine use plain PyTorch and need no compilation. An 8 GB card is enough for everything except float64 MPS-CCS at $\chi \ge 256$.

```bash
uv sync
uv run python scripts/download_data.py            # benchmark data from Zenodo, see data/README.md
uv run python -m unittest discover -s tests -t .  # 16 tests; GPU tests skip themselves without CUDA
```

The code is formatted and linted with [ruff](https://docs.astral.sh/ruff/) and type checked with [pyrefly](https://pyrefly.org/); both run in CI next to the tests:

```bash
uv run ruff format . && uv run ruff check .
uv run pyrefly check
```

If Zenodo refuses scripted downloads (it sometimes answers 403), download `instances.zip`, `correlations.zip` and `src.zip` from the record in a browser and run `uv run python scripts/download_data.py --from-dir ~/Downloads`. To keep the data elsewhere, set `CSS_DATA=/path/to/data`.

## The command behind every number

| Result | Page | Command | Time |
|---|---|---|---|
| OC-CCS, one Table 3 row | [3](03-oc-ccs-results.md) | `uv run python scripts/run_occcs.py --bench cylinder --ta 2 --dt 0.005 --bath isolated --q 16` (other rows on page 3) | 1 to 15 min, laptop GPU |
| OC-CCS in double or mixed precision | [3](03-oc-ccs-results.md) | add `--precision float64`, or `--mixed-threshold 15` for float64 below 15 spins | |
| MPS-CCS, one benchmark at $\chi = 128$ | [4](04-mps-ccs-results.md) | `uv run python scripts/run_mps_ccs.py --bench dimer --ta 20 --chi 128 --seeds 0 1 2 3 4 --backend gpu --precision float64` | 15 to 55 min per seed, shared H100 |
| MPS-CCS, the whole $\chi = 128$ table | [4](04-mps-ccs-results.md) | `scripts/mps_sweep.sh` (skips seeds already saved) | several hours on one GPU |
| MPS-CCS, $\chi$ scan, ordering, time grid | [4](04-mps-ccs-results.md), [5](05-validation.md) | `--chi`, `--order-seed`, `--dt-scale` on the same script; the exact lists are `sky/jobs_f64_tables.txt`, `sky/jobs_dt.txt` and, for the error budget, `sky/jobs_budget*.txt` | |
| Error budget table and figure | [5](05-validation.md) | `uv run python scripts/error_budget.py`, then `uv run --group docs python scripts/budget_figure.py` | seconds, from saved runs |
| Reproduction summary figure | [9](09-conclusions.md) | `uv run --group docs python scripts/summary_figure.py` | seconds, from saved runs |
| MPS-CCS with CD, one point | [7](07-cd-results.md) | `uv run python scripts/cd_mps_study.py --bench cylinder --ta 2 --chi 128 --variant local-1 --seed 0`; all points in `sky/jobs_cd_part*.txt` | about an hour per run |
| Table of every MPS-CCS run | [4](04-mps-ccs-results.md) | `uv run python scripts/mps_summary.py` | seconds |
| CD on 12-spin slices | [7](07-cd-results.md) | `uv run python scripts/cd_small_study.py --n 12 --seeds 0 1 2` and `uv run python scripts/cd_variants_study.py --workers 9` | 30 and 45 min, CPU |
| CD on the full cylinder | [7](07-cd-results.md) | `uv run python scripts/cd_occcs_full.py --q 12` | about 55 min, laptop GPU |
| CD summaries | [7](07-cd-results.md) | `uv run python scripts/cd_summary.py results/cd/small_study_n12.json` and `uv run python scripts/cd_variants_summary.py` | seconds |

Every driver writes one result file per run or per seed, and skips files that already exist, so an interrupted batch picks up where it stopped. MPS-CCS files are named `results/mps/<bench>_<ta>ns/chi<chi>[_order<k>][_f64][_dt<f>][_gesvd]/seedNN.npz`, where `_gesvd` marks float32 with the QR-based SVD driver.

## Precision

Float32 is fine for MPS-CCS as long as the SVD uses cuSOLVER's QR-based driver, which `--svd auto` (the default) picks for float32 on CUDA. PyTorch's own default, the Jacobi driver (`--svd svd`), is inaccurate in float32 and ruins long anneals ([page 5](05-validation.md)). On a laptop RTX 4060, float32 runs cylinder 2 ns at $\chi = 128$ in about 4 minutes per seed and cylinder 20 ns in about 6, against 1664 s for 2 ns in the paper. The tables on [page 4](04-mps-ccs-results.md) use `--precision float64`, which costs 1.1 to 1.6 times as much on an H100 and several times more on a consumer GPU. The error budget and the CD runs use float32 with the QR-based driver, whose $\epsilon_C$ agrees with float64 to within 0.13 points on every seed.

## Rented GPUs with SkyPilot and Lambda

[SkyPilot](https://docs.skypilot.co/) launches a cloud machine, copies this folder over, installs the dependencies with uv and runs a command. The `data/` folder is in `.gitignore`, which SkyPilot also respects, so the tasks upload it separately through `file_mounts` and point `CSS_DATA` at it. Both tasks ask Lambda for an H100 and fall back to an A100 (and, for the single-job task, an A10).

One-off setup:

```bash
uv tool install "skypilot[lambda]"
mkdir -p ~/.lambda_cloud
echo "api_key = <your Lambda API key>" > ~/.lambda_cloud/lambda_keys
sky check lambda                        # should report Lambda as enabled
```

### One job

`sky/mps_ccs.yaml` runs a single MPS-CCS or OC-CCS command:

```bash
sky launch -c ccs sky/mps_ccs.yaml --idle-minutes-to-autostop 10 --down \
    --env BENCH=cylinder --env TA=7 --env CHI=128 --env SEEDS="0 1 2 3 4" --env EXTRA="--precision float64"
sky logs ccs
sky rsync-down ccs '~/sky_workdir/results/' results/
sky down ccs          # the meter runs until you do this
```

Reuse a running cluster for the next job with `sky exec ccs sky/mps_ccs.yaml --env TA=20 ...`, which skips the setup. For OC-CCS pass `--env SCRIPT=run_occcs --env EXTRA="--dt 0.01 --bath conditional --q 20"`.

### Many jobs on one GPU

A single MPS-CCS run at $\chi \le 256$ leaves most of an H100 idle, so we ran our tables as a queue: `scripts/job_queue.py` reads a file with one command per line and keeps $N$ of them running, and `sky/queue.yaml` starts it on the cluster.

```bash
sky launch -c ccs-h100 sky/queue.yaml --env JOBS=sky/jobs_f64_tables.txt --env WORKERS=10 \
    --idle-minutes-to-autostop 60 --down
```

Three things made this work on Lambda:

- **Driver and wheel.** Lambda's images ship a CUDA 12.8 driver, older than the CUDA 13 build of PyTorch in `uv.lock`. The tasks install the cu129 wheel over it (`torch==2.13.0` from the PyTorch index) and set `UV_NO_SYNC=1`, so `uv run` doesn't put the locked one back.
- **The CUDA MPS daemon.** Without it, the processes time-slice the GPU and each job runs several times slower than alone. `sky/queue.yaml` starts `nvidia-cuda-mps-control -d` first, and then kernels from different jobs run side by side.
- **Autostop and results.** `--down` deletes the machine, results included, once it has been idle for the given time. Copy results back before that with plain `rsync -az <cluster>:~/sky_workdir/results/ results/` (current SkyPilot has no `rsync-down`), and note that jobs started over plain `ssh` don't count as activity for SkyPilot.

### What it cost

The float64 programme (38 jobs: the $\chi = 128$ table, $\chi = 256$ for every benchmark and the $\chi = 16$ to 64 scan) took about an hour and a half on one H100 PCIe. Counting the first float32 batch, the time-step check and setup, the cluster was up for about three hours, roughly 12 USD at 3.79 USD an hour.

The error budget (211 jobs) and the CD $\chi$ ladder (53 jobs) ran on six single-GPU nodes at once, four A6000 at 1.09 USD an hour and two RTX 6000 at 0.69 USD, about 45 USD in all, of which about 11 USD was two idle hours before autostop. Since these jobs are limited by latency, not by the GPU's arithmetic, several cheap GPUs beat one large one. The RTX 6000 was 2.5 to 3 times slower than the A6000 on the heavy jobs, so split the job list by GPU speed, not by count. A second queue can wait behind the first on the same node with `sky exec <cluster> sky/queue.yaml --gpus A6000:1 --env JOBS=...`; the `--gpus` must match the node.

---

Previous: [Counterdiabatic driving: the results](07-cd-results.md) · [Contents](README.md) · Next: [Conclusions](09-conclusions.md)
