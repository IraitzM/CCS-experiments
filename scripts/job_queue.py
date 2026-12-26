"""Run shell commands from a jobs file with a fixed number of parallel workers.

Each non-empty, non-comment line of the jobs file is one command. Workers are spread
over the visible GPUs (CUDA_VISIBLE_DEVICES round robin). Every job logs to
results/logs/jobs/<name>/<line>.log and the queue prints one line per finished job.

    uv run python scripts/job_queue.py sky/jobs_next_steps.txt --workers 8
"""

import argparse
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def gpu_count() -> int:
    """Number of GPUs listed by nvidia-smi (1 if there is no driver)."""
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return 1
    return max(1, sum(1 for line in out.splitlines() if line.startswith("GPU")))


def read_jobs(path: str) -> list[tuple[int, str]]:
    """(line number, command) of every job in the file."""
    lines = Path(path).read_text().splitlines()
    return [
        (k + 1, line.strip())
        for k, line in enumerate(lines)
        if line.strip() and not line.strip().startswith("#")
    ]


def main() -> None:
    """Run the queue to completion."""
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2, help="CPU threads per job")
    a = ap.parse_args()
    jobs = read_jobs(a.jobs)
    logdir = ROOT / "results" / "logs" / "jobs" / Path(a.jobs).stem
    logdir.mkdir(parents=True, exist_ok=True)
    ngpu = gpu_count()
    t0 = time.time()

    def run(slot: int, lineno: int, cmd: str) -> tuple[int, str, int, float]:
        """Run one command on GPU ``slot % ngpu``; return its line, command, exit code, time."""
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=str(slot % ngpu),
            OMP_NUM_THREADS=str(a.threads),
            MKL_NUM_THREADS=str(a.threads),
            PYTHONUNBUFFERED="1",
        )
        t = time.time()
        with open(logdir / f"{lineno:03d}.log", "w") as f:
            f.write(f"$ {cmd}\n")
            f.flush()
            rc = subprocess.call(
                cmd, shell=True, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT
            )
        return lineno, cmd, rc, time.time() - t

    print(f"{len(jobs)} jobs, {a.workers} workers, {ngpu} GPU(s)", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(run, i, n, c) for i, (n, c) in enumerate(jobs)]
        for f in as_completed(futs):
            n, c, rc, dt = f.result()
            print(f"[{time.time() - t0:7.0f}s] line {n:3d} rc={rc} {dt:6.0f}s  {c}", flush=True)
    print("queue finished", flush=True)


if __name__ == "__main__":
    main()
