"""Run shell commands from a jobs file with a fixed number of parallel workers.

Each non-empty, non-comment line of the jobs file is one command. Workers are spread
over the visible GPUs (CUDA_VISIBLE_DEVICES round robin). Every job logs to
results/logs/jobs/<name>/<line>.log and the queue prints one line per finished job.

    uv run python scripts/job_queue.py sky/jobs_next_steps.txt --workers 8
"""
import argparse, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def gpu_count():
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
        return max(1, sum(1 for l in out.splitlines() if l.startswith("GPU")))
    except FileNotFoundError:
        return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2, help="CPU threads per job")
    a = ap.parse_args()
    lines = [(k + 1, l.strip()) for k, l in enumerate(Path(a.jobs).read_text().splitlines())
             if l.strip() and not l.strip().startswith("#")]
    logdir = ROOT / "results" / "logs" / "jobs" / Path(a.jobs).stem
    logdir.mkdir(parents=True, exist_ok=True)
    ngpu = gpu_count()
    t0 = time.time()

    def run(slot, lineno, cmd):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(slot % ngpu),
                   OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads),
                   PYTHONUNBUFFERED="1")
        t = time.time()
        with open(logdir / f"{lineno:03d}.log", "w") as f:
            f.write(f"$ {cmd}\n")
            f.flush()
            rc = subprocess.call(cmd, shell=True, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
        return lineno, cmd, rc, time.time() - t

    print(f"{len(lines)} jobs, {a.workers} workers, {ngpu} GPU(s)", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(run, i, n, c) for i, (n, c) in enumerate(lines)]
        for f in as_completed(futs):
            n, c, rc, dt = f.result()
            print(f"[{time.time()-t0:7.0f}s] line {n:3d} rc={rc} {dt:6.0f}s  {c}", flush=True)
    print("queue finished", flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
