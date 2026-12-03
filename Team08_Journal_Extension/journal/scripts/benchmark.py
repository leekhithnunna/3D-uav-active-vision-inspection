"""
Run a whole block of the algorithm zoo: every (algorithm x seed) for one world and agent.

  python journal/scripts/benchmark.py --world 3d --agent A --preset day --parallel 2 --runs OUT/journal_runs
  python journal/scripts/benchmark.py --world 2d --agent B --algos ppo,sac --preset day --runs OUT/journal_runs

* --algos core (default, 1-day free-Colab set) | all | comma list
* --parallel 2 uses both Colab CPU cores (each run is single-threaded)
* resume-safe: finished runs (summary.json present) are skipped, so just re-run the cell after a disconnect
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from journal.registry import ALGOS, CORE, PRESETS  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--world", required=True, choices=["2d", "3d"])
p.add_argument("--agent", required=True, choices=["A", "B", "C", "flat"])
p.add_argument("--algos", default="core")
p.add_argument("--seeds", default=None, help="comma list (default: preset seeds)")
p.add_argument("--preset", default="day", choices=list(PRESETS))
p.add_argument("--parallel", type=int, default=2)
p.add_argument("--runs", default="journal_runs")
p.add_argument("--extra", default="", help="extra arguments passed to train.py")
args = p.parse_args()

algos = CORE[args.agent] if args.algos == "core" else ALGOS[args.agent] if args.algos == "all" else args.algos.split(",")
seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else PRESETS[args.preset]["seeds"]
jobs = [(a, s) for s in seeds for a in algos]
os.makedirs(args.runs, exist_ok=True)
log_dir = os.path.join(args.runs, "_logs")
os.makedirs(log_dir, exist_ok=True)
print(f"{len(jobs)} runs: {args.world} agent {args.agent}, algos {algos}, seeds {seeds}, preset {args.preset}")


def run(job):
    algo, seed = job
    t = time.time()
    cmd = [sys.executable, os.path.join(ROOT, "journal", "scripts", "train.py"), "--world", args.world, "--agent",
           args.agent, "--algo", algo, "--seed", str(seed), "--preset", args.preset, "--runs", args.runs] + args.extra.split()
    log = os.path.join(log_dir, f"{args.world}_{args.agent}_{algo}_s{seed}.log")
    with open(log, "w") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, OMP_NUM_THREADS="1"))
    last = open(log).read().strip().splitlines()[-1:] or [""]
    status = "OK " if rc == 0 else "ERR"
    print(f"[{status}] {algo:6s} seed {seed}  {(time.time() - t) / 60:5.1f} min  {last[0][:150]}", flush=True)
    return rc


with ThreadPoolExecutor(args.parallel) as ex:
    rcs = list(ex.map(run, jobs))
print(f"finished: {rcs.count(0)}/{len(jobs)} ok" + ("" if all(r == 0 for r in rcs) else f"  (see logs in {log_dir})"))
