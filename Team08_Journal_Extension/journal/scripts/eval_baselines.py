"""
Evaluate every non-learning baseline on the same test seeds as the learned agents (same per-episode format).

  python journal/scripts/eval_baselines.py --runs OUT/journal_runs [--worlds 2d,3d] [--agents A,B,C]
Writes OUT/journal_runs/baselines_<world>_<agent>/episodes.csv (+ summary.json per baseline file).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import pandas as pd  # noqa: E402

from journal import worlds  # noqa: E402
from journal.env3d import TEST_STRUCTURES  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--runs", default="journal_runs")
p.add_argument("--worlds", default="2d,3d")
p.add_argument("--agents", default="A,B,C")
p.add_argument("--detector", default="learned")
p.add_argument("--quick", action="store_true")
args = p.parse_args()

for world in args.worlds.split(","):
    for agent in args.agents.split(","):
        wind = 1.0 if agent == "B" else 0.0
        env = worlds.make_env(world, agent, detector=args.detector, wind=wind, runs_dir=args.runs)
        n = 3 if args.quick else worlds.N_TEST[agent]
        rows = []
        for name, pol in worlds.baselines_for(world, agent, env).items():
            extra = dict(world=world, agent=agent, algo=name, seed_train=0, setting="train-structure", wind=wind)
            rows += worlds.evaluate_rows(env, pol, n, extra=extra)
            if agent == "B":
                for w in (0.0, 0.5, 1.0):
                    e2 = worlds.make_env(world, "B", detector=args.detector, wind=w, wind_random=False)
                    rows += worlds.evaluate_rows(e2, worlds.baselines_for(world, "B", e2)[name], n,
                                                 extra=dict(extra, setting=f"wind={w}", wind=w))
            if agent == "A" and world == "3d":
                for s in TEST_STRUCTURES:
                    e2 = worlds.make_env("3d", "A", detector=args.detector, structure=s)
                    rows += worlds.evaluate_rows(e2, worlds.baselines_for("3d", "A", e2)[name], max(3, n // 4),
                                                 extra=dict(extra, setting=f"unseen:{s}"))
            print(f"{world} {agent} {name:26s} " + " ".join(
                f"{k} {pd.DataFrame(rows)[lambda d: (d.algo == name) & (d.setting == 'train-structure')][k].mean():.3f}"
                for k in ("success", "steps", "energy_used", "defects_found", "miou")))
        out = os.path.join(args.runs, f"baselines_{world}_{agent}")
        os.makedirs(out, exist_ok=True)
        pd.DataFrame(rows).to_csv(os.path.join(out, "episodes.csv"), index=False)
        json.dump({"world": world, "agent": agent, "kind": "baselines",
                   "subagents": None}, open(os.path.join(out, "summary.json"), "w"))
print("done")
