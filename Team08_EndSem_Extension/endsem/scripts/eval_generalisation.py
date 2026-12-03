"""
E5 - Zero-shot generalisation of Agent A to bridges it never saw (owner: Leekhith).

Part I trained and tested on ONE bridge size (8 x 16, 20 % defects). Here the trained navigator is dropped,
without any retraining, onto bridges of 6x12 ... 12x24 cells (0.6x to 2.25x the area) and 10 % / 20 % / 30 %
defect density. This works because Agent A's observation is EGOCENTRIC (local 7x7 window + a fixed 2x4
block summary obtained by adaptive pooling): the input is 118 values for every bridge size.
Battery costs and step limits scale with the area so that the dense raster can always finish.

  !python endsem/scripts/eval_generalisation.py --out $OUT/generalisation
  !python endsem/scripts/eval_generalisation.py --models "DQN Part I=$PART1_A" "Double-Dueling=$OUT/agentA_dd/best/best_model.zip"
"""
import argparse
import csv
import os

import _path  # noqa: F401
from endsem.common import PART1
from endsem.env_ext import InspectionEnvX
from endsem.baselines_ext import RasterNavX, evaluate, policy_of, sb3_load, summarize

p = argparse.ArgumentParser()
p.add_argument("--models", nargs="*", default=None, help='"name=path.zip" pairs (default: Part I DQN)')
p.add_argument("--sizes", default="6x12,8x16,10x20,12x24")
p.add_argument("--ratios", default="0.1,0.2,0.3")
p.add_argument("--episodes", type=int, default=20)
p.add_argument("--out", default="runs/generalisation")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

models = {"DQN Part I": PART1["A"]} if not args.models else dict(m.split("=", 1) for m in args.models)
policies = {name: policy_of(sb3_load(path)) for name, path in models.items()}
sizes = [tuple(int(v) for v in s.split("x")) for s in args.sizes.split(",")]
ratios = [float(r) for r in args.ratios.split(",")]
METRICS = ("success", "steps", "energy_used", "return", "miou", "defects_found", "coverage")

rows = []
for (h, w) in sizes:
    for ratio in ratios:
        env = InspectionEnvX("navigate", height=h, width=w, defect_ratio=ratio)
        pols = dict(policies)
        pols["raster_low (dense)"] = RasterNavX(2, env=env)
        pols["raster_mid"] = RasterNavX(1, env=env)
        for name, pol in pols.items():
            s = summarize(evaluate(env, pol, args.episodes, seed0=7000))
            rows.append({"bridge": f"{h}x{w}", "cells": h * w, "defect_ratio": ratio, "policy": name,
                         "seen_in_training": (h, w, ratio) == (8, 16, 0.2) and name not in ("raster_low (dense)", "raster_mid"),
                         **{m: round(s[m][0], 4) for m in METRICS}})
            r = rows[-1]
            print(f"{r['bridge']:>6s} ratio {ratio:.1f}  {name:22s} success {r['success']:.2f}  steps {r['steps']:6.1f}  "
                  f"energy {r['energy_used']:.3f}  return {r['return']:6.2f}  mIoU {r['miou']:.3f}")

with open(os.path.join(args.out, "generalisation.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print(f"\nSaved {os.path.join(args.out, 'generalisation.csv')}  (plot it with endsem/scripts/make_plots.py)")
