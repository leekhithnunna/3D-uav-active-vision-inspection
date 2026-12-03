"""
End-sem integration (owner: Leekhith): Part I hierarchy vs end-sem hierarchy, plus ablations,
in calm air and in wind, on the same seeded bridges. Also writes a narrated mission for the viva.

Configurations (each one = supervisor C + navigator A + refiner B):
  PART I      : C Part I        + A Part I DQN          + B Part I PPO
  END-SEM     : C quality (E3)  + A end-sem (E1)        + B wind-robust (E4)
  ablations   : swap one component at a time back to Part I
  scripted    : RuleSupervisor  + raster(mid)           + ApproachRefiner

Every model is optional: anything you have not trained yet falls back to Part I and is reported as such.

  !python endsem/scripts/run_full_endsem.py --a $OUT/agentA_dd/best/best_model.zip \
        --b $OUT/agentB_wind/best/best_model.zip --c $OUT/agentC_quality/best/best_model.zip --out $OUT/full_endsem
"""
import argparse
import csv
import os

import _path  # noqa: F401
from endsem.common import PART1, option_usage
from endsem.env_ext import InspectionEnvX
from endsem.baselines_ext import (RasterNavX, evaluate, policy_of, print_table, sb3_load, summarize, write_table)
from env.baselines import ApproachRefiner, RuleSupervisor

p = argparse.ArgumentParser()
p.add_argument("--a", default=None, help="end-sem Agent A (default: Part I)")
p.add_argument("--b", default=None, help="end-sem Agent B (wind-robust; default: Part I)")
p.add_argument("--c", default=None, help="end-sem Agent C (quality-aware; default: Part I)")
p.add_argument("--winds", default="0,0.75", help="mission wind strengths to test (0 = calm air)")
p.add_argument("--episodes", type=int, default=20)
p.add_argument("--c_argmax", action="store_true",
               help="execute the end-sem supervisor with argmax instead of sampling (see train_c_quality.py, cause 4)")
p.add_argument("--seed", type=int, default=0, help="torch seed for the stochastic supervisor")
p.add_argument("--out", default="runs/full_endsem")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)


class Agent:
    """Model + observation size; slices the observation for Part I models (6-D supervisor / refiner)."""

    def __init__(self, path, label, stochastic=False):
        self.model, self.label, self.stochastic = sb3_load(path), label, stochastic
        self.dim = self.model.observation_space.shape[0]

    def __call__(self, obs):
        return self.model.predict(obs[:self.dim], deterministic=not self.stochastic)[0]


A1, B1, C1 = Agent(PART1["A"], "A Part I"), Agent(PART1["B"], "B Part I"), Agent(PART1["C"], "C Part I")
A2 = Agent(args.a, "A end-sem") if args.a else A1
B2 = Agent(args.b, "B wind-robust") if args.b else B1
C2 = Agent(args.c, "C quality", stochastic=not args.c_argmax) if args.c else C1
import torch as th  # noqa: E402
th.manual_seed(args.seed)
for x, y in ((A2, A1), (B2, B1), (C2, C1)):
    if x is y:
        print(f"note: no end-sem model given for {y.label[0]} -> Part I model used in the END-SEM row")


configs = [
    ("PART I hierarchy (C1 + A1 + B1)", C1, A1, B1),
    ("END-SEM hierarchy (C2 + A2 + B2)", C2, A2, B2),
    ("ablation: END-SEM but Part I C", C1, A2, B2),
    ("ablation: END-SEM but Part I B", C2, A2, B1),
    ("ablation: END-SEM but Part I A", C2, A1, B2),
    ("all scripted (rule + raster + approach)", "rule", "raster", "approach"),
]

summary = []
for wind in [float(w) for w in args.winds.split(",")]:
    res, usage = {}, {}
    for name, c, a, b in configs:
        def make_env():
            env = InspectionEnvX("full", nav_policy=RasterNavX(1), refine_policy=ApproachRefiner(), wind=wind,
                                 wind_random=False, sup_reward="quality", sup_obs_ext=True, refine_obs_len=9,
                                 refine_radius=2)
            env.nav_policy = RasterNavX(1, env=env) if a == "raster" else a     # Agent slices obs to its own size
            env.refine_policy = ApproachRefiner() if b == "approach" else b
            return env
        sup = RuleSupervisor() if c == "rule" else c
        env = make_env()
        res[name] = evaluate(env, sup, args.episodes, seed0=1000)
        usage[name] = option_usage(make_env(), RuleSupervisor() if c == "rule" else c, args.episodes)
    print(f"\n=========== mission wind = {wind} ===========")
    print_table(res, ("return", "success", "defects_found", "false_positives", "miou", "energy_used"))
    write_table(os.path.join(args.out, f"full_endsem_wind{wind}.csv"), res, extra={"wind": wind})
    for name, rows in res.items():
        s = summarize(rows)
        u = usage[name]
        summary.append([wind, name] + [round(s[k][0], 4) for k in
                                       ("return", "success", "defects_found", "false_positives", "miou", "energy_used")]
                       + [round(float(x), 3) for x in u])
with open(os.path.join(args.out, "full_endsem_summary.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["wind", "config", "return", "success", "defects_found", "false_positives", "miou", "energy_used",
                "explore", "refine", "return_home"])
    w.writerows(summary)

# ---------------- narrated end-sem mission ----------------
OPTS = ["Explore (-> Agent A)", "Refine  (-> Agent B)", "Return home"]
for wind in (0.0, 0.75):
    env = InspectionEnvX("full", nav_policy=A2, refine_policy=B2, wind=wind, wind_random=False,
                         sup_reward="quality", sup_obs_ext=True, refine_obs_len=9, refine_radius=2)
    obs, info = env.reset(seed=1000)
    lines, total, done, t = [f"END-SEM mission, wind strength {wind}"], 0.0, False, 0
    while not done:
        a = int(C2(obs))
        obs, r, term, trunc, info = env.step(a)
        total += r
        done = term or trunc
        lines.append(f"decision {t:2d}: {OPTS[a]:22s} reward {r:+6.2f} | coverage {info['coverage']:.2f} "
                     f"defects {info['defects_found']:2d}/{info['defects_total']} mIoU {info['miou']:.3f} "
                     f"battery {1 - info['energy_used']:.2f}")
        t += 1
    lines.append(f"MISSION END: return {total:.2f}, safe return = {info['success']}, mIoU = {info['miou']:.3f}, "
                 f"false positives = {info['false_positives']}")
    lines.append("final map (U=UAV, .=unseen, digit=uncertainty x10):\n" + env.render())
    with open(os.path.join(args.out, f"demo_mission_wind{wind}.txt"), "w") as f:
        f.write("\n".join(lines))
    print("\n" + "\n".join(lines[:3] + ["..."] + lines[-3:]))
print(f"\nAll outputs in {args.out}")
