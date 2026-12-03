"""
E4 - Wind-robust Agent B (owner: Leekhith).

Part I Agent B solved the calm-air refine task in 3.7 steps; the task was too easy to separate PPO from the
scripted controller. End-sem makes it realistic: a per-episode wind (constant drift), Ornstein-Uhlenbeck
gusts, actuation noise and motion blur (gusts lower the captured view quality). The UAV measures its own
drift (IMU / odometry), so the observation grows from 6 to 9 values.

Training uses DOMAIN RANDOMISATION: wind strength ~ U(0, --wind) each episode, so one policy must work
from calm air to strong wind. Evaluation sweeps FIXED wind strengths on the same seeded episodes for:
  - the new agent (PPO or SAC, 9-D obs)
  - Part I PPO (6-D obs, never saw wind)       -> robustness gap
  - scripted ApproachRefiner (6-D)            -> Part I upper bound, ignores wind
  - WindAwareApproach (9-D)                   -> hand-engineered drift-compensating controller

Colab:
  !python endsem/scripts/train_b_wind.py --steps 300000 --out $OUT/agentB_wind
  !python endsem/scripts/train_b_wind.py --algo sac --steps 100000 --out $OUT/agentB_wind_sac
"""
import argparse
import csv
import os

import _path  # noqa: F401
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor

from endsem.env_ext import InspectionEnvX
from endsem.baselines_ext import (WindAwareApproach, evaluate, summarize, policy_of, sb3_load, write_table,
                                  print_table)
from endsem.common import PART1, save_hparams, Timer
from env.baselines import ApproachRefiner

p = argparse.ArgumentParser()
p.add_argument("--algo", default="ppo", choices=["ppo", "sac"])
p.add_argument("--steps", type=int, default=300_000)
p.add_argument("--wind", type=float, default=1.0, help="max wind strength during training (domain randomisation)")
p.add_argument("--eval_winds", default="0,0.25,0.5,0.75,1.0", help="fixed wind strengths for the robustness sweep")
p.add_argument("--episodes", type=int, default=100)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--ent_coef", type=float, default=0.0)
p.add_argument("--n_envs", type=int, default=8)
p.add_argument("--net", default="128,128")
p.add_argument("--partB", default=PART1["B"], help="Part I PPO model (6-D obs)")
p.add_argument("--out", default="runs/agentB_wind")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
net = [int(x) for x in args.net.split(",")]
INFO = ("energy_used", "success")


def make_env():
    return InspectionEnvX("refine", wind=args.wind, wind_random=True)


with Timer() as tm:
    if args.algo == "ppo":
        env = make_vec_env(make_env, n_envs=args.n_envs, seed=args.seed,
                           monitor_dir=os.path.join(args.out, "monitor"), monitor_kwargs={"info_keywords": INFO})
        hp = dict(learning_rate=args.lr, gamma=0.99, clip_range=0.2, ent_coef=args.ent_coef, n_steps=256,
                  batch_size=256, n_epochs=10, gae_lambda=0.95, policy_kwargs=dict(net_arch=net))
        model = PPO("MlpPolicy", env, device="cpu", seed=args.seed, verbose=0,
                    tensorboard_log=os.path.join(args.out, "tb"), **hp)
    else:
        env = make_vec_env(make_env, n_envs=1, seed=args.seed,
                           monitor_dir=os.path.join(args.out, "monitor"), monitor_kwargs={"info_keywords": INFO})
        hp = dict(learning_rate=args.lr, gamma=0.99, buffer_size=200_000, batch_size=256, learning_starts=2_000,
                  train_freq=1, gradient_steps=1, ent_coef="auto", policy_kwargs=dict(net_arch=net))
        model = SAC("MlpPolicy", env, device="cpu", seed=args.seed, verbose=0,
                    tensorboard_log=os.path.join(args.out, "tb"), **hp)
    save_hparams(args.out, hp, args)
    eval_env = Monitor(make_env(), os.path.join(args.out, "monitor_eval"), info_keywords=INFO)
    cb = EvalCallback(eval_env, eval_freq=max(1, 10_000 // (args.n_envs if args.algo == "ppo" else 1)),
                      n_eval_episodes=50, deterministic=True,
                      best_model_save_path=os.path.join(args.out, "best"), log_path=os.path.join(args.out, "eval"))
    model.learn(total_timesteps=args.steps, callback=cb, progress_bar=False)
model.save(os.path.join(args.out, "agentB_wind_final"))
print(f"training time {tm.minutes:.1f} min")

# ---------------- robustness sweep ----------------
best = os.path.join(args.out, "best", "best_model.zip")
agent = (PPO if args.algo == "ppo" else SAC).load(best if os.path.exists(best) else
                                                  os.path.join(args.out, "agentB_wind_final"), device="cpu")
part1 = sb3_load(args.partB, "PPO") if os.path.exists(args.partB) else None
name_new = f"{args.algo.upper()} wind-robust (end-sem)"
rows_out = []
for w in [float(x) for x in args.eval_winds.split(",")]:
    e9 = InspectionEnvX("refine", wind=w, wind_random=False, refine_obs_len=9)
    e6 = InspectionEnvX("refine", wind=w, wind_random=False, refine_obs_len=6)
    res = {name_new: evaluate(e9, policy_of(agent), args.episodes, seed0=5000)}
    if part1 is not None:
        res["PPO Part I (no wind training)"] = evaluate(e6, policy_of(part1), args.episodes, seed0=5000)
    res["scripted ApproachRefiner"] = evaluate(e6, ApproachRefiner(), args.episodes, seed0=5000)
    res["WindAwareApproach (hand-tuned)"] = evaluate(e9, WindAwareApproach(), args.episodes, seed0=5000)
    print(f"\n=== wind strength {w} ===")
    print_table(res, ("return", "success", "steps", "energy_used"))
    write_table(os.path.join(args.out, f"robustness_wind{w}.csv"), res, extra={"wind": w})
    for name, rows in res.items():
        s = summarize(rows)
        rows_out.append([w, name, s["success"][0], s["steps"][0], s["return"][0], s["energy_used"][0]])
with open(os.path.join(args.out, "robustness_sweep.csv"), "w", newline="") as f:
    wtr = csv.writer(f)
    wtr.writerow(["wind", "policy", "success", "steps", "return", "energy_used"])
    wtr.writerows(rows_out)
with open(os.path.join(args.out, "train_minutes.txt"), "w") as f:
    f.write(f"{tm.minutes:.2f}\n")
print(f"\nAll outputs in {args.out}")
