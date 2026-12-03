"""
E3 - Closed-loop, quality-aware mission supervisor (owner: Mukhesh).

Part I finding: the A2C supervisor NEVER chose Refine (0 % of decisions), so Agent B was never used inside the
learned hierarchy. The end-sem investigation found FOUR causes; each has a fix in this script:

 1. Option design: "refine the most uncertain cell IN VIEW". 67 % of Refine calls happened at LOW altitude,
    where the footprint is one cell, so the target was a defect only 51 % of the time and a Refine decision
    earned 0.47 vs 2.97 for Explore.                        -> --refine_radius 2: target = most uncertain cell
                                                               in the 5x5 neighbourhood (UAV flies there first):
                                                               Refine value x2.2, target is a defect 74 %.
 2. Reward: +2 only for the FIRST detection, so a sharper close-up earned nothing.
                                                            -> sup_reward="quality": + 1.5 x gain in summed IoU
                                                               - 0.5 x new false positives + 5 x final mIoU
 3. Observation: no idea whether anything nearby is worth refining.
                                                            -> 2 extra inputs: max / mean uncertainty of the
                                                               neighbourhood (obs 6 -> 8)
 4. Exploration trap + representation: Refine is worth ~4 % of return, so a policy that never tries it never
    learns its value; and the best MEMORYLESS policy of this POMDP is a MIXTURE of Explore and Refine
    (Singh, Jaakkola & Jordan 1994), which argmax execution destroys.
                                                            -> --bc_missions 300: behaviour-clone the rule
                                                               supervisor, then fine-tune with PPO;
                                                               execute the policy STOCHASTICALLY.
Plus closed-loop training: the learned Agent A (Explore) and Agent B (Refine) run inside every option.

Recommended (defaults):   !python endsem/scripts/train_c_quality.py --steps 100000 --out $OUT/agentC_quality
FINAL end-sem supervisor (closed loop with the end-sem A and B inside, random wind):
    !python endsem/scripts/train_c_quality.py --nav $OUT/agentA_dd/best/best_model.zip \
            --refine $OUT/agentB_wind/best/best_model.zip --wind 1.0 --steps 100000 --out $OUT/agentC_final
Ablations (CO2/CO5):      --algo a2c --bc_missions 0      (Part I algorithm, no demonstrations)
                          --refine_radius -1              (Part I Refine target)
                          --reward default / --no_obs_ext (Part I reward / observation)
Re-score a saved model:   --eval_only path/to/best_model.zip
"""
import argparse
import csv
import os

import numpy as np

import _path  # noqa: F401
from stable_baselines3 import A2C, PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor

from endsem.common import CACHE, PART1, OptionUsageCallback, Timer, option_usage, save_hparams
from endsem.env_ext import InspectionEnvX
from endsem.baselines_ext import evaluate, policy_of, print_table, sb3_load, write_table
from env.baselines import RuleSupervisor

p = argparse.ArgumentParser()
p.add_argument("--steps", type=int, default=100_000, help="supervisor decisions")
p.add_argument("--algo", default="ppo", choices=["a2c", "ppo"], help="supervisor algorithm (Part I: A2C)")
p.add_argument("--nav", default=PART1["A"], help="Agent A model inside Explore")
p.add_argument("--refine", default=PART1["B"], help="Agent B model inside Refine")
p.add_argument("--reward", default="quality", choices=["quality", "default"])
p.add_argument("--no_obs_ext", action="store_true", help="ablation: keep the Part I 6-D observation")
p.add_argument("--refine_radius", type=int, default=2,
               help="Refine targets the most uncertain cell within this radius (-1 = Part I: camera footprint)")
p.add_argument("--w_iou", type=float, default=1.5, help="reward weight of the summed-IoU gain")
p.add_argument("--bc_missions", type=int, default=300,
               help="behaviour-cloning warm start: imitate RuleSupervisor on this many missions before RL (0 = off)")
p.add_argument("--bc_epochs", type=int, default=30)
p.add_argument("--eval_only", default=None, help="skip training; evaluate this supervisor .zip (writes the same CSVs)")
p.add_argument("--wind", type=float, default=0.0,
               help="train under random wind U(0, wind) per mission (use with the wind-robust Agent B inside)")
p.add_argument("--detector", default="analytic", choices=["analytic", "learned"])
p.add_argument("--cache", default=CACHE)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--lr", type=float, default=7e-4)
p.add_argument("--ent_coef", type=float, default=0.01)
p.add_argument("--n_envs", type=int, default=4)
p.add_argument("--episodes", type=int, default=20)
p.add_argument("--out", default="runs/agentC_quality")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
INFO = ("coverage", "defects_found", "miou", "energy_used", "success", "false_positives")

A = sb3_load(args.nav)          # algorithm auto-detected (Part I DQN or end-sem Double/Dueling DQN)
B = sb3_load(args.refine)       # Part I PPO (6-D obs) or wind-robust PPO / SAC (9-D obs)
nav, ref = policy_of(A), policy_of(B)
b_dim = B.observation_space.shape[0]


def make_env():
    return InspectionEnvX("full", detector=args.detector, cache_path=args.cache if args.detector == "learned" else None,
                          nav_policy=nav, refine_policy=ref, sup_reward=args.reward,
                          sup_obs_ext=not args.no_obs_ext, refine_obs_len=b_dim,
                          refine_radius=None if args.refine_radius < 0 else args.refine_radius, w_iou=args.w_iou,
                          wind=args.wind, wind_random=True)


if args.eval_only is None:
    env = make_vec_env(make_env, n_envs=args.n_envs, seed=args.seed, monitor_dir=os.path.join(args.out, "monitor"),
                       monitor_kwargs={"info_keywords": INFO})
    eval_env = Monitor(make_env(), os.path.join(args.out, "monitor_eval"), info_keywords=INFO)
    if args.algo == "a2c":
        hp = dict(learning_rate=args.lr, gamma=0.99, n_steps=8, ent_coef=args.ent_coef, vf_coef=0.5,
                  policy_kwargs=dict(net_arch=[64, 64]))
        ALGO = A2C
    else:   # PPO: longer rollouts + several epochs per batch -> better at small-advantage decisions
        hp = dict(learning_rate=3e-4, gamma=0.99, n_steps=256, batch_size=256, n_epochs=10, gae_lambda=0.95,
                  ent_coef=args.ent_coef, policy_kwargs=dict(net_arch=[64, 64]))
        ALGO = PPO
    save_hparams(args.out, hp, args)
    model = ALGO("MlpPolicy", env, device="cpu", seed=args.seed, verbose=0, tensorboard_log=os.path.join(args.out, "tb"), **hp)
    if args.bc_missions:
        # ---- behaviour cloning warm start (escapes the "never try Refine" exploration trap) ----
        import torch as th
        bc_env, X, Y = make_env(), [], []
        for i in range(args.bc_missions):
            obs, _ = bc_env.reset(seed=200_000 + i)
            rule, done = RuleSupervisor(), False
            while not done:
                a = int(rule(obs))
                X.append(obs)
                Y.append(a)
                obs, r, term, trunc, _ = bc_env.step(a)
                done = term or trunc
        X, Y = th.as_tensor(np.array(X), dtype=th.float32), th.as_tensor(np.array(Y))
        opt = th.optim.Adam(model.policy.parameters(), lr=1e-3)
        for ep in range(args.bc_epochs):
            perm = th.randperm(len(X))
            for k in range(0, len(X), 256):
                idx = perm[k:k + 256]
                _, logp, _ = model.policy.evaluate_actions(X[idx], Y[idx])
                loss = -logp.mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        with th.no_grad():
            acc = (model.policy.get_distribution(X).distribution.probs.argmax(1) == Y).float().mean().item()
        print(f"behaviour cloning: {args.bc_missions} rule missions, {len(X)} decisions, "
              f"refine share {float((Y == 1).float().mean()):.2f}, imitation accuracy {acc:.2f}")

    cbs = [EvalCallback(eval_env, eval_freq=max(1, 5_000 // args.n_envs), n_eval_episodes=10, deterministic=False,
                        best_model_save_path=os.path.join(args.out, "best"), log_path=os.path.join(args.out, "eval")),
           OptionUsageCallback()]
    with Timer() as tm:
        model.learn(total_timesteps=args.steps, callback=cbs)
    model.save(os.path.join(args.out, "agentC_final"))
    print(f"training time {tm.minutes:.1f} min")


class _Tm:  # train-time placeholder for --eval_only
    minutes = 0.0


# ---------------- evaluation ----------------
if args.eval_only:
    C, tm = sb3_load(args.eval_only), _Tm()
else:
    best = os.path.join(args.out, "best", "best_model.zip")
    C = ALGO.load(best if os.path.exists(best) else os.path.join(args.out, "agentC_final"), device="cpu")
test = make_env()
six = lambda pol: (lambda o: pol(o[:6]))          # Part I supervisors read the first 6 values only
import torch as th
th.manual_seed(args.seed)
# Stochastic execution: the supervisor sees only an 8-number summary of the mission (a POMDP), where the best
# memoryless policy can be STOCHASTIC (Singh, Jaakkola & Jordan 1994). Argmax execution destroys the learned
# Explore/Refine mixture, so both are reported.
name = f"{args.algo.upper()} quality-aware, closed loop (end-sem)"
pols = {name + " [stochastic]": lambda o: C.predict(o, deterministic=False)[0],
        name + " [argmax]": policy_of(C)}
for key, label in (("C", "A2C Part I (scripted sub-agents)"), ("C_withA", "A2C Part I (+ learned A)")):
    if os.path.exists(PART1[key]):
        pols[label] = six(policy_of(sb3_load(PART1[key], "A2C")))
pols["RuleSupervisor"] = RuleSupervisor()
res, usage = {}, {}
for name, pol in pols.items():
    res[name] = evaluate(test, pol, args.episodes)
    if isinstance(pol, RuleSupervisor):
        pol = RuleSupervisor()
    usage[name] = option_usage(test, pol, args.episodes)
print_table(res, ("return", "success", "steps", "defects_found", "false_positives", "miou", "energy_used"))
write_table(os.path.join(args.out, "agentC_vs_baselines.csv"), res, extra={"train_minutes": round(tm.minutes, 1)})
with open(os.path.join(args.out, "option_usage.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["policy", "explore", "refine", "return"])
    for name, u in usage.items():
        w.writerow([name] + [round(float(x), 4) for x in u])
        print(f"{name:44s} explore {u[0]:.2f}  refine {u[1]:.2f}  return {u[2]:.2f}")
print(f"\nAll outputs in {args.out}")
