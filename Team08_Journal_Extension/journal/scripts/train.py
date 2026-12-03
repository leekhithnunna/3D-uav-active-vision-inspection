"""
Train + test ONE (world, agent, algorithm, seed) of the journal benchmark.

  python journal/scripts/train.py --world 3d --agent A --algo ddqn --seed 0 --preset day --runs OUT/journal_runs

Writes OUT/journal_runs/<world>_<agent>_<algo>[_tag]_s<seed>/
  best_model.zip      best checkpoint on the validation seeds (EvalCallback)
  final_model.zip     last checkpoint
  monitor/  eval/     training episodes, validation curve (evaluations.npz)
  episodes.csv        per-episode TEST metrics (seeds 10000+), the input of journal/scripts/stats.py
  summary.json        settings + mean test metrics + training minutes
Already finished runs are skipped (resume-safe on Colab), unless --force.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)

from journal import worlds  # noqa: E402
from journal.registry import Policy, budget, load, make_model, n_envs_for  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--world", choices=["2d", "3d"], required=True)
p.add_argument("--agent", choices=["A", "B", "C", "flat"], required=True)
p.add_argument("--algo", required=True)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--preset", default="day", choices=["quick", "day", "paper"])
p.add_argument("--steps", type=int, default=None, help="override the preset budget")
p.add_argument("--detector", default="learned", choices=["learned", "analytic"])
p.add_argument("--wind", type=float, default=None, help="B / C: max wind (default: 1.0 for B, 0 for C)")
p.add_argument("--random_structures", action="store_true", help="3d: train on random bridges (generalisation)")
p.add_argument("--no_wind_curriculum", action="store_true",
               help="B: train under full random wind from the start (default: calm 0-30 %%, wind ramps up 30-70 %%)")
p.add_argument("--demo", default=None, choices=["nbv", "raster", "cpp"],
               help="dqfd demonstrator (default: raster in 2d, nbv in 3d). The demonstrator's choices must be "
                    "predictable from the agent's observation: NBV uses the global map, which the 2D agent cannot see")
p.add_argument("--tag", default="")
p.add_argument("--runs", default="journal_runs")
p.add_argument("--force", action="store_true")
args = p.parse_args()

name = f"{args.world}_{args.agent}_{args.algo}{('_' + args.tag) if args.tag else ''}{'' if args.detector == 'learned' else '_analytic'}_s{args.seed}"
out = os.path.join(args.runs, name)
if os.path.exists(os.path.join(out, "summary.json")) and not args.force:
    print(f"[skip] {name} already finished")
    sys.exit(0)
os.makedirs(out, exist_ok=True)
steps = args.steps or budget(args.preset, args.agent, args.algo)
wind = args.wind if args.wind is not None else (1.0 if args.agent == "B" else 0.0)

from stable_baselines3.common.callbacks import EvalCallback  # noqa: E402
from stable_baselines3.common.env_util import make_vec_env  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402

sub = None
if args.agent == "C":
    sub = worlds.default_subagents(args.world, args.runs)
    print("sub-agents inside the options:", {k: v[1] for k, v in sub.items()})
kw = dict(detector=args.detector, wind=wind, random_structures=args.random_structures, subagents=sub)


def make():
    return worlds.make_env(args.world, args.agent, **kw)


INFO = ("coverage", "mean_uncertainty", "defects_found", "miou", "energy_used", "success")
n_envs = n_envs_for(args.algo, args.agent)
venv = make_vec_env(make, n_envs=n_envs, seed=args.seed, monitor_dir=os.path.join(out, "monitor"),
                    monitor_kwargs={"info_keywords": INFO})
model = make_model(args.algo, args.agent, venv, args.seed, tb=None)

# ---------------- demonstrations: DQfD (A) and behaviour cloning (C, flat) ----------------
if args.algo == "dqfd":
    from stable_baselines3.common.logger import configure
    demo_env = make()
    e = demo_env.unwrapped if hasattr(demo_env, "unwrapped") else demo_env
    demo_kind = args.demo or ("nbv" if args.world == "3d" else "raster")
    if demo_kind == "nbv":
        planner = worlds.NBVPlanner3D(demo_env) if args.world == "3d" else worlds.NBVPlanner2D(demo_env)
    elif demo_kind == "cpp":
        planner = worlds.CPPPlanner3D(demo_env)
    else:
        from endsem.baselines_ext import RasterNavX
        planner = RasterNavX(2, env=e)
    d_obs, d_act, n_ok = [], [], 0
    n_demo = 5 if args.preset == "quick" else 60
    for i in range(n_demo):
        obs, _ = demo_env.reset(seed=200_000 + i)
        if hasattr(planner, "reset"):
            planner.reset()
        done = False
        while not done:
            a = int(planner(obs))
            nxt, r, term, trunc, info = demo_env.step(a)
            model.replay_buffer.add(obs[None], nxt[None], np.array([[a]]), np.array([r], np.float32),
                                    np.array([term]), [{"TimeLimit.truncated": trunc}])
            d_obs.append(obs); d_act.append(a)
            obs, done = nxt, term or trunc
        n_ok += int(info["success"])
    model.set_demonstrations(d_obs, d_act, lambda_margin=1.0)
    model.set_logger(configure(None, []))
    model.train(gradient_steps=200 if args.preset == "quick" else 20_000, batch_size=128)
    model.q_net_target.load_state_dict(model.q_net.state_dict())
    model.learning_starts = 0
    from stable_baselines3.common.utils import LinearSchedule
    model.exploration_schedule = LinearSchedule(0.2, 0.05, 0.1)
    print(f"DQfD: {n_demo} {demo_kind} demonstrations ({len(d_obs)} transitions, demo success {n_ok / n_demo:.2f})")

if args.algo == "bcppo":
    bc_env = make()
    e = bc_env.unwrapped if hasattr(bc_env, "unwrapped") else bc_env
    if args.agent == "C":
        teacher = worlds.RulePlus(unc=e.success_unc)
    else:                                                    # flat: NBV navigation + periodic close-ups + return
        nbv = worlds.NBVPlanner3D(bc_env) if args.world == "3d" else worlds.NBVPlanner2D(bc_env)
        n_nav = bc_env.n_nav

        class _Teacher:
            k = 0

            def reset(self):
                self.k = 0

            def __call__(self, obs):
                self.k += 1
                if e._nav_success() or e.battery < 0.15:
                    return n_nav + 1
                return n_nav if self.k % 8 == 0 else int(nbv(obs))
        teacher = _Teacher()
    X, Y = [], []
    n_bc = 5 if args.preset == "quick" else (200 if args.agent == "C" else 40)
    for i in range(n_bc):
        obs, _ = bc_env.reset(seed=300_000 + i)
        teacher.reset()
        done = False
        while not done:
            a = int(teacher(obs))
            X.append(obs); Y.append(a)
            obs, r, term, trunc, _ = bc_env.step(a)
            done = term or trunc
    X, Y = torch.as_tensor(np.array(X), dtype=torch.float32), torch.as_tensor(np.array(Y))
    opt = torch.optim.Adam(model.policy.parameters(), lr=1e-3)
    for ep in range(3 if args.preset == "quick" else 30):
        perm = torch.randperm(len(X))
        for k in range(0, len(X), 256):
            idx = perm[k:k + 256]
            _, logp, _ = model.policy.evaluate_actions(X[idx], Y[idx])
            opt.zero_grad(); (-logp.mean()).backward(); opt.step()
    print(f"behaviour cloning: {n_bc} teacher missions, {len(X)} decisions")

# ---------------- training ----------------
stochastic = args.agent in ("C",)             # option-level policy is executed stochastically (end-sem E3)
eval_env = Monitor(make(), os.path.join(out, "monitor_val"), info_keywords=INFO)
n_val = 5 if args.preset == "quick" else 10
cb = EvalCallback(eval_env, eval_freq=max(1, (steps // 15) // n_envs), n_eval_episodes=n_val,
                  deterministic=not stochastic, best_model_save_path=out, log_path=os.path.join(out, "eval"))
t0 = time.time()
callbacks = [cb]
if args.agent == "B" and wind > 0 and not args.no_wind_curriculum:
    from stable_baselines3.common.callbacks import BaseCallback

    class WindCurriculum(BaseCallback):
        """Calm air (no wind, no motion blur) for the first 30 % of training, then the maximum wind rises
        linearly to the target by 70 % (same schedule for every algorithm). Without it, early exploration under
        motion blur practically never captures the best view, so stochastic policies never see a success."""

        def _on_step(self):
            if self.num_timesteps % 1000 < n_envs:
                f = (self.num_timesteps / steps - 0.3) / 0.4
                self.training_env.env_method("set_wind", wind * float(np.clip(f, 0.0, 1.0)))
            return True

        def _on_training_start(self):
            self.training_env.env_method("set_wind", 0.0)
    callbacks.append(WindCurriculum())
model.learn(total_timesteps=steps, callback=callbacks)
minutes = (time.time() - t0) / 60
model.save(os.path.join(out, "final_model"))

# ---------------- test ----------------
best = os.path.join(out, "best_model.zip")
m = load(best if os.path.exists(best) else os.path.join(out, "final_model.zip"), args.algo)
torch.manual_seed(args.seed)
test_env = make()
n_test = 5 if args.preset == "quick" else worlds.N_TEST[args.agent]
label = args.algo + (f"_{args.tag}" if args.tag else "")
rows = worlds.evaluate_rows(test_env, Policy(m, stochastic=stochastic), n_test,
                            extra=dict(world=args.world, agent=args.agent, algo=label,
                                       seed_train=args.seed, setting="train-structure", wind=wind))
if args.agent == "B":                                      # robustness: fixed wind strengths
    for w in (0.0, 0.5, 1.0):
        rows += worlds.evaluate_rows(worlds.make_env(args.world, "B", detector=args.detector, wind=w, wind_random=False),
                                     Policy(m), n_test, extra=dict(world=args.world, agent="B", algo=label,
                                                                   seed_train=args.seed, setting=f"wind={w}", wind=w))
if args.agent == "A" and args.world == "3d":                # zero-shot generalisation to unseen structures
    from journal.env3d import TEST_STRUCTURES
    for s in TEST_STRUCTURES:
        env_s = worlds.make_env("3d", "A", detector=args.detector, structure=s)
        rows += worlds.evaluate_rows(env_s, Policy(m), max(3, n_test // 4),
                                     extra=dict(world="3d", agent="A", algo=label, seed_train=args.seed,
                                                setting=f"unseen:{s}", wind=0.0))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(out, "episodes.csv"), index=False)
main = df[df.setting == "train-structure"]
summary = dict(name=name, world=args.world, agent=args.agent, algo=args.algo, tag=args.tag, seed=args.seed,
               demo=(args.demo or ("nbv" if args.world == "3d" else "raster")) if args.algo == "dqfd" else None,
               detector=args.detector, steps=steps, preset=args.preset, train_minutes=round(minutes, 2),
               wind=wind, stochastic=stochastic,
               test={k: float(main[k].mean()) for k in ("ret", "success", "steps", "coverage", "mean_uncertainty",
                                                         "defects_found", "false_positives", "miou", "energy_used")
                     if k in main})
summary["test"]["return"] = summary["test"].pop("ret")
if args.agent == "C" and sub:
    summary["subagents"] = {k: v[1] for k, v in sub.items()}
json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=2)
print(f"[done] {name}: {minutes:.1f} min | test " + " ".join(f"{k} {v:.3f}" for k, v in summary["test"].items()))
