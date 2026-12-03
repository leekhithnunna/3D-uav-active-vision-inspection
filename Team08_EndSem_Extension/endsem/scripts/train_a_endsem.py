"""
E1 + E2 - Agent A end-sem (owner: Yeseswini).

E1  Double / Dueling DQN ablation (fixes the late-training evaluation oscillation of vanilla DQN):
      --variant dqn | double | dueling | double_dueling
E2  Real-image transfer with a CURRICULUM (Part I: only 25 % success on DeepCrack uncertainty):
      --detector mixed --curriculum   : share of real-image episodes p_real rises 0 -> 1 over --cur_end of
                                        training, and the real-image success threshold tightens from
                                        --unc_start to the calibrated value (0.282)
      --init <Part I DQN .zip>        : warm start (transfer learning) instead of learning from scratch
    --size_curriculum               : (recommended for E2) HORIZON curriculum: bridges 4x8 -> 6x12 -> 8x16 with the
                                        strict real-image threshold from the start (see README for why)
    --demos N --pretrain_steps K    : (E2, best) LEARNING FROM DEMONSTRATIONS (DQfD): fill the replay buffer with
                                        N dense-raster missions on the training env, pre-train the Q-network for K
                                        gradient steps with TD loss + large-margin loss, then keep learning online
                                        (epsilon from 0.2; the margin loss on demo states stays on)
E5  (optional) --random_size          : train on random bridge sizes 6x12 .. 10x20 and defect ratio 10-30 %

Evaluation is always on the SAME seeded bridges (seed0=1000) for the new agent and the raster baselines.
With --detector mixed / learned the final evaluation uses the real-image detector only.

Colab recipes (see notebooks/01_EndSem_AgentA_Yeseswini.ipynb):
  E1: !python endsem/scripts/train_a_endsem.py --variant double_dueling --steps 200000 --out $OUT/agentA_dd
      !python endsem/scripts/train_a_endsem.py --variant dqn            --steps 200000 --out $OUT/agentA_vanilla
  E2: !python endsem/scripts/train_a_endsem.py --variant double --detector mixed --curriculum \
            --init $PART1_A --steps 300000 --out $OUT/agentA_curriculum
"""
import argparse
import os

import _path  # noqa: F401
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import LinearSchedule

from endsem.common import CACHE, PART1, CurriculumCallback, SizeCurriculumCallback, Timer, save_hparams
from endsem.ddqn import DoubleDuelingDQN, overestimation
from endsem.env_ext import InspectionEnvX
from endsem.baselines_ext import RasterNavX, evaluate, policy_of, print_table, sb3_load, write_table

p = argparse.ArgumentParser()
p.add_argument("--variant", default="double_dueling", choices=["dqn", "double", "dueling", "double_dueling"])
p.add_argument("--steps", type=int, default=200_000)
p.add_argument("--detector", default="analytic", choices=["analytic", "learned", "mixed"])
p.add_argument("--cache", default=CACHE)
p.add_argument("--curriculum", action="store_true", help="E2 (variant 1): p_real 0->1 and threshold annealing")
p.add_argument("--size_curriculum", action="store_true",
               help="E2 (variant 2, recommended): small bridges first 4x8 -> 6x12 -> 8x16 (short horizon first)")
p.add_argument("--cur_end", type=float, default=0.6, help="fraction of training at which the curriculum ends")
p.add_argument("--unc_start", type=float, default=0.36, help="E2: initial real-image success threshold")
p.add_argument("--cur_p0", type=float, default=None,
               help="E2: initial share of real-image episodes (default 0 for --detector mixed, 1 for learned)")
p.add_argument("--init", default=None, help="warm start from a Part I DQN .zip (variants dqn / double only)")
p.add_argument("--demos", type=int, default=0, help="E2: number of raster_low demonstration missions in the buffer")
p.add_argument("--pretrain_steps", type=int, default=20_000, help="E2: gradient steps on the demonstrations")
p.add_argument("--lambda_margin", type=float, default=1.0, help="E2: weight of the DQfD large-margin loss (0 = off)")
p.add_argument("--random_size", action="store_true", help="E5: random bridge sizes + defect ratios")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--lr", type=float, default=5e-4)
p.add_argument("--gamma", type=float, default=0.995)
p.add_argument("--eps_fraction", type=float, default=0.1, help="Part I CO5 study: 10 % decay was best")
p.add_argument("--eps_start", type=float, default=1.0)
p.add_argument("--eps_final", type=float, default=0.05)
p.add_argument("--episodes", type=int, default=20)
p.add_argument("--out", default="runs/agentA_endsem")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
if (args.init or args.demos) and args.eps_start == 1.0:
    args.eps_start = 0.3 if args.init else 0.2      # fine-tuning / demos: start with little exploration
double = args.variant in ("double", "double_dueling")
dueling = args.variant in ("dueling", "double_dueling")
INFO = ("coverage", "mean_uncertainty", "defects_found", "miou", "energy_used", "success", "real_detector")


def make_env(eval_mode=False):
    kw = dict(detector=args.detector, cache_path=args.cache if args.detector != "analytic" else None)
    if args.detector == "mixed":
        kw["p_real"] = 1.0 if eval_mode else (0.0 if args.curriculum else 0.5)
    if args.detector == "learned" and args.curriculum and not eval_mode:
        kw["detector"], kw["p_real"] = "mixed", 1.0          # same as learned, but exposes the curriculum hooks
    if args.size_curriculum and not eval_mode:
        kw["size_choices"] = [(4, 8)]                           # first stage; the callback widens it
    if args.random_size and not eval_mode:
        kw.update(size_choices=[(6, 12), (8, 16), (10, 20)], ratio_range=(0.1, 0.3))
    return InspectionEnvX("navigate", **kw)


env = Monitor(make_env(), os.path.join(args.out, "monitor_train"), info_keywords=INFO)
eval_env = Monitor(make_env(eval_mode=True), os.path.join(args.out, "monitor_eval"), info_keywords=INFO)

hp = dict(learning_rate=args.lr, buffer_size=100_000, learning_starts=5_000, batch_size=128, gamma=args.gamma,
          train_freq=4, gradient_steps=1, target_update_interval=1_000, exploration_fraction=args.eps_fraction,
          exploration_initial_eps=args.eps_start, exploration_final_eps=args.eps_final,
          policy_kwargs=dict(net_arch=[256, 256]))
save_hparams(args.out, hp, args, double=double, dueling=dueling)

model = DoubleDuelingDQN("MlpPolicy" if dueling else "PlainMlpPolicy", env, double=double, device="cpu",
                         seed=args.seed, verbose=0, tensorboard_log=os.path.join(args.out, "tb"), **hp)
if args.init:
    assert not dueling, "--init needs the same network shape as Part I: use --variant dqn or double"
    model.set_parameters(args.init, exact_match=False, device="cpu")
    model.exploration_schedule = LinearSchedule(args.eps_start, args.eps_final, args.eps_fraction)
    print(f"warm-started from {args.init}")

callbacks = [CheckpointCallback(save_freq=50_000, save_path=os.path.join(args.out, "checkpoints"), name_prefix="agentA"),
             EvalCallback(eval_env, eval_freq=10_000, n_eval_episodes=10, deterministic=True,
                          best_model_save_path=os.path.join(args.out, "best"), log_path=os.path.join(args.out, "eval"))]
if args.curriculum:
    assert args.detector != "analytic", "--curriculum needs --detector mixed or learned"
    p0 = args.cur_p0 if args.cur_p0 is not None else (0.0 if args.detector == "mixed" else 1.0)
    callbacks.append(CurriculumCallback(args.steps, p0=p0, p1=1.0, end=args.cur_end,
                                        unc0=args.unc_start, unc1=eval_env.unwrapped.success_unc_real))

if args.demos:
    import numpy as np
    from stable_baselines3.common.logger import configure
    demo_env = make_env()
    raster = RasterNavX(2, env=demo_env)
    n_tr, n_ok, d_obs, d_act = 0, 0, [], []
    for i in range(args.demos):
        obs, _ = demo_env.reset(seed=100_000 + i)
        raster.reset()
        done = False
        while not done:
            a = raster(obs)
            nxt, r, term, trunc, info = demo_env.step(a)
            model.replay_buffer.add(obs[None], nxt[None], np.array([[a]]), np.array([r], np.float32),
                                    np.array([term]), [{"TimeLimit.truncated": trunc}])
            d_obs.append(obs)
            d_act.append(a)
            obs, done, n_tr = nxt, term or trunc, n_tr + 1
        n_ok += int(info["success"])
    print(f"demonstrations: {args.demos} raster_low missions, {n_tr} transitions, success {n_ok / args.demos:.2f}")
    model.set_demonstrations(d_obs, d_act, lambda_margin=args.lambda_margin)
    model.set_logger(configure(None, []))
    model.train(gradient_steps=args.pretrain_steps, batch_size=hp["batch_size"])   # Q-learning on the demos
    model.q_net_target.load_state_dict(model.q_net.state_dict())
    model.learning_starts = 0
    model.set_logger(configure(os.path.join(args.out, "tb"), ["tensorboard"]))
    print(f"pre-trained on demonstrations for {args.pretrain_steps} gradient steps")

if args.size_curriculum:
    callbacks.append(SizeCurriculumCallback(args.steps, end=args.cur_end, verbose=1))

with Timer() as tm:
    model.learn(total_timesteps=args.steps, callback=callbacks, log_interval=50)
model.save(os.path.join(args.out, "agentA_final"))
print(f"training time {tm.minutes:.1f} min")

# ---------------- evaluation on identical seeded bridges ----------------
best = os.path.join(args.out, "best", "best_model.zip")
agent = DoubleDuelingDQN.load(best if os.path.exists(best) else os.path.join(args.out, "agentA_final"), device="cpu")
test = make_env(eval_mode=True)
res = {f"{args.variant} (end-sem)": evaluate(test, policy_of(agent), args.episodes)}
key = "A" if args.detector == "analytic" else "A_learned"
if os.path.exists(PART1[key]):
    res[f"DQN Part I ({'analytic' if key == 'A' else 'real images, 500k steps'})"] = \
        evaluate(test, policy_of(sb3_load(PART1[key], "DQN")), args.episodes)
res["raster_mid"] = evaluate(test, RasterNavX(1, env=test), args.episodes)
res["raster_low (dense)"] = evaluate(test, RasterNavX(2, env=test), args.episodes)
print_table(res)
write_table(os.path.join(args.out, "agentA_vs_baselines.csv"), res,
            extra={"variant": args.variant, "detector": "real" if args.detector != "analytic" else "analytic",
                   "train_minutes": round(tm.minutes, 1)})
ov = overestimation(agent, make_env(eval_mode=True))
print("over-estimation check (predicted max Q vs actual discounted return):", ov)
import json  # noqa: E402
json.dump(ov, open(os.path.join(args.out, "overestimation.json"), "w"), indent=2)
print(f"\nAll outputs in {args.out}")
