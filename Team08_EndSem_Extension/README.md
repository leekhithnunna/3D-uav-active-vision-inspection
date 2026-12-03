# Team 08 - End-Semester Project
## Uncertainty-Aware Active Vision for UAV-Based Infrastructure Inspection Using Deep Reinforcement Learning

**22AIE401 Reinforcement Learning, AY 2026-27, Amrita School of Computing, Bengaluru**
K. S. G. Yeseswini (BL.EN.U4AIE23013) | N. Leekhith Sri Krishna (BL.EN.U4AIE23060) | Mukhesh V (BL.EN.U4AIE23036) | Faculty: Dr. Amudha J.

The mid-semester mini project (Part I) built a shared Gymnasium environment and three cooperating agents:
A (DQN, *where to fly*), B (PPO, *how to look*) and C (A2C, *explore / refine / return*). Part I also documented
where that system fell short. The end-semester project **extends the same system** and takes on each of those
weaknesses in turn. Every Part I file, model and number is kept, and still reproduces exactly.

> Part I documentation (environment contract, Part I results, Evaluation_Metrics): the Part I README on GitHub,
> https://github.com/leekhithnunna/uav-active-vision-inspection

---

## Contents
1. [What is in this zip](#1-what-is-in-this-zip)
2. [Quick start in Google Colab](#2-quick-start-in-google-colab)
3. [What we are extending for the end-sem (overview)](#3-what-we-are-extending-for-the-end-sem)
4. [E1 - Double + Dueling DQN (Agent A)](#e1---double--dueling-dqn-agent-a-yeseswini)
5. [E2 - Real-image transfer with DQfD (Agent A)](#e2---real-image-transfer-with-dqfd-agent-a-yeseswini)
6. [E3 - Quality-aware, closed-loop supervisor (Agent C)](#e3---quality-aware-closed-loop-supervisor-agent-c-mukhesh)
7. [E4 - Wind-robust view refiner (Agent B)](#e4---wind-robust-view-refiner-agent-b-leekhith)
8. [E5 - Zero-shot generalisation to unseen bridges](#e5---zero-shot-generalisation-to-unseen-bridges-leekhith)
9. [Integration: Part I hierarchy vs end-sem hierarchy](#9-integration-part-i-hierarchy-vs-end-sem-hierarchy)
10. [Course outcomes](#10-course-outcomes-co-mapping)
11. [Live demo](#11-live-demo)
12. [Reproducibility, tests and file formats](#12-reproducibility-tests-and-file-formats)
13. [Limitations and future work](#13-limitations-and-future-work)
14. [References](#14-references)

---

## 1. What is in this zip

This zip contains **only the end-semester work**. It is an overlay for the Part I repository
(https://github.com/leekhithnunna/uav-active-vision-inspection): the folders below use the same paths as the
repo, so extracting them into the repo root adds the end-sem files next to the untouched Part I code, models and
detector cache. The end-sem code imports the Part I environment and loads the Part I models, so it needs that repo.

```
Team08_EndSem_Extension/
├── README.md                    <- this file (end-sem; replaces the repo README, Part I README is in git history / GitHub)
├── requirements.txt
├── notebooks/                   <- END-SEM COLAB NOTEBOOKS (start here)
│   ├── 00_START_HERE_Setup_and_Checks.ipynb      setup, unit tests, Part I reproduction, reference results
│   ├── 01_EndSem_AgentA_Yeseswini.ipynb          E1 Double/Dueling DQN, E2 DQfD on real images
│   ├── 02_EndSem_AgentB_Integration_Leekhith.ipynb E4 wind-robust PPO, E5 generalisation, integration, all plots
│   ├── 03_EndSem_AgentC_Mukhesh.ipynb            E3 quality-aware closed-loop supervisor
│   └── 04_Live_Demo_Colab.ipynb                  Part I demos 1-9 + end-sem demos 10-12 as GIFs
├── endsem/                      <- END-SEM SOURCE CODE
│   ├── env_ext.py               InspectionEnvX: Part I env + bridge size / density, detector mixing, wind,
│   │                            quality-aware supervisor reward, neighbourhood Refine (default = Part I, exactly)
│   ├── ddqn.py                  Double DQN target, Dueling Q-network, DQfD large-margin loss (SB3 subclass)
│   ├── baselines_ext.py         size-generic raster, wind-aware scripted refiner, model loading, CI tables
│   ├── common.py                paths to Part I models, curriculum / option-usage callbacks
│   ├── demo_endsem.py           end-sem live demos (GIF + PNG)
│   ├── scripts/                 train_a_endsem.py, train_b_wind.py, train_c_quality.py,
│   │                            eval_generalisation.py, run_full_endsem.py, make_plots.py
│   └── tests/test_endsem.py     17 pytest checks (incl. step-for-step equivalence with the Part I env)
├── endsem_runs/                 <- REFERENCE END-SEM RESULTS: trained models, CSV tables, plots, demo GIFs,
│                                   ablations and logs (agentA_dd, agentA_dqfd, agentB_wind, agentC_final, ...)
├── Live_Demo/                   <- only the end-sem additions: demos/d10-d12, updated run_demo.py (menu 1-12),
│                                   updated Live_Demo/README.md, backup GIFs/PNGs for demos 10-12
└── tools/                       build_notebooks.py, make_package.sh
```

---

## 2. Quick start in Google Colab

1. Upload `Team08_EndSem_Extension.zip` (the zip itself, not unzipped) to Google Drive in **`MyDrive/RL_Project/`**.
2. Open `notebooks/00_START_HERE_Setup_and_Checks.ipynb` in Colab (File -> Upload notebook). A CPU runtime is enough.
3. Run the first cell (**Step 0 - setup**). It mounts Drive, **clones the Part I repo from GitHub** to
   `/content/uav-active-vision-inspection`, copies the end-sem files from the zip on top, installs
   `stable-baselines3==2.9.0` and `gymnasium==1.3.0`, and creates **`MyDrive/RL_Project/endsem_outputs/`**, where
   everything you train is saved.
4. Run notebook 00 to the end (about 3 minutes): tests, Part I reproduction, reference end-sem results.
5. Each member runs their own notebook (01 / 03 / 02). Notebook 02 runs the team integration and builds all
   figures, so run it last. Notebook 04 is the live demo (it downloads DeepCrack from GitHub for demo 5).

**Locally (laptop):** clone the Part I repo, then extract the *contents* of `Team08_EndSem_Extension/` into the
repo root (say yes to overwriting `README.md`, `Live_Demo/run_demo.py` and `Live_Demo/README.md`).

If your Drive folder is not `MyDrive/RL_Project`, change `DRIVE_DIR` in the setup cell. Every notebook uses
`pick(your_run, reference_run)`: until you have trained a component, the shipped reference model is used, so any
notebook runs in any order.

Approximate CPU training times (measured while building this package; Colab is similar):

| Run | Script | Time |
|---|---|---|
| E1 vanilla / Double-Dueling DQN, 200k steps each | `train_a_endsem.py` | ~7 min each |
| E2 DQfD, 100 demos + 30k pre-train + 200k steps | `train_a_endsem.py --demos 100` | ~6-8 min |
| E4 wind-robust PPO, 500k steps | `train_b_wind.py` | ~10 min |
| E3 supervisor, 100k decisions (PPO + BC) | `train_c_quality.py` | ~5-10 min |
| E5 generalisation sweep (no training) | `eval_generalisation.py` | ~3 min |
| Integration, 2 winds x 6 configurations | `run_full_endsem.py` | ~3 min |

---

## 3. What we are extending for the end-sem

| # | Part I limitation (from our own results) | End-sem extension | Owner | Reference result |
|---|---|---|---|---|
| **E1** | Vanilla DQN: evaluation return oscillated late in training (36.2 -> 14.0 -> 30.4); best checkpoint had to be kept | **Double DQN + Dueling network** (own SB3 subclass) | Yeseswini | late-training eval std **10.0 -> 1.7**; steps **86.3 -> 73.2**, energy **0.457 -> 0.390** at the same epsilon schedule |
| **E2** | Agent A on real DeepCrack uncertainty: **25 % success** after 500k steps (dense raster: 100 %) | Diagnosed as an **exploration trap**; solved with **DQfD** (demonstrations + large-margin loss). 3 other ideas tested and documented | Yeseswini | real-image success **25 % -> 100 %** (matches the demonstrator; 0 % for the 3 failed ideas) |
| **E3** | Supervisor **never chose Refine** (0 %): Agent B was unused inside the learned hierarchy; C trained with scripted sub-agents | Four causes found and fixed: neighbourhood Refine target, quality-aware reward, 2 new observations, **behaviour cloning + PPO + stochastic execution**; closed-loop training with end-sem A and B under wind | Mukhesh | Refine **0 % -> 23 %**, mIoU **0.530 -> 0.633**, defects **21.5 -> 23.8**, highest return of all supervisors (see section 6) |
| **E4** | Agent B's calm-air task was too easy: PPO = scripted controller (3.7 steps) | **Wind**: drift, gusts, actuation noise, **motion blur**, drift sensor; **domain-randomised PPO** | Leekhith | at wind 1.0: success Part I PPO **24.5 %**, scripted 42.5 %, **end-sem PPO 79.5 %** (hand-tuned controller 84.5 %) |
| **E5** | Trained and tested on **one** bridge (8 x 16, 20 % defects) | Size-generic environment; **zero-shot** test on 6x12 ... 12x24, 10/20/30 % defects | Leekhith | 85-100 % success up to 2.25x the area at 10-20 % defects, with 20-60 % fewer steps than the dense raster; breaks down on large *and* dense bridges |
| **INT** | Learned hierarchy found ~1 defect fewer than the scripted one | End-sem hierarchy (E1 A + E4 B + E3 C), ablations, calm and wind | Leekhith | see section 9 |

**One theme runs through E2 and E3:** both agents were stuck in **exploration traps**, where the better behaviour
(a full low-altitude sweep for A, an occasional close-up for C) is never tried, so its value is never learned.
Both are solved by **learning from demonstrations** (DQfD for the value-based agent, behaviour cloning for the
policy-gradient agent), followed by ordinary RL fine-tuning.

**Engineering guarantee:** `endsem/env_ext.py::InspectionEnvX` is a parametrised copy of the Part I environment.
With default arguments it is **step-for-step identical** to `uav_inspection/env/inspection_env.py`, in every mode
and with both detectors (`test_default_matches_part1`). Part I models therefore run unchanged inside every
end-sem experiment.

---

## E1 - Double + Dueling DQN (Agent A, Yeseswini)

**What.** Two classic DQN improvements, implemented as a subclass of Stable-Baselines3's DQN (`endsem/ddqn.py`):
- **Double DQN** (van Hasselt et al., 2016). Vanilla target: `y = r + g * max_a' Q_target(s', a')`. The max of
  noisy estimates is biased upward. Double target: `y = r + g * Q_target(s', argmax_a' Q_online(s', a'))`. The
  online network *chooses* the action and the target network *evaluates* it.
- **Dueling network** (Wang et al., 2016). `Q(s,a) = V(s) + A(s,a) - mean_a A(s,a)`. The value of *being at a
  place* is learned once for all 6 actions, which helps when many actions have similar values (as on open,
  already-seen bridge areas).

**Why.** Part I's vanilla DQN oscillated in late training, and the best checkpoint had to be kept.

**Fair comparison.** Same seed, same network [256, 256], same 10 % epsilon-decay schedule (the winner of the Part I
CO5 study) for both runs. The only difference is the algorithm. 20 seeded bridges, analytic detector:

| Policy | Return | Success | Steps | Energy | Defects /26 | mIoU |
|---|---|---|---|---|---|---|
| DQN Part I (eps decay 30 %) | 35.06 | 100 % | 88.3 | 0.502 | 21.8 | 0.539 |
| vanilla DQN, end-sem retrain (eps 10 %) | 36.00 | 100 % | 86.3 | 0.457 | 22.7 | 0.554 |
| **Double + Dueling DQN (eps 10 %)** | **37.92** | **100 %** | **73.2** | **0.390** | 21.8 | 0.548 |
| dense raster (low altitude) | 35.43 | 100 % | 123.0 | 0.625 | 23.5 | 0.626 |

| Training stability (eval return every 10k steps) | vanilla | Double + Dueling |
|---|---|---|
| std of eval return, 2nd half of training | 10.01 | **1.70** |
| worst eval return, 2nd half | 2.19 | **32.71** |
| first time eval return >= 35 | 130k steps | **110k steps** |

- At the same schedule, Double + Dueling needs **15 % fewer steps and 15 % less energy** than vanilla DQN, and is
  **6x more stable** late in training. That is exactly the Part I problem.
- Over-estimation check (`overestimation.json`: predicted max Q(s0) vs the actual discounted return): both nets
  *under*-estimate here (bias -10.3 vanilla, -7.8 Double-Dueling), because the large success bonus arrives late.
  Double-Dueling's estimate is closer to the truth. Report it honestly: the gain comes from stability and the
  dueling value stream, not from fixing an over-estimation that this task does not show.

Run: `python endsem/scripts/train_a_endsem.py --variant double_dueling --steps 200000 --out OUT/agentA_dd`
(`--variant dqn | double | dueling | double_dueling` gives the full 2x2 ablation).

---

## E2 - Real-image transfer with DQfD (Agent A, Yeseswini)

**Problem.** With the real DeepCrack detector, Part I's DQN reached only 25 % success after 500k steps.

**Diagnosis.** With real images, mid altitude only reaches view quality q1 (`alt_q = [0, 1, 3]`), and the
calibrated target (mean uncertainty <= 0.282) needs a **low** view of almost every cell: about 125 one-cell steps
before the success bonus. The reward is *not* the problem: the dense raster earns 33.8 against the DQN's 15.3, so
the low sweep is the better policy *under the existing reward*. The DQN simply never finds it by random
exploration. That is an **exploration trap**.

**What we tried** (all on the same 20 real-image bridges, `endsem_runs/_E2_attempts/E2_attempts_real_images.csv`):

| Attempt | Idea | Success | Return | Why it failed / worked |
|---|---|---|---|---|
| Part I DQN, 500k steps | plain DQN | 25 % | 15.27 | rarely discovers a full low sweep |
| E2a threshold curriculum | success threshold 0.36 -> 0.282 | 0 % | 9.19 | the loose threshold teaches *mid* altitude, which then has to be unlearned (training success fell 79 % -> 0 % as it tightened) |
| E2b size curriculum | bridges 4x8 -> 6x12 -> 8x16 | 0 % | 5.64 | learned the low sweep on 4x8 (59 % training success) but did not carry it to 8x16 |
| E2c demonstrations, TD loss only | raster missions in the replay buffer | 0 % | 2.86 | Q over-estimated by **+14.5** for actions the demonstrator never took |
| **E2d DQfD** | demonstrations **+ large-margin loss** | **100 %** | **33.77** | margin loss pins the demonstrated action above all others; Q-bias only +1.1 |
| dense raster (the demonstrator) | scripted | 100 % | 33.77 | |

**DQfD** (Hester et al., 2018). 100 dense-raster missions (12,320 transitions) go into the replay buffer. The
network is pre-trained for 30k gradient steps on `TD loss + 1.0 * J_E`, with
`J_E = max_a [Q(s,a) + l(a_E, a)] - Q(s, a_E)` (`l = 0.8` if `a != a_E`). Then it keeps learning online
(epsilon 0.2 -> 0.05), with the margin loss on demonstration states kept on.

**Honest reading.** DQfD lifts real-image success from 25 % to 100 %, but its path is *identical* to the dense
raster's (123.1 steps, energy 0.626). With this detector there is little room to be clever: every cell needs a
low view. On real images, the value of active vision would come from a detector that is good at mid altitude
(future work). E2c vs E2d is a clean ablation of the margin loss (viva material).

Run: `python endsem/scripts/train_a_endsem.py --variant double --detector learned --demos 100 --pretrain_steps 30000 --lambda_margin 1.0 --steps 200000 --out OUT/agentA_dqfd`

---

## E3 - Quality-aware, closed-loop supervisor (Agent C, Mukhesh)

**Problem.** Part I's A2C supervisor never chose Refine: 0 % of decisions on every evaluation bridge.

**Diagnosis: four causes, each measured, each fixed** (`endsem/scripts/train_c_quality.py`):

| # | Cause (measured with the rule supervisor) | Fix | Effect |
|---|---|---|---|
| 1 | **Option design.** "Refine the most uncertain cell *in view*": 67 % of Refine calls happened at low altitude, where the footprint is one cell. Target was a defect only 51 % of the time. A Refine decision earned **0.47** vs **2.97** for Explore | Refine targets the most uncertain cell in the **5x5 neighbourhood**; the UAV flies there first and pays the move energy (`refine_radius=2`) | Refine value **x2.2** (1.03), target is a defect **74 %** |
| 2 | **Reward** paid +2 only for the *first* detection; a sharper close-up earned nothing | `sup_reward="quality"`: + 1.5 x gain in summed IoU on defects, - 0.5 x new false positives, + 5 x final mIoU on safe return | close-ups are paid for |
| 3 | **Observation** could not tell whether anything nearby was worth refining | + max and mean uncertainty of the neighbourhood (obs 6 -> 8) | |
| 4 | **Exploration trap + representation.** Even with 1-3, A2C (0-3 %) and PPO (0 %) never adopt Refine: it is worth only ~4 % of return. And the best *memoryless* policy of this POMDP is a **mixture** of Explore and Refine (Singh, Jaakkola & Jordan, 1994); argmax execution destroys it | **Behaviour-clone the rule supervisor** (300 missions), **fine-tune with PPO**, **execute stochastically** (seeded) | Refine **23 %** |

Plus **closed-loop training:** the learned Agent A and Agent B run inside every option (Part I trained C with
scripted stand-ins).

**Result** (`endsem_runs/agentC_quality/`: Part I A and B inside, calm air, 40 bridges, quality reward for everyone):

| Supervisor | Return | Safe return | Decisions | Defects /26 | False pos. | mIoU | Energy | Refine |
|---|---|---|---|---|---|---|---|---|
| A2C Part I (scripted sub-agents) | 61.67 | 100 % | 17.2 | 21.50 | 1.88 | 0.530 | 0.518 | 0 % |
| A2C Part I (+ learned A) | 67.47 | 100 % | 29.7 | 23.20 | 1.68 | 0.590 | 0.830 | 0 % |
| RuleSupervisor | 69.09 | 100 % | 27.7 | 23.25 | 1.98 | 0.628 | 0.909 | 31 % |
| **PPO + BC, end-sem [stochastic]** | **70.50** | **100 %** | 29.1 | **23.75** | **1.60** | **0.633** | 0.931 | **23 %** |
| PPO + BC, end-sem [argmax] | 67.59 | 97.5 % | 31.6 | 23.23 | 1.63 | 0.600 | 0.901 | 3 % |

**FINAL supervisor** (`endsem_runs/agentC_final/`): the same recipe, trained closed-loop with the **end-sem** Agent A
(E1) and the **wind-robust** Agent B (E4) inside, under random wind U(0, 1). This was needed because the calm-air
supervisor emptied the battery in 20 % of windy missions: windy refines cost more than it expected.

Evaluated under random wind U(0, 1), 40 bridges, with the end-sem A and B inside for every supervisor:

| Supervisor | Return | Safe return | Decisions | Defects /26 | False pos. | mIoU | Energy | Refine |
|---|---|---|---|---|---|---|---|---|
| A2C Part I (scripted sub-agents) | 64.64 | 100 % | 17.1 | 22.35 | 1.73 | 0.558 | 0.475 | 0 % |
| A2C Part I (+ learned A) | 67.27 | 100 % | 30.0 | 23.10 | 1.45 | 0.589 | 0.777 | 0 % |
| RuleSupervisor | 64.78 | **95 %** | 23.4 | 22.35 | 1.90 | 0.574 | 0.929 | 31 % |
| **End-sem final [stochastic]** | 68.93 | **100 %** | 26.1 | 23.40 | **1.43** | 0.613 | 0.882 | 19 % |
| **End-sem final [argmax]** | **69.35** | **100 %** | 26.7 | **23.50** | 1.48 | **0.619** | 0.892 | 17 % |

Two things changed once C was trained with its real sub-agents in wind: it never empties the battery (the rule
supervisor does, in 5 % of windy missions), and it learned a clear **"explore the whole bridge first, then make
close-ups of the most uncertain spots, then return"** plan. That plan is deterministic, so argmax execution now
works as well as sampling (17 % Refine). See demo 11 / `endsem_runs/demo/E3_supervisor_mission.gif`
(same bridge: 0 vs 8 Refines, mIoU 0.549 -> 0.639).

Trade-off (say it in the viva): the end-sem supervisor spends the battery budget (energy ~0.9 vs 0.52) to buy
inspection quality (+19 % mIoU, +2.3 defects, fewer false positives). It always returns home safely.

---

## E4 - Wind-robust view refiner (Agent B, Leekhith)

**Problem.** In calm air Agent B matched the scripted upper bound (100 %, 3.7 steps). The task was too easy to show
what RL adds.

**Wind model** (`InspectionEnvX(mode="refine", wind=...)`, constants in `endsem/env_ext.py`):
- per-episode constant **drift** up to 0.2 per step (random direction in distance / angle / lateral offset)
- **Ornstein-Uhlenbeck gusts** (std 0.04, mean reversion 0.3) and multiplicative **actuation noise** (15 %)
- **motion blur:** the *captured* view quality drops by the UAV's net motion during the step
  (`q = round(4 * (s - |move|))`), so a sharp image needs a **steady hover against the wind**
- a **drift sensor** (IMU / odometry): observation 6 -> 9 (`[d, angle, lateral, u, battery, time, drift x3]`)

**Training.** PPO, [128, 128], 8 environments, 500k steps, **domain randomisation** (wind strength ~ U(0, 1) per
episode). The same reward as Part I (potential-based shaping unchanged).

**Robustness sweep** (200 seeded targets per wind strength, `endsem_runs/agentB_wind/robustness_sweep.csv`):

| Success rate | wind 0 | 0.25 | 0.5 | 0.75 | 1.0 |
|---|---|---|---|---|---|
| PPO Part I (never saw wind, 6-D obs) | 100 % | **1 %** | 26 % | 37 % | 24.5 % |
| scripted ApproachRefiner (Part I upper bound) | 100 % | 100 % | 100 % | 92.5 % | 42.5 % |
| WindAwareApproach (hand-tuned drift compensation) | 100 % | 100 % | 100 % | 99.5 % | 84.5 % |
| **PPO wind-robust (end-sem)** | **100 %** | **100 %** | **100 %** | **99.5 %** | **79.5 %** |

| Steps to best view | 0 | 0.25 | 0.5 | 0.75 | 1.0 |
|---|---|---|---|---|---|
| PPO Part I | 3.6 | 29.8 | 25.9 | 24.7 | 27.0 |
| scripted ApproachRefiner | 3.5 | 5.3 | 6.7 | 13.8 | 24.3 |
| WindAwareApproach | 3.5 | 5.3 | 6.1 | 8.6 | 14.9 |
| **PPO wind-robust** | 3.8 | 5.5 | 6.4 | 8.9 | 16.0 |

- **Robustness gap:** Part I PPO collapses as soon as there is *any* wind (1 % at 0.25). It learned to approach
  at full speed, which is optimal in calm air but blurs every capture once motion blur exists.
- The end-sem PPO learned, **from reward alone**, to slow down near the target and hold against the drift. It
  nearly doubles the success of the Part I scripted upper bound at full wind and comes within 5 points of a
  controller that a human designed with knowledge of the wind model.
- Optional CO5 extension: `--algo sac` trains SAC on the same task (off-policy vs on-policy).

Run: `python endsem/scripts/train_b_wind.py --steps 500000 --episodes 200 --out OUT/agentB_wind`

---

## E5 - Zero-shot generalisation to unseen bridges (Leekhith)

**Question.** Part I trained and tested on one bridge. Does the navigator work on bridges it never saw?

**Why it can.** Agent A's observation is **egocentric**: a 7x7 window around the UAV plus a 2x4 block summary
(computed by adaptive pooling for any size) plus normalised position, altitude and battery, i.e. 118 values for
*every* bridge size. Battery costs and the step limit scale with bridge area, so the dense raster can always finish.

**Success rate**, no retraining (20 bridges per cell, `endsem_runs/generalisation/generalisation.csv`; raster = 100 % everywhere):

| Bridge (cells) | defects 10 % | 20 % | 30 % |
|---|---|---|---|
| 6 x 12 (0.56x) | 100 / 100 | 100 / 100 | 95 / 100 |
| **8 x 16 (trained)** | 100 / 100 | 95 / 100 | 100 / 100 |
| 10 x 20 (1.56x) | 100 / 95 | 95 / 90 | 50 / 85 |
| 12 x 24 (2.25x) | 100 / 100 | 95 / 85 | 85 / 50 |

(each cell: DQN Part I / Double-Dueling E1)

- Up to 2.25x the trained area at 10-20 % defects: **85-100 % success with 20-60 % fewer steps** than the dense
  raster (e.g. 12x24 / 10 %: 160 vs 275 steps). At 30 % defects the saving shrinks (5-31 %) and on the two
  largest bridges it disappears.
- **Failure region:** large *and* dense bridges (10x20 and 12x24 at 30 %). More defects means higher residual
  uncertainty, so the agent must fly lower over more cells than anything it saw in training.
- Double-Dueling generalises better on small and medium bridges and worse on the largest dense one. That is a
  sign of fitting the trained size more tightly. `train_a_endsem.py --random_size` (random sizes and densities
  during training) is the prepared fix.

Run: `python endsem/scripts/eval_generalisation.py --models "DQN Part I=..." "Double-Dueling=..." --out OUT/generalisation`

---

## 9. Integration: Part I hierarchy vs end-sem hierarchy

`endsem/scripts/run_full_endsem.py`: 20 seeded bridges, quality reward and neighbourhood Refine for every
configuration, calm air (wind 0) and strong wind (0.75). END-SEM = C (E3 final) + A (E1 Double-Dueling) + B (E4 wind-robust).

| Configuration (wind 0 / wind 0.75) | Return | Safe return | Defects /26 | False pos. | mIoU | Energy | Refine |
|---|---|---|---|---|---|---|---|
| PART I hierarchy (C1 + A1 + B1) | 61.9 / 61.9 | 100 / 100 % | 21.50 / 21.50 | 2.15 / 2.15 | 0.528 / 0.528 | 0.52 / 0.52 | 0 % |
| **END-SEM hierarchy (C2 + A2 + B2)** | **68.8 / 68.3** | **100 / 100 %** | **22.95 / 22.95** | **1.50 / 1.55** | **0.626 / 0.612** | 0.87 / 0.88 | 22 / 17 % |
| ablation: END-SEM but Part I C | 64.5 / 64.5 | 100 / 100 % | 22.10 / 22.10 | 1.75 / 1.75 | 0.560 / 0.560 | 0.47 / 0.47 | 0 % |
| ablation: END-SEM but Part I B | 68.8 / 66.2 | 100 / **95 %** | 22.95 / 22.70 | 1.50 / 1.60 | 0.625 / 0.593 | 0.85 / 0.90 | 22 / 16 % |
| ablation: END-SEM but Part I A | 67.8 / 65.7 | 100 / **95 %** | 22.85 / 22.45 | 2.00 / 2.00 | 0.605 / 0.589 | 0.85 / 0.92 | 21 / 15 % |
| all scripted (rule + raster + approach) | 64.4 / 61.7 | 100 / 100 % | 21.85 / 21.35 | 1.90 / 1.90 | 0.559 / 0.520 | 0.94 / 0.94 | 31 % |

- The end-sem hierarchy is best on return, defects, false positives and mIoU **in calm air and in wind**, and
  always returns safely. Versus Part I: **mIoU +19 % (calm) / +16 % (wind), +1.45 defects, -30 % false positives**.
- **Every end-sem component matters.** Without the end-sem C there are no close-ups (mIoU 0.560). In wind, putting
  back Part I's B (blurred, slow refines) or Part I's A (more steps) costs quality and safety (95 % safe return).
- Part I's weakness "the learned hierarchy finds ~1 defect fewer than the scripted one" is reversed: the end-sem
  hierarchy finds 1.1 (calm) to 1.6 (wind) defects **more** than the all-scripted system.
- Cost: the end-sem hierarchy uses ~0.87 of the battery against 0.52 for Part I. It spends the budget on
  inspection quality, and the energy weight in the reward sets this trade-off.

Narrated end-to-end missions: `endsem_runs/full_endsem/demo_mission_wind0.0.txt` and `..._wind0.75.txt`.

---

## 10. Course outcomes (CO mapping)

| CO | Where it is shown in the end-sem |
|---|---|
| **CO1** RL vs other AI / ML | E2: supervised imitation (DQfD / BC) vs RL, and why imitation alone is not enough (E2c over-estimation); E4: learned vs hand-engineered controllers |
| **CO2** Formulate as an MDP, choose the algorithm | E3: option initiation and target design (semi-MDP), reward and observation redesign; E4: POMDP with a drift sensor; why PPO and not DQN for continuous wind compensation |
| **CO3** Implement RL algorithms | Double DQN, Dueling network, DQfD margin loss (own code on top of SB3), domain-randomised PPO, BC + PPO, curriculum callbacks |
| **CO4** Convergence, sample efficiency, regret | E1 stability (eval std 10.0 -> 1.7, steps to return >= 35: 130k -> 110k); E2 sample efficiency (DQfD reaches the raster's return in 10k online steps vs 25 % success after 500k); learning curves for every agent |
| **CO5** Exploration vs exploitation | E2 and E3: exploration traps and how demonstrations solve them; stochastic vs argmax execution (E3); domain randomisation as exploration over environments (E4); epsilon schedule (E1) |

---

## 11. Live demo

- **Laptop:** `python Live_Demo/run_demo.py` gives the menu with Part I demos 1-9 and **end-sem demos 10-12**:
  10 = E4 wind (Leekhith), 11 = E3 supervisor (Mukhesh), 12 = E5 generalisation (Leekhith).
- **Colab:** `notebooks/04_Live_Demo_Colab.ipynb` runs every demo headless and shows the GIFs inline.
- **Directly:** `python -m endsem.demo_endsem all --out endsem_demo` writes the three end-sem GIFs + PNGs.
- Pre-rendered GIFs: `endsem_runs/demo/`.

---

## 12. Reproducibility, tests and file formats

```bash
pip install -r requirements.txt
python uav_inspection/scripts/test_env.py      # Part I smoke test
python -m pytest endsem/tests -q               # 17 end-sem tests (equivalence with Part I, sizes, wind, DQfD, ...)
UAV_QUICK=1 jupyter nbconvert --execute notebooks/*.ipynb   # every notebook end-to-end with tiny runs
```
- Seeds: training `--seed 0`; evaluation bridges seeds 1000-1019 (as in Part I); wind targets 5000+; generalisation 7000+.
- Models: Stable-Baselines3 `.zip`. Load any of them with `endsem.baselines_ext.sb3_load(path)` (the algorithm is
  auto-detected). They were saved with Python 3.13, SB3 2.9.0 and Gymnasium 1.3.0.
- Every `*_vs_baselines.csv` has `<metric>_mean`, `_std`, `_ci95` (95 % confidence half-width) and `n`.
- **The reference numbers in this README are single-seed runs** made while building the package. Your Colab
  runs will differ slightly. Re-run with `--seed 1/2` for multi-seed confidence intervals (as Part I's
  Evaluation_Metrics did).

---

## 13. Limitations and future work

- **E2:** DQfD reproduces the demonstrator; it does not yet beat it. A detector that stays accurate at mid altitude
  (or a learned altitude-quality map) would give active vision room to help on real images.
- **E3:** the learned supervisor needs **stochastic execution**. A recurrent policy (memory of past options) could
  represent the Explore/Refine rhythm deterministically.
- **E5:** generalisation fails on large and dense bridges; train with `--random_size`.
- **Simulator:** still a 2-D grid; a 3-D simulator (AirSim) and real flight logs remain future work.
- All end-sem reference numbers are single-seed (section 12).

---

## 14. References

1. V. Mnih et al., "Human-level control through deep reinforcement learning," *Nature*, 2015. (DQN)
2. H. van Hasselt, A. Guez, D. Silver, "Deep reinforcement learning with double Q-learning," *AAAI*, 2016. (E1)
3. Z. Wang et al., "Dueling network architectures for deep reinforcement learning," *ICML*, 2016. (E1)
4. T. Hester et al., "Deep Q-learning from demonstrations," *AAAI*, 2018. (E2)
5. J. Schulman et al., "Proximal policy optimization algorithms," arXiv:1707.06347, 2017. (E3, E4)
6. J. Tobin et al., "Domain randomization for transferring deep neural networks from simulation to the real world," *IROS*, 2017. (E4)
7. S. P. Singh, T. Jaakkola, M. I. Jordan, "Learning without state-estimation in partially observable Markovian decision processes," *ICML*, 1994. (E3: stochastic memoryless policies)
8. S. Ross, G. Gordon, D. Bagnell, "A reduction of imitation learning and structured prediction to no-regret online learning," *AISTATS*, 2011. (E3: imitation then RL)
9. R. S. Sutton, D. Precup, S. Singh, "Between MDPs and semi-MDPs," *Artificial Intelligence*, 1999. (options)
10. A. Y. Ng, D. Harada, S. Russell, "Policy invariance under reward transformations," *ICML*, 1999. (shaping)
11. Y. Gal, Z. Ghahramani, "Dropout as a Bayesian approximation," *ICML*, 2016. (MC-dropout)
12. Y. Liu et al., "DeepCrack: A deep hierarchical feature learning architecture for crack segmentation," *Neurocomputing*, 2019. (dataset)
13. A. Raffin et al., "Stable-Baselines3," *JMLR*, 2021; M. Towers et al., "Gymnasium," arXiv:2407.17032, 2024.

AI tools (Claude, Anthropic) were used for planning, code development and drafting this document. All design
decisions, experiments and results must be reviewed and verified by the team before submission.

License: MIT (code). DeepCrack data (downloaded by notebook 04 from https://github.com/yhlleo/DeepCrack): non-commercial research and educational use only.
