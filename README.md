# Uncertainty-Aware Active Vision for UAV-Based Infrastructure Inspection Using Deep RL

**Team 08** - Yeseswini (Agent A), Leekhith (Agent B + integration), Mukhesh (Agent C + detector) - course 22AIE401

Journal title: *Real-Image-in-the-Loop Benchmark for UAV Active-Vision Inspection in 2D and Lightweight 3D*

A drone has to inspect a concrete bridge for cracks. A crack detector (a U-Net with MC-dropout, trained on real
DeepCrack images) is confident about close, sharp, head-on views and unsure about far, blurry or oblique ones.
Deep reinforcement learning decides **where to fly, where to point the camera and when to take a close-up**, so the
detector becomes confident about the whole structure with as little battery as possible, and the UAV still gets
home safely.

<p align="center">
  <img src="journal_outputs/journal_demo/3d_girder_bridge_nbv_vs_dqfd.gif" width="720" alt="3D girder bridge: NBV planner vs DQfD agent">
</p>

---

## Contents
1. [Repository layout](#1-repository-layout)
2. [Inputs: real images in the loop](#2-inputs-real-images-in-the-loop)
3. [Architecture](#3-architecture)
4. [The three agents (state, action, reward)](#4-the-three-agents)
5. [Project phases](#5-project-phases)
6. [Evaluation metrics and statistics](#6-evaluation-metrics-and-statistics)
7. [Results: Part I and end-sem](#7-results-part-i-and-end-sem)
8. [Results: journal benchmark (3 seeds)](#8-results-journal-benchmark)
9. [Key findings](#9-key-findings)
10. [Figures and demos](#10-figures-and-demos)
11. [How to run](#11-how-to-run)
12. [References](#12-references)

---

## 1. Repository layout

| Folder | What is in it |
|---|---|
| [`files_coding/`](files_coding/) | **Part I (mini project).** Shared Gymnasium env (`uav_inspection/`), Agent A DQN, Agent B PPO, Agent C A2C, detector-cache builder, baselines, live demo app (`Live_Demo/`), multi-seed evaluation (`Evaluation_Metrics/`), slides and posters (`reports/`) |
| [`Team08_EndSem_Extension/`](Team08_EndSem_Extension/) | **End-sem extension E1-E5.** `endsem/` (Double + Dueling DQN, DQfD, wind model, quality-aware supervisor), training scripts, notebooks `00`-`04` |
| [`endsem_outputs/`](endsem_outputs/) | End-sem trained models, evaluation CSVs, plots (`plots/`), demo GIFs (`demo/`), integration results (`full_endsem/`) |
| [`Team08_Journal_Extension/`](Team08_Journal_Extension/) | **Journal extension.** `journal/` (3D env `env3d.py`, algorithm registry, planners, flat agent, `train.py`, `stats.py`, `plots.py`), notebooks `J00`-`J04`, single-seed reference runs (`journal_runs_reference/`) |
| [`journal_outputs/`](journal_outputs/) | Journal benchmark: 98 runs (3 seeds per algorithm, plus baselines), tables (`journal_tables/`, CSV + LaTeX + `leaderboard.md`), figures F1-F5, 3D demo GIFs |
| [`DeepCrack/`](DeepCrack/) | DeepCrack crack-segmentation dataset (train / test images + masks) |

Notebooks by owner:

| Owner | End-sem | Journal |
|---|---|---|
| Setup | `00_START_HERE_Setup_and_Checks.ipynb` | `J00_START_HERE_Journal_Setup.ipynb` |
| Yeseswini (A) | `01_EndSem_AgentA_Yeseswini.ipynb` | `J01_Journal_AgentA_Yeseswini.ipynb` |
| Leekhith (B) | `02_EndSem_AgentB_Integration_Leekhith.ipynb` | `J02_Journal_AgentB_Leekhith.ipynb`, `J04_Journal_Results_and_Demo.ipynb` |
| Mukhesh (C) | `03_EndSem_AgentC_Mukhesh.ipynb` | `J03_Journal_AgentC_Flat_Mukhesh.ipynb` |

---

## 2. Inputs: real images in the loop

| Input | Description |
|---|---|
| **DeepCrack** (Liu et al., 2019) | Real concrete-crack photos with pixel-level masks |
| **U-Net + MC-dropout detector** | Trained on the DeepCrack TRAIN split only; 10 stochastic forward passes per image |
| **Detector cache** `detector_cache.npz` | 3,000 real 64x64 patches from the TEST split (1,200 cracked, 1,800 clean). For each patch and each view quality q = 0..4 (4 / 8 / 16 / 32 / 64 px): uncertainty `u`, detection `pdef`, segmentation `iou` |
| **Structures** | 2D: 8 x 16 grid (128 cells). 3D: bridges made of boxes, cut into 1 x 1 patches (`girder_bridge` = 276 patches); unseen test structures `high_bridge`, `long_bridge`, `pier_wall`, `wide_deck` |
| **Defects** | 20 % of cells / patches cracked, re-drawn every episode (seeded) |

Every cell or patch in the simulator is bound to one real image patch. When the UAV views it at quality q, the env
looks up the detector output for **that image at that resolution**.

**Detector quality per view level** (`files_coding/For_Mukhesh/detector_report.json`):

| q | Resolution | Crack detection | False positives | IoU on cracks |
|---|---|---|---|---|
| 0 | 4 px | 40 % | 0.9 % | 0.19 |
| 1 | 8 px | 82 % | 2.4 % | 0.50 |
| 2 | 16 px | 93 % | 4.8 % | 0.64 |
| 3 | 32 px | 97 % | 7.3 % | 0.70 |
| 4 | 64 px (close-up only) | 98 % | 12.5 % | 0.72 |

- **Uncertainty** = mean per-pixel predictive entropy of the MC-dropout mean, rank-normalised to [0, 1] and made
  non-increasing in q (best-view fusion). Entropy is used instead of dropout std because blurred views make the
  network falsely confident: the std stays low but the entropy rises.
- **Success threshold:** mean uncertainty <= **0.282** (real detector), 0.32 for the analytic detector used in Part I.

---

## 3. Architecture

**(a) Data pipeline**
```
 DeepCrack TRAIN images + masks            DeepCrack TEST images + masks
            |                                          |
            v                                          v
  +---------------------+                cut into 64x64 patches, downsample to
  | U-Net (segmentation)|                4/8/16/32/64 px  (= view quality q0..q4)
  | trained with dropout|                              |
  +---------------------+                              v
            |                         +-----------------------------------------+
            +-----------------------> | MC-dropout: 10 passes per patch per q   |
                                      | -> u (uncertainty), pdef, iou           |
                                      +-----------------------------------------+
                                                       |
                                                       v
                                       detector_cache.npz  (3000 patches x 5 q)
                                                       |
                                                       v
           +----------------------------------------------------------------------+
           |  RL ENVIRONMENT (Gymnasium)                                            |
           |  2D: InspectionEnv / InspectionEnvX      3D: Inspection3DEnv           |
           +----------------------------------------------------------------------+
```

**(b) Hierarchical RL with options** (Sutton, Precup & Singh, 1999)
```
                     +--------------------------------------------------+
                     |  AGENT C - Mission Supervisor (Mukhesh)            |
                     |  obs: battery, coverage, mean u, defects found,    |
                     |       distance home, time, nearby max/mean u       |
                     |  action = OPTION: 0 Explore | 1 Refine | 2 Return  |
                     +--------------------------------------------------+
                         |                     |                    |
              0 Explore  |          1 Refine   |           2 Return |
          (5 primitive    |    (<= 10 continuous|      (fly home,     |
           steps)         v     steps)          v       mission ends)  v
     +------------------------------+  +--------------------------------+   BASE
     | AGENT A - Navigator          |  | AGENT B - View Refiner          |
     | (Yeseswini)                  |  | (Leekhith)                      |
     | 2D: N,S,E,W, climb, descend  |  | continuous: distance, angle,     |
     | 3D: 6 moves + 6 camera dirs  |  | lateral offset; goal: q = 4 view |
     +------------------------------+  +--------------------------------+
                    \                               /
                     v                             v
            +------------------------------------------------+
            | Camera view -> detector cache -> per-cell best  |
            | view quality -> uncertainty, detections, IoU    |
            +------------------------------------------------+
```
Agent C works on a semi-MDP: each option lasts several low-level steps. In the journal, a single **flat agent**
(primitive moves + close-up + return home, no hierarchy) is the comparison system.

**(c) Journal training / evaluation pipeline**
```
registry.py (algorithm zoo) -> train.py (one algo, one agent, one seed) -> episodes.csv + summary.json
baselines (NBV, CPP, raster, scripted, rule) -> eval_baselines.py --------+
                                                                         v
                       stats.py (95 % CI, Mann-Whitney U, Holm, IQM, LaTeX) -> plots.py (F1-F5), demo3d.py (GIFs)
```

---

## 4. The three agents

### Agent A - Navigator (Yeseswini)
Cover the structure so that coverage >= 95 % and mean uncertainty <= threshold, using as little battery as possible.

| | 2D | 3D (journal) |
|---|---|---|
| **State** | 118-D egocentric: 7x7 visited + 7x7 uncertainty + 2x4 block coverage + 2x4 block uncertainty + row, col, altitude, battery | 36-D: expected gain per camera direction (6), best gain at neighbours (6), neighbour valid (6), position (3), camera direction (6), vector to remaining work (3), tail (6) |
| **Action** | Discrete(6): N, S, E, W, climb, descend. Altitude sets footprint / quality: high 5x5 (q0 real), mid 3x3 (q1), low 1x1 (q3) | Discrete(12): 6 moves + 6 camera axes. Visibility: FOV 50 deg half-angle, facing, range 3.6, ray-cast occlusion |
| **Reward** | `0.2 x uncertainty removed - 0.01 - 0.05 x revisit - 1 x invalid`; success `+10 + 20 x battery left` | same, costs scaled by patch count |

- gamma 0.995 (long missions). The egocentric observation is size-independent, which is what makes zero-shot
  transfer to new bridge sizes (E5) possible.
- **Algorithms:** DQN (Part I) -> Double + Dueling DQN (E1) -> **DQfD** (E2: demonstrations + large-margin loss
  `J_E = max_a[Q(s,a) + l(a_E,a)] - Q(s,a_E)`, margin 0.8) -> journal zoo: DQN, DDQN, QR-DQN, PPO, Recurrent PPO, DQfD.
- **Baselines:** raster (lawn-mower) at low / mid altitude, NBV (greedy next-best-view information gain), CPP (3D
  coverage path planner).
- **Hyper-parameters (journal):** MLP [256, 256], lr 5e-4, buffer 100k, batch 128, target update 1,000, epsilon
  1.0 -> 0.05 over the first 10 %, 150k steps, 3 seeds. DQfD: 60 teacher missions, 20k pre-training steps.

### Agent B - View Refiner (Leekhith)
When Agent C chooses Refine, make small continuous pose corrections to capture the best view (q = 4), in wind.

| | 2D | 3D (journal) |
|---|---|---|
| **State** | d, theta, lateral, target u, battery, steps left (+ 3 drift values with wind) = 6 / 9-D | stand-off, 2 tangential offsets, target u, battery, time, 3 drift = 9-D |
| **Action** | Box(3): change of (distance, angle, lateral), 0.2 x action per step | Box(3): change of stand-off and 2 offsets, <= 0.2 per axis |
| **Quality** | `s = 1 - 0.6 d - 0.4 abs(theta) - 0.3 abs(lat)`, `q = round(4 s)` | `s = 1 - 0.35 (dist - 0.25) - 0.5 (1 - cos incidence)`, occlusion checked |
| **Reward** | `du - 0.01 x abs(action) + 0.5 x (0.99 s' - s)`; +5 at q = 4, -2 on timeout (30 steps) | same, -0.5 for a move into the structure; unclipped shaping potential |

- **Wind model (E4, journal):** per-episode drift up to 0.2 / step, Ornstein-Uhlenbeck gusts, 15 % actuation noise,
  **motion blur** (`captured s = s - K x net motion`, K = 1.0 in 2D, 0.5 in 3D), drift sensor in the observation.
- **Algorithms:** PPO (Part I, E4, journal), SAC, TD3, DDPG, TQC, TRPO. Wind curriculum: calm for the first 30 %,
  full wind by 70 %. Domain randomisation over wind strength.
- **Baselines:** scripted approach (straight to the ideal pose), wind-aware scripted (hand-tuned drift compensation).

### Agent C - Mission Supervisor (Mukhesh)
Decide what to do next: Explore (5 Agent A steps), Refine (Agent B close-up on the most uncertain cell in the 5x5
neighbourhood, up to 10 steps) or Return (fly home, mission ends).

| | |
|---|---|
| **State** | battery, coverage, mean u, defects-found fraction, distance home, time fraction (+ max / mean u nearby) = 6 / 8-D |
| **Action** | Discrete(3) options (semi-MDP) |
| **Reward** | `2 x new defects - 0.5 x energy` (Part I); end-sem / journal adds `+1.5 x IoU gain - 0.5 x new FP + 5 x mIoU on safe return`; -10 if the battery empties or (journal) the decision limit is hit |

- **Algorithms:** A2C (Part I) -> **BC + PPO** with stochastic execution (E3) -> journal: A2C, PPO, DQN, QR-DQN, BC + PPO.
- **Baseline:** RulePlus (Explore, Explore, Refine, ...; Return at coverage >= 95 % and u <= 0.282, or battery < 15 %).
- **Flat agent (journal):** observation A + C (126-D in 2D, 44-D in 3D), actions = primitive moves + close-up +
  return (8 in 2D, 14 in 3D), same quality reward minus 0.01 per step. Its close-up is a scripted refiner with
  privileged geometry, which favours the flat agent.

---

## 5. Project phases

| Phase | World | Work | Outcome |
|---|---|---|---|
| **Part I (mini project)** | 2D 8 x 16, analytic + real detector | Shared env; A = DQN, B = PPO, C = A2C; baselines; detector cache; exploration studies (epsilon, entropy, clip) | Hierarchy works; real images are hard for A (25 %); C never chose Refine |
| **End-sem E1-E5** | 2D, parametrised `InspectionEnvX` | E1 Double + Dueling DQN; E2 DQfD for real images; E3 quality-aware supervisor (BC + PPO); E4 wind-robust refiner; E5 unseen bridge sizes | Every Part I weakness fixed; end-sem hierarchy beats Part I on mIoU (0.619 vs 0.528) |
| **Journal** | 2D **and** lightweight 3D, real detector everywhere | RL algorithm zoo across A / B / C, NBV and CPP planners, flat agent, wind, unseen 3D structures, 3-seed statistics | A benchmark of where RL helps (close-up, mission) and where planners still win (navigation) |

---

## 6. Evaluation metrics and statistics

| Metric | Definition |
|---|---|
| **Success** | A: coverage >= 95 % and mean u <= 0.282. B: q = 4 within 30 steps. C / flat: mission ended by Return with battery > 0 (**safe return**) |
| **Coverage** | fraction of cells / patches seen at least once |
| **Mean uncertainty** | average detector uncertainty over all cells (unseen = 1.0) |
| **Defects found** | cracked cells detected at the best view so far (out of 26 in 2D, 55 on `girder_bridge`) |
| **False positives (FP)** | clean cells marked as cracked |
| **mIoU** | mean IoU of predicted crack masks over all cracked cells (0 if never seen) |
| **Steps / energy** | primitive actions (A, B) or decisions (C); energy = 1 - battery left |
| **Refine share** | fraction of supervisor decisions that are Refine |
| **Robustness / generalisation** | success vs wind 0 / 0.5 / 1.0; success on unseen structures |

**Statistics (journal):** test seeds 10,000+ (never used in training). A and C: 20 test missions, B: 100 test
targets. Mean +- 95 % CI (t-interval over 3 training seeds; bootstrap over test episodes for single-seed baselines),
IQM, and Mann-Whitney U vs the best baseline with Holm correction. Part I: 100 held-out bridges (seeds 2000-2099).

---

## 7. Results: Part I and end-sem

### Part I highlights
- **Agent A (DQN, analytic detector):** 100 % success, 88.3 steps, energy 0.50 vs dense raster 123 steps.
  **Real images: only 25 % after 500k steps** (exploration trap).
- **Agent B (PPO, calm air):** 100 % success in 3.66 steps, the same as the scripted approach (task too easy).
- **Agent C (A2C):** 100 % safe return, 21.06 defects / 26, mIoU 0.50, **Refine chosen 0 %**.

**Exploration studies (100 held-out bridges):**

| A: epsilon decay fraction | Return | Success | Steps | Energy |
|---|---|---|---|---|
| **0.1** | **36.8** | 97 % | **78.5** | **0.42** |
| 0.3 (Part I default) | 34.6 | 99 % | 92.5 | 0.52 |
| 0.6 | 30.9 | 90 % | 111.2 | 0.59 |

| C: entropy coefficient | Return | Safe return | Decisions | Defects | mIoU |
|---|---|---|---|---|---|
| 0.0 | 40.1 | 100 % | 13.2 | 21.06 | 0.50 |
| **0.01** | **40.5** | 100 % | 17.7 | **21.30** | **0.52** |
| 0.05 | 40.4 | 100 % | 16.7 | 21.24 | 0.51 |

B: entropy 0 / 0.01 / 0.05 and clip 0.1 / 0.2 / 0.3 all gave 100 % success in ~3.6 steps, which is why wind and
motion blur were added in the end-sem.

### E1 - Double + Dueling DQN (analytic detector)

| Policy | Return | Success | Steps | Energy |
|---|---|---|---|---|
| vanilla DQN (eps 10 %) | 36.00 | 100 % | 86.3 | 0.457 |
| **Double + Dueling DQN** | **37.92** | 100 % | **73.2** | **0.390** |
| dense raster | 35.43 | 100 % | 123.0 | 0.625 |

Late-training std of evaluation return: 10.0 -> 1.7.

### E2 - Agent A on real images

| Attempt | Success |
|---|---|
| Part I DQN, 500k steps | 25 % |
| E2a threshold curriculum | 0 % |
| E2b bridge-size curriculum | 0 % |
| E2c demonstrations, TD loss only | 0 % (Q over-estimated by +14.5) |
| **E2d DQfD (demos + margin loss)** | **100 %** (equal to the raster teacher) |

### E3 - quality-aware supervisor (`endsem_outputs/agentC_final/agentC_vs_baselines.csv`, 40 bridges)

| Supervisor | Return | Safe return | Defects / 26 | FP | mIoU | Energy |
|---|---|---|---|---|---|---|
| **PPO quality-aware, closed loop [stochastic]** | **69.35** | **100 %** | **23.45** | 1.65 | **0.614** | 0.870 |
| PPO quality-aware, closed loop [argmax] | 68.45 | 100 % | 23.25 | 1.53 | 0.601 | 0.834 |
| A2C Part I (+ learned A) | 68.45 | 100 % | 23.25 | 1.53 | 0.600 | 0.810 |
| A2C Part I (scripted sub-agents) | 64.92 | 100 % | 22.25 | 1.78 | 0.560 | 0.474 |
| RuleSupervisor | 64.52 | 97.5 % | 22.30 | 1.85 | 0.565 | 0.926 |

Fixes: Refine targets the most uncertain cell nearby, quality reward, two new observations, BC + PPO and stochastic
execution (Refine 0 % -> ~23 % in calm air).

### E4 - wind robustness of Agent B (`endsem_outputs/agentB_wind/robustness_sweep.csv`, 200 targets per level)

| Policy | wind 0 | 0.25 | 0.5 | 0.75 | 1.0 |
|---|---|---|---|---|---|
| PPO Part I (no wind training) | 100 % | **1 %** | 26 % | 37 % | 24.5 % |
| scripted approach | 100 % | 100 % | 100 % | 92.5 % | 42.5 % |
| wind-aware scripted (hand-tuned) | 100 % | 100 % | 100 % | 99.5 % | 84.5 % |
| **PPO wind-robust (E4)** | **100 %** | **100 %** | **100 %** | **100 %** | **82.5 %** |

The Part I PPO learned a full-speed approach, which blurs every capture once motion blur exists. The E4 PPO
learned, from reward alone, to slow down and hold against the drift.

### E5 - zero-shot generalisation of Agent A (`endsem_outputs/generalisation/generalisation.csv`)
Trained on 8 x 16 at 20 % defects only. 85-100 % success up to 2.25x the trained area at 10-20 % defects, with
20-60 % fewer steps than the dense raster (e.g. 8 x 16 at 10 %: 50 steps vs 123). It breaks down on bridges that are
both large and dense (30 % defects).

### Integration (`endsem_outputs/full_endsem/full_endsem_summary.csv`, 20 bridges, calm / wind 0.75)

| Configuration | Safe return | Defects / 26 | FP | mIoU | Refine |
|---|---|---|---|---|---|
| Part I hierarchy (C1 + A1 + B1) | 100 / 100 % | 21.50 / 21.50 | 2.15 / 2.15 | 0.528 / 0.528 | 0 / 0 % |
| **End-sem hierarchy (C2 + A2 + B2)** | **100 / 100 %** | **23.40 / 23.60** | **1.55 / 1.20** | **0.619 / 0.609** | 12 / 11 % |
| ablation: end-sem but Part I C | 100 / 100 % | 22.15 / 22.15 | 1.70 / 1.70 | 0.561 / 0.561 | 0 / 0 % |
| ablation: end-sem but Part I B | 100 / **95 %** | 23.35 / 23.15 | 1.40 / 1.40 | 0.611 / 0.591 | 12 / 11 % |
| ablation: end-sem but Part I A | 100 / **95 %** | 23.20 / 23.40 | 2.15 / 1.90 | 0.617 / 0.605 | 11 / 9 % |
| all scripted (rule + raster + approach) | 100 / 100 % | 21.85 / 21.35 | 1.90 / 1.90 | 0.559 / 0.520 | 31 / 31 % |

In wind, swapping any end-sem component back to its Part I version costs safety or quality: every component matters.

---

## 8. Results: journal benchmark

All numbers below are from [`journal_outputs/journal_tables/leaderboard.md`](journal_outputs/journal_tables/leaderboard.md):
real-image detector, held-out test seeds, **mean +- 95 % CI over 3 training seeds** (baselines: bootstrap over test
episodes). `p` = Mann-Whitney U vs the best baseline, Holm-corrected. Per-table CSV and LaTeX versions are in
[`journal_outputs/journal_tables/`](journal_outputs/journal_tables/).

### Agent A - navigation

**2D (8 x 16, 20 test missions)**

| Policy | Success | Steps | Energy | Defects / 26 | mIoU |
|---|---|---|---|---|---|
| **DQfD (raster demos)** | **1.000 +- 0.000** | 125.1 +- 2.9 | 0.635 | 24.45 | 0.678 |
| Double DQN | 0.033 +- 0.143 | 165.3 | 0.989 | 20.65 | 0.507 |
| QR-DQN | 0.017 +- 0.072 | 176.4 | 0.993 | 18.28 | 0.429 |
| DQN | 0.000 | 168.9 | 1.001 | 19.62 | 0.473 |
| PPO | 0.000 | 151.2 | 1.002 | 19.25 | 0.459 |
| raster low (baseline) | 1.000 | 123.8 | 0.629 | 24.45 | 0.678 |
| NBV planner (baseline) | 1.000 | 117.8 | 0.599 | 22.95 | 0.577 |
| raster mid (baseline) | 0.000 | 199.0 | 1.000 | 21.80 | 0.518 |

**3D (`girder_bridge`, 276 patches, 20 test missions)**

| Policy | Success | Steps | Energy | Defects / 55 | mIoU |
|---|---|---|---|---|---|
| **DQfD (NBV demos)** | **1.000 +- 0.000** | 235.0 | 0.356 | 47.10 | 0.574 |
| Double DQN | 0.050 +- 0.124 | 425.0 | 0.749 | 41.73 | 0.496 |
| DQN | 0.017 | 427.1 | 0.614 | 39.48 | 0.463 |
| QR-DQN | 0.017 | 429.8 | 0.683 | 36.83 | 0.430 |
| PPO | 0.000 | 431.0 | 0.720 | 39.43 | 0.471 |
| NBV planner (baseline) | 1.000 | 235.0 | 0.356 | 47.10 | 0.574 |
| CPP planner (baseline) | 1.000 | 310.9 | 0.529 | 48.80 | 0.607 |

**3D generalisation to unseen structures (success)**

| Policy | train | high_bridge | long_bridge | pier_wall | wide_deck |
|---|---|---|---|---|---|
| NBV / CPP planners | 100 % | 100 % | 100 % | 100 % | 100 % |
| DQfD trained on one bridge (3 seeds) | 100 % | 0 % | 0 % | 0 % | 0 % |
| all from-scratch RL (DQN, DDQN, QR-DQN, PPO) | 0-5 % | 0 % | 0 % | 0 % | 0 % |
| DQfD trained on **random** bridges (single-seed reference run) | 85 % | 60 % | 100 % | 60 % | 80 % |

### Agent B - close-up under wind (success over 100 targets)

| Policy | 2D wind 0 | 2D 0.5 | 2D 1.0 | 3D wind 0 | 3D 0.5 | 3D 1.0 |
|---|---|---|---|---|---|---|
| **PPO** | 1.000 | **1.000** | **0.817 +- 0.014** | 0.950 | **0.940** | **0.680 +- 0.025** |
| TD3 | 1.000 | 0.780 | 0.370 | 0.947 | 0.743 | 0.350 |
| SAC | 1.000 | 0.717 | 0.260 | 0.963 | 0.590 | 0.290 |
| DDPG | 1.000 | 0.867 | 0.363 | 0.957 | 0.620 | 0.223 |
| scripted approach | 1.000 | 1.000 | 0.370 | 0.950 | 0.940 | 0.600 |
| wind-aware scripted | 1.000 | 1.000 | 0.830 | 0.950 | 0.940 | 0.700 |

PPO is also the fastest learned refiner in calm 2D air (3.7 steps vs 3.6 for the scripted approach). PPO is the
only algorithm that is stable across seeds; the off-policy methods have very wide CIs in wind. TQC (single-seed
reference run, 3D) failed within the 60k-step budget (0-1 %).

### Agent C - mission supervisor and the flat agent (20 test missions)

**2D**

| Policy | Return | Safe return | Defects / 26 | FP | mIoU | Energy | Refine |
|---|---|---|---|---|---|---|---|
| **BC + PPO** | **73.7 +- 5.6** | **1.000** | **24.75** | 7.10 | **0.686** | 0.805 | 4 % |
| PPO | 69.6 | 0.833 | 24.12 | 6.88 | 0.668 | 0.805 | 5 % |
| A2C | 64.4 | 0.383 | 24.42 | 7.02 | 0.678 | 0.893 | 2 % |
| DQN | 57.9 | 1.000 | 19.57 | 5.53 | 0.541 | 0.583 | 3 % |
| RulePlus (baseline) | 52.3 | 1.000 | 17.90 | 4.40 | 0.480 | 0.941 | 32 % |
| *flat agent, PPO* | 59.2 | 0.817 | 21.67 | 3.00 | 0.531 | 0.723 | - |
| *flat agent, BC + PPO* | 58.3 | 0.917 | 21.15 | 2.73 | 0.510 | 0.829 | - |

**3D (`girder_bridge`)**

| Policy | Return | Safe return | Defects / 55 | FP | mIoU | Energy | Refine |
|---|---|---|---|---|---|---|---|
| **BC + PPO** | **136.1 +- 30.0** | **0.983** | 46.17 | 10.22 | 0.569 | 0.832 | 9 % |
| A2C | 133.0 | 0.333 | 47.98 | 10.52 | 0.591 | 0.674 | 2 % |
| PPO | 111.2 | 0.317 | 40.67 | 8.73 | 0.499 | 0.743 | 5 % |
| DQN | 102.6 | 1.000 | 34.83 | 7.40 | 0.422 | 0.371 | 5 % |
| RulePlus (baseline) | 110.9 | 0.950 | 38.15 | 7.95 | 0.454 | 0.906 | 33 % |
| *flat agent, BC + PPO* | 121.3 | 0.850 | 43.50 | 8.97 | 0.517 | 0.886 | - |
| *flat agent, PPO* | 88.6 | 0.350 | 34.40 | 6.85 | 0.414 | 0.965 | - |

In the 3D hierarchy the sub-agents are the best trained runs: Agent A = DQfD, Agent B = TD3.

---

## 9. Key findings

| # | Finding |
|---|---|
| **F1** | From-scratch RL fails at real-image navigation (0-5 % success in 2D and 3D for DQN, DDQN, QR-DQN, PPO). Success needs a low view of almost every cell, and random exploration never produces that long sweep: an **exploration trap**. |
| **F2** | Demonstrations solve it: DQfD reaches 100 % in 2D and 3D. It reproduces its teacher; it does not beat it. Without the margin loss, Q-values of untried actions are over-estimated (+14.5) and success is 0 %. |
| **F3** | The teacher must be explainable from the agent's own observation: NBV demos (which use the global map) give only 20 % in 2D, raster demos give 100 %. |
| **F4** | Imitation overfits one structure (0 % on every unseen 3D structure); domain randomisation over random bridges recovers most of it (60-100 %). |
| **F5** | RL close-up control matches hand-designed controllers in calm air and beats the plain scripted controller in strong wind (PPO 0.82 vs 0.37 in 2D, 0.68 vs 0.60 in 3D), close to the hand-tuned wind-aware controller. PPO is the most robust; DDPG and TQC fail in 3D wind. |
| **F6** | Learned supervisors beat the rule (2D mIoU 0.686 vs 0.480; 3D 46.2 vs 38.2 defects). Only **BC + PPO** is both thorough and safe: A2C keeps inspecting and hits the time limit, DQN returns home too early. |
| **F7** | The **hierarchy beats the flat agent** in both worlds (2D: 24.75 vs 21.67 defects, mIoU 0.686 vs 0.531; 3D: 46.2 vs 43.5 defects, safe return 98 % vs 85 %), even though the flat agent's close-up uses privileged geometry. |
| **F8** | On a known structure a good planner is still hard to beat for navigation (NBV equals DQfD in 3D; CPP finds slightly more defects). RL's advantage is at the close-up and mission levels. |

**Trade-off:** learned hierarchies take more close-ups, so they find more cracks with better masks but also report
more false positives (q4 has a 12.5 % FP rate) and use more battery.

---

## 10. Figures and demos

| File | Content |
|---|---|
| `journal_outputs/journal_figures/F1_*_bars.png` | Final-performance bars per world and agent |
| `journal_outputs/journal_figures/F2_*_curves.png` | Learning curves (mean +- CI over seeds) |
| `journal_outputs/journal_figures/F3_{2d,3d}_B_wind.png` | Agent B success vs wind strength |
| `journal_outputs/journal_figures/F4_3d_A_unseen.png` | Agent A on unseen 3D structures |
| `journal_outputs/journal_figures/F5_{2d,3d}_system.png` | Whole-system comparison (hierarchy vs flat vs rule) |
| `journal_outputs/journal_demo/*.gif` | 3D demos: NBV vs DQfD on `girder_bridge`, CPP vs DQfD on `long_bridge` |
| `endsem_outputs/plots/E1`-`E5`, `INT_full_endsem.png` | End-sem plots (over-estimation, DQfD curve, supervisor options, wind robustness, generalisation, integration) |
| `endsem_outputs/demo/*.gif` | Supervisor mission (E3), wind refinement (E4), generalisation (E5) |

<p align="center">
  <img src="journal_outputs/journal_figures/F3_3d_B_wind.png" width="420" alt="Agent B success vs wind, 3D">
  <img src="journal_outputs/journal_figures/F5_3d_system.png" width="420" alt="3D whole-system comparison">
</p>
<p align="center">
  <img src="journal_outputs/journal_figures/F4_3d_A_unseen.png" width="420" alt="Agent A on unseen 3D structures">
  <img src="endsem_outputs/plots/E4_wind_robustness.png" width="420" alt="End-sem wind robustness">
</p>

---

## 11. How to run

The notebooks are the intended entry points (they also run on Colab):

```bash
# Part I environment and agents
pip install -r files_coding/Live_Demo/requirements.txt

# End-sem extension
pip install -r Team08_EndSem_Extension/requirements.txt
#   then open Team08_EndSem_Extension/notebooks/00_START_HERE_Setup_and_Checks.ipynb

# Journal extension
pip install -r Team08_Journal_Extension/requirements_journal.txt
#   then open Team08_Journal_Extension/notebooks/J00_START_HERE_Journal_Setup.ipynb
```

Journal command line (from `Team08_Journal_Extension/`):

```bash
# one (world, agent, algorithm, seed) run; presets: quick | day | paper
python journal/scripts/train.py --world 3d --agent A --algo dqfd --seed 0 --preset day --runs journal_runs
#   extras: --demo nbv|raster|cpp (DQfD teacher), --random_structures (3D generalisation), --wind 1.0 (Agent B)

python journal/scripts/benchmark.py --preset day --parallel 2 --runs journal_runs   # whole zoo, resume-safe
python journal/scripts/eval_baselines.py --runs journal_runs                        # NBV, CPP, raster, scripted, RulePlus
python journal/scripts/stats.py --runs journal_runs --out journal_tables            # CI, Mann-Whitney + Holm, LaTeX, leaderboard.md
python journal/scripts/plots.py --runs journal_runs --out journal_figures           # figures F1-F5
python -m journal.demo3d --left cpp --right nbv --structure girder_bridge            # 3D side-by-side GIF
```

See `Team08_Journal_Extension/README_JOURNAL.md`, `Team08_EndSem_Extension/README.md` and `files_coding/README.md`
for the exact flags and presets of each phase.

**Key source files**

| Agent | Files |
|---|---|
| Shared | `files_coding/uav_inspection/env/inspection_env.py`, `files_coding/uav_inspection/scripts/build_detector_cache.py`, `Team08_EndSem_Extension/endsem/env_ext.py`, `Team08_Journal_Extension/journal/env3d.py` |
| A | `endsem/ddqn.py` (Double + Dueling + DQfD margin loss), `endsem/scripts/train_a_endsem.py`, `endsem/scripts/eval_generalisation.py`, `journal/baselines.py` (NBV, CPP) |
| B | `endsem/scripts/train_b_wind.py`, `endsem/scripts/run_full_endsem.py`, `journal/baselines.py` (ApproachRefiner3D, WindAware3D) |
| C | `endsem/scripts/train_c_quality.py` (BC + PPO), `journal/baselines.py` (RulePlus, FlatEnv) |
| Journal | `journal/registry.py`, `journal/scripts/train.py`, `journal/scripts/stats.py`, `journal/scripts/plots.py` |

---

## 12. References

- Liu et al., *DeepCrack: A deep hierarchical feature learning architecture for crack segmentation*, Neurocomputing, 2019.
- Gal & Ghahramani, *Dropout as a Bayesian approximation*, ICML 2016.
- Mnih et al., *Human-level control through deep reinforcement learning*, Nature 2015 (DQN).
- van Hasselt et al., 2016 (Double DQN); Wang et al., 2016 (Dueling networks); Dabney et al., 2018 (QR-DQN).
- Hester et al., *Deep Q-learning from Demonstrations*, AAAI 2018 (DQfD).
- Schulman et al., 2015 (TRPO), 2017 (PPO); Mnih et al., 2016 (A2C).
- Haarnoja et al., 2018 (SAC); Fujimoto et al., 2018 (TD3); Lillicrap et al., 2016 (DDPG); Kuznetsov et al., 2020 (TQC).
- Sutton, Precup & Singh, *Between MDPs and semi-MDPs*, 1999 (options).
- Ng, Harada & Russell, *Policy invariance under reward transformations*, 1999 (potential-based shaping).
- Singh, Jaakkola & Jordan, 1994 (stochastic memoryless policies in POMDPs).
- Agarwal et al., *Deep RL at the edge of the statistical precipice*, NeurIPS 2021 (IQM).

## License
See [LICENSE](LICENSE).
