# Team 08 - Journal Extension
## Real-Image-in-the-Loop Benchmark for UAV Active-Vision Inspection in 2D and Lightweight 3D: A Multi-Algorithm, Multi-Level Study of Hierarchical Deep Reinforcement Learning

K. S. G. Yeseswini | N. Leekhith Sri Krishna | Mukhesh V - Amrita School of Computing, Bengaluru

This zip contains **only the journal work**. It is an overlay for the Part I GitHub repository plus the
end-sem zip (same folder paths); the notebooks assemble all three automatically in Colab.

> Part I: https://github.com/leekhithnunna/uav-active-vision-inspection | End-sem: `Team08_EndSem_Extension.zip` (README.md)

---

## Contents
1. [Literature check and the decision it led to](#1-literature-check-and-decision)
2. [Quick start (free Colab, one day)](#2-quick-start-free-colab-one-day)
3. [What is new for the journal](#3-what-is-new-for-the-journal)
4. [The lightweight 3D environment](#4-the-lightweight-3d-environment)
5. [Algorithm zoo and baselines](#5-algorithm-zoo-and-baselines)
6. [Experimental protocol](#6-experimental-protocol)
7. [Reference results (1 seed)](#7-reference-results-1-seed)
8. [Files in this zip](#8-files-in-this-zip)
9. [Live demo](#9-live-demo)
10. [Honest limitations and what reviewers will ask](#10-honest-limitations-and-what-reviewers-will-ask)
11. [References](#11-references)

---

## 1. Literature check and decision

**Checked:** our systematic literature review (`Team_08_RL_literature_survey.pdf`, 451 Scopus records -> 25 papers)
plus a targeted search for 3D / RL-based next-best-view inspection published since.

**Closest prior work (must be cited and differentiated):**

| Work | What it does | What it does not do |
|---|---|---|
| Tang & Jahanshahi, **UADS-DRL** (SHM 2025; Tang PhD thesis, Purdue 2024) | Uncertainty-aware active vision as a POMDP; viewpoint selection guided by segmentation uncertainty; photorealistic 3D metallic surface; >2x damage mIoU and >50 % less inspection time than dense raster. Thesis adds a Transformer policy with memory and a hierarchical action head | single learned agent family; no multi-algorithm comparison; no battery / safe-return mission level; no robustness or cross-structure generalisation study; not an open, CPU-runnable benchmark |
| Hierarchical RL viewpoint planning, *Drones* 9(5):352 (2025) | HRL viewpoint planning with scalable precision; >= 70 % fewer waypoints than coverage path planning and non-hierarchical RL | geometric coverage objective, no detector uncertainty, no real-image perception in the loop |
| Malczyk, Kulkarni, Alexis (2025) | Semantics-driven DRL inspection path planning with collision-free navigation, sim-to-real | semantic coverage, not defect-segmentation uncertainty; single policy |
| Dhami et al., **GATSBI** (2024) | Online GTSP planner for targeted bridge-surface inspection (non-RL) | no learning; planning-based baseline family |

**Decision.** "Uncertainty-driven viewpoint selection" and "hierarchical RL for viewpoints" are each already
published, so neither can be the paper's headline. The journal paper is positioned as a **benchmark and
empirical study**, and its contributions are the things the prior work lacks:

| # | Contribution | Where |
|---|---|---|
| C1 | An **open, CPU-fast benchmark** with **real-image (DeepCrack U-Net, MC-dropout) uncertainty in the loop**, in 2D and in a **lightweight 3D** world (ray-cast occlusion, 5 structures + a random-bridge generator), runnable on free Colab | `journal/env3d.py`, end-sem `InspectionEnvX` |
| C2 | A **multi-algorithm, multi-seed comparison at every decision level**: navigation (discrete), close-up control (continuous), mission supervision (options), with statistics (95 % CI, IQM, Holm-corrected tests) | `journal/registry.py`, `scripts/benchmark.py`, `scripts/stats.py` |
| C3 | **Strong non-learning baselines**: information-gain next-best-view (NBV) planner, coverage path planner (CPP), raster, rule supervisor | `journal/baselines.py` |
| C4 | **Hierarchy vs flat** (UADS-style single agent) on the identical objective | agents `C` vs `flat` |
| C5 | **Exploration-trap analysis**: from-scratch RL fails where demonstration-guided RL (DQfD, BC + PPO) succeeds, in 2D and 3D, and the demonstrator must be observable to the learner | section 7 |
| C6 | **Robustness** (wind, gusts, motion blur) and **zero-shot generalisation** to unseen 3D structures | agent `B` wind tests, `unseen:*` tests |

Report the work as **real-image-in-the-loop simulation**, never as real-world flight.

---

## 2. Quick start (free Colab, one day)

### 2.1 Shared Drive folder (once, owner = one team member)
1. In Google Drive create `RL_Project`, upload **both** zips into it (do not unzip):
   `Team08_EndSem_Extension.zip` and `Team08_Journal_Extension.zip`.
2. Share `RL_Project` with the other two members as **Editor**.
3. Each of the other two: open "Shared with me", right-click `RL_Project` -> **Organise -> Add shortcut** -> My Drive.
   Now `/content/drive/MyDrive/RL_Project` works for all three, and all runs land in ONE shared folder
   (`RL_Project/journal_outputs/journal_runs`), which is what lets J03 use the agents trained in J01 and J02.

### 2.2 Run order (open each notebook from `Team08_Journal_Extension/notebooks/journal/` with "Open with -> Colab")

| Step | Who | Notebook | Time (free Colab, preset `day`) |
|---|---|---|---|
| 1 | everyone | `J00_START_HERE_Journal_Setup` (tests + reference results) | 5 min |
| 2 | Yeseswini | `J01_Journal_AgentA_Yeseswini` (2D + 3D, 5 algorithms x 3 seeds) | ~1.5-2 h |
| 2 | Leekhith | `J02_Journal_AgentB_Leekhith` (2D + 3D, 4 algorithms x 3 seeds) + all baselines | ~1.5 h |
| 2 | Mukhesh | `J03_Journal_AgentC_Flat_Mukhesh` part C.1 (flat agent, can start immediately) | ~1 h |
| 3 | Mukhesh | `J03` parts C.2-C.4 (supervisor zoo; after J01 and J02 are finished) | ~1 h |
| 4 | Leekhith | `J04_Journal_Results_and_Demo` (statistics, LaTeX tables, figures, 3D demo, results zip) | 15 min |

- Each benchmark cell runs 2 trainings in parallel (Colab has 2 CPU cores) and is **resume-safe**: after a
  disconnect, run the setup cell and the same cell again - finished runs are skipped.
- `PRESET = "day"` in the setup cell = 3 seeds and the budgets in section 6. `"paper"` = 5 seeds and longer
  training (use it for the final submission when you have more time); `"quick"` = smoke test (minutes).
- Keep the Colab tab active (free Colab disconnects idle sessions after ~90 min).

---

## 3. What is new for the journal

| Area | End-sem | Journal |
|---|---|---|
| Worlds | 2D grid (analytic + real-image) | 2D grid **with real-image uncertainty as the default** + **lightweight 3D** (5 named structures + random bridges) |
| Agent A algorithms | DQN, Double-Dueling, DQfD | **+ QR-DQN, PPO, A2C, Recurrent PPO (LSTM), TRPO**; DQfD now learns from the **NBV planner** |
| Agent B algorithms | PPO (+ optional SAC) | **PPO, SAC, TD3, DDPG, TQC, TRPO**; 3D close-up with real geometry (normal stand-off, 2 tangential offsets, occlusion, collisions) |
| Agent C algorithms | A2C, PPO, BC + PPO | **A2C, PPO, DQN, QR-DQN, BC + PPO**; sub-agents picked automatically from the best trained A and B |
| Non-hierarchical baseline | - | **Flat single agent** (UADS-style) on the same objective |
| Non-learning baselines | raster, rule, scripted refiners | **+ information-gain NBV planner (2D + 3D), 3D coverage path planner, RulePlus supervisor** |
| Statistics | mean, single seed | **3-5 seeds, 95 % CI over seeds, IQM, Mann-Whitney U vs best baseline with Holm correction, LaTeX tables** |
| Generalisation | unseen 2D grid sizes | **unseen 3D structures** (long, high, wide-deck bridges, retaining wall) + random-bridge training |

---

## 4. The lightweight 3D environment

`journal/env3d.py` - same interface as the 2D environment (`navigate` / `refine` / `supervise` / `full`).

| Element | Model |
|---|---|
| Structure | set of axis-aligned boxes (deck, girders, piers, walls); every exposed face cut into 1 x 1 **surface patches** with outward normals; hidden faces (ground, box-box contact) removed |
| UAV | waypoint lattice (spacing 1) around the structure, 3 m margin; 12 actions: move +-x +-y +-z, point camera along one of 6 axes |
| Visibility | field of view 50 deg half-angle, max range 3.6, patch must face the camera, and the line of sight must not cross any box (**ray-casting, slab test**) |
| View quality | `s = 1 - 0.35 (d - 0.25) - 0.5 (1 - cos incidence)`; waypoint views `q = min(3, floor(4 s + 0.5))`; level 4 only via the continuous close-up (Agent B) |
| Perception | **real-image detector**: every patch is bound to a DeepCrack TEST image patch; uncertainty, detection and IoU at level q are the Part I U-Net + MC-dropout outputs at that resolution (`detector="analytic"` = toy reference) |
| Speed | all geometry precomputed per structure (0.1-0.6 s); ~1,400 env steps / s, ~400 training steps / s on one CPU core |
| Mission | battery (costs scale with the number of patches), success = coverage >= 95 % and mean uncertainty <= 0.282 (calibrated as in Part I) |
| Close-up (Agent B) | UAV position in the target patch's frame: stand-off along the normal (0.25-3.5) and two tangential offsets (+-2); action = change of all three, max 0.2 per step; the camera always looks at the target; occlusion and collisions checked every step; best view q4 needs a close, head-on, steady hover |
| Wind (Agent B) | per-episode drift (<= 0.2 / step), Ornstein-Uhlenbeck gusts, 15 % actuation noise, motion blur 0.5 x net motion per step, drift sensor (obs 9-D); same model as end-sem E4 |

| Structure | Patches | Waypoints | Role |
|---|---|---|---|
| girder_bridge | 276 | 1,652 | training |
| long_bridge (3 piers, 24 m) | 408 | 2,238 | unseen test |
| high_bridge (single wide pier, high deck) | 252 | 1,896 | unseen test |
| wide_deck (3 girders, 4 piers) | 352 | 1,768 | unseen test |
| pier_wall (retaining wall + abutment) | 210 | 1,530 | unseen test (different structure type) |
| random bridges | 150-400 | - | domain-randomised training (`--random_structures`) |

---

## 5. Algorithm zoo and baselines

| Level | Action type | RL algorithms (CORE set for the 1-day preset in **bold**) | Baselines |
|---|---|---|---|
| A navigation | discrete (6 in 2D, 12 in 3D) | **DQN, Double-Dueling DQN, QR-DQN, PPO, DQfD**, Recurrent PPO (LSTM), A2C, TRPO | raster (2D), CPP (3D), **NBV info-gain planner** |
| B close-up | continuous 3-D | **PPO, SAC, TD3, DDPG**, TQC, TRPO | scripted head-on approach, wind-aware scripted |
| C supervisor | options (Explore / Refine / Return) | **A2C, PPO, DQN, BC + PPO**, QR-DQN | RulePlus |
| flat (no hierarchy) | primitives + close-up + return | **PPO, BC + PPO**, DQN | - |

Run the full set with `--algos all` (more compute). Hyper-parameters: `journal/registry.py` (same for every seed and world).

---

## 6. Experimental protocol

- **Detector:** real-image (DeepCrack U-Net + MC-dropout, leakage-free TEST patches) for every main result.
- **Budgets (`day` / `paper`):** A and flat 150k / 300k steps; B on-policy 500k / 1M, off-policy 60k / 150k;
  C 30k / 100k decisions. **Seeds:** 3 / 5.
- **Agent B wind curriculum (every algorithm):** calm air (no wind, no motion blur) for the first 30 % of training,
  then the maximum wind rises linearly to 1.0 by 70 %. Training under full blur from the start never produces a
  success for stochastic policies (verified: PPO 0 %); with the curriculum PPO reaches ~90 %.
- **Reward shaping (Agent B, 3D):** the potential is the *unclipped* view-quality score. A potential clipped at
  0 is flat for far / oblique starts, which gives on-policy methods no signal (PPO collapsed to a constant
  action). Potential-based shaping keeps the optimal policy unchanged for any potential (Ng et al., 1999).
- **Model selection:** best checkpoint on validation episodes during training (EvalCallback).
- **Test:** separate seeds 10,000+ (A, C, flat: 20 missions; B: 100 targets) for every learned policy and baseline;
  B also at fixed wind 0 / 0.5 / 1.0; 3D A also on the 4 unseen structures.
- **Statistics (`stats.py`):** per-seed means -> mean and 95 % t-interval across seeds; IQM over all test episodes;
  Mann-Whitney U test of each RL algorithm vs the best baseline on the main metric, Holm-corrected per table.
  With only one seed (reference runs), the interval is a bootstrap over test episodes and is marked `ep`.

---

## 7. Reference results (1 seed)

All numbers: **one training seed** (seed 0, preset `day`), real-image detector, test seeds 10,000+, produced while
building this package (`journal_runs_reference/`; full tables with CIs in `_tables/leaderboard.md`, figures in
`_figures/`). Your 3-seed Colab runs replace them; expect differences of a few points.

### 7.1 Key findings (to be confirmed with 3-5 seeds)

| # | Finding | Evidence |
|---|---|---|
| F1 | **From-scratch RL does not solve real-image navigation** in 2D or 3D within the budget: DQN, Double-Dueling DQN, QR-DQN, PPO and Recurrent PPO reach 0-10 % mission success | tables 7.2, 7.3 |
| F2 | **Demonstrations solve it but do not improve on the demonstrator**: DQfD reaches 100 % with metrics identical to its teacher (raster in 2D, NBV planner in 3D) | tables 7.2, 7.3 |
| F3 | **The demonstrator must be explainable from the agent's observation**: in 2D, NBV demonstrations (which use the global map) give only 20 % vs 100 % for raster demonstrations | table 7.2 |
| F4 | **Imitation overfits the structure; domain randomisation fixes it**: DQfD trained on one bridge gets 0 % on all 4 unseen structures; trained on random bridges it gets 60-100 % | table 7.4, F4 |
| F5 | **RL close-up control matches hand-designed controllers and is robust to wind**: PPO / TD3 / SAC ~91 % in 3D; at full wind PPO 69 % (3D) and 81 % (2D) vs 60 % / 37 % for the scripted approach; DDPG and TQC fail in 3D | table 7.5, F3 |
| F6 | **Learned supervisors beat the rule** (2D mIoU 0.70 vs 0.55; 3D 48 vs 32 defects) and **only BC + PPO is both thorough and safe in 3D** (95 % safe return; A2C / PPO run out of time) | table 7.6 |
| F7 | **The hierarchy beats the flat single agent** in both worlds (2D: 25.3 vs 21.6 defects, mIoU 0.70 vs 0.52; 3D BC+PPO: 48.3 vs 45.6 defects, 95 % vs 55 % safe return) | table 7.6, F5 |
| F8 | **Strong planners remain hard to beat on known structures**: the NBV planner needs 25 % fewer steps than coverage planning in 3D and generalises perfectly; RL's advantage is at the close-up and mission levels | tables 7.3, 7.4 |

### 7.2 2D navigation (Agent A), real images, 20 test missions

| Policy | Success | Steps | Energy | Defects /26 | mIoU |
|---|---|---|---|---|---|
| DQN / Double-Dueling / QR-DQN / PPO | 0 / 0 / 10 / 0 % | 147-188 | 0.97-1.00 | 18.0-20.5 | 0.43-0.50 |
| DQfD, NBV demonstrations | 20 % | 185.8 | 0.95 | 21.1 | 0.52 |
| **DQfD, raster demonstrations** | **100 %** | 123.8 | 0.63 | 24.5 | 0.68 |
| raster (dense) | 100 % | 123.8 | 0.63 | 24.5 | 0.68 |
| NBV info-gain planner | 100 % | 117.8 | 0.60 | 23.0 | 0.58 |

### 7.3 3D navigation (Agent A), girder_bridge (276 patches), 20 test missions

| Policy | Success | Steps | Energy | Defects /55 | mIoU |
|---|---|---|---|---|---|
| DQN / Double-Dueling / QR-DQN / PPO / Recurrent PPO | 0 / 10 / 0 / 10 / 0 % | 418-431 | 0.57-0.78 | 37.2-43.9 | 0.44-0.53 |
| **DQfD (NBV demonstrations)** | **100 %** | 235.0 | 0.36 | 47.1 | 0.57 |
| NBV info-gain planner | 100 % | 235.0 | 0.36 | 47.1 | 0.57 |
| coverage path planner (CPP) | 100 % | 310.9 | 0.53 | 48.8 | 0.61 |

### 7.4 3D zero-shot generalisation (success on unseen structures, 5 missions each)

| Policy | train bridge | high_bridge | long_bridge | pier_wall | wide_deck |
|---|---|---|---|---|---|
| NBV / CPP planners | 100 % | 100 % | 100 % | 100 % | 100 % |
| every from-scratch RL navigator | 0-10 % | 0 % | 0 % | 0 % | 0 % |
| DQfD (one training bridge) | 100 % | 0 % | 0 % | 0 % | 0 % |
| **DQfD (random training bridges)** | 85 % | **60 %** | **100 %** | **60 %** | **80 %** |

### 7.5 Close-up control under wind (Agent B), success over 100 targets

| Policy | 3D wind 0 | 3D 0.5 | 3D 1.0 | 2D wind 0 | 2D 0.5 | 2D 1.0 |
|---|---|---|---|---|---|---|
| **PPO** | 95 % | 94 % | **69 %** | 100 % | 100 % | **81 %** |
| TD3 | 97 % | 94 % | 59 % | 100 % | 98 % | 45 % |
| SAC | 96 % | 91 % | 54 % | 100 % | 90 % | 29 % |
| DDPG | 94 % | 17 % | 3 % | 100 % | 81 % | 44 % |
| TQC (3D only, optional) | 0 % | 1 % | 0 % | - | - | - |
| scripted approach | 95 % | 94 % | 60 % | 100 % | 100 % | 37 % |
| wind-aware scripted (hand-tuned) | 95 % | 94 % | 70 % | 100 % | 100 % | 83 % |

### 7.6 Whole systems: hierarchy (supervisor C + A + B) vs flat agent vs rule, 20 missions

| World | System | Safe return | Defects | False pos. | mIoU | Energy |
|---|---|---|---|---|---|---|
| 2D | hierarchy, C = A2C | 100 % | 25.4 | 7.4 | 0.70 | 0.72 |
| 2D | hierarchy, C = BC + PPO | 100 % | 25.3 | 7.4 | 0.70 | 0.82 |
| 2D | flat agent, BC + PPO | 100 % | 21.6 | 2.9 | 0.52 | 0.63 |
| 2D | RulePlus supervisor | 100 % | 22.0 | 3.4 | 0.55 | 0.93 |
| 3D | hierarchy, C = **BC + PPO** | **95 %** | 48.3 | 11.0 | 0.60 | 0.84 |
| 3D | hierarchy, C = A2C | 0 % (time limit) | 49.6 | 11.6 | 0.61 | 0.86 |
| 3D | hierarchy, C = DQN | 100 % | 35.2 | 7.5 | 0.42 | 0.40 |
| 3D | flat agent, BC + PPO | 55 % | 45.6 | 9.7 | 0.55 | 0.87 |
| 3D | RulePlus supervisor | 100 % | 31.7 | 6.0 | 0.38 | 0.90 |

Sub-agents inside the 3D hierarchy (picked automatically): Agent A = DQfD, Agent B = TD3. The learned hierarchies
also produce more false positives (more close-up views of clean patches), a trade-off to discuss in the paper.

### 7.7 Design issues found while building the 3D benchmark (report them in the method section)

1. A view-quality potential clipped at 0 gives no shaping signal for far / oblique starts; PPO collapsed to a constant
   action. Fixed with the unclipped potential.
2. Motion blur that switches on with any wind made a wind curriculum ineffective; fixed with a calm phase (0-30 %)
   before the ramp.
3. A supervisor that never returns was not penalised at the mission time limit; fixed: time-out = failed mission (-10).
4. Training cost per run on one CPU core: 2-8 min (DQN family, PPO, A2C, TD3, DDPG, SAC), ~17 min (Recurrent PPO, TQC).


---

## 8. Files in this zip

```
Team08_Journal_Extension/
├── README_JOURNAL.md                  <- this file
├── requirements_journal.txt
├── journal/                           <- journal source code
│   ├── env3d.py                       lightweight 3D environment (structures, patches, ray-casting, real-image detector)
│   ├── baselines.py                   NBV planner (2D + 3D), CPP planner, scripted refiners, RulePlus, FlatEnv
│   ├── registry.py                    algorithm zoo + presets + Policy wrapper (incl. recurrent)
│   ├── worlds.py                      environment factory, sub-agent selection, per-episode evaluation
│   ├── demo3d.py                      3D side-by-side live demo (GIF + PNG)
│   ├── scripts/train.py               one (world, agent, algorithm, seed) run -> episodes.csv + summary.json
│   ├── scripts/benchmark.py           a whole block of the zoo, 2 runs in parallel, resume-safe
│   ├── scripts/eval_baselines.py      all non-learning baselines on the same test seeds
│   ├── scripts/stats.py               CI, IQM, significance, LaTeX tables, leaderboard.md
│   ├── scripts/plots.py               F1-F5 figures
│   └── tests/test_journal.py          23 tests (geometry, occlusion, every structure, every algorithm builds, ...)
├── notebooks/journal/                 J00-J04 Colab notebooks
├── journal_runs_reference/            reference runs (1 seed): models, per-episode CSVs, summaries, logs,
│                                      _tables (CSV + LaTeX + leaderboard.md), _figures, _demo
├── Live_Demo/                         demos 13 (3D side by side) and 14 (results dashboard) + updated menu
└── tools/build_journal_notebooks.py
```

---

## 9. Live demo

- Colab: `J04` section R.4 (planners vs the best trained 3D agent, on the training bridge and an unseen bridge).
- Laptop: `python Live_Demo/run_demo.py 13` (3D side by side; `--right <model.zip>:<algo>`, `--structure long_bridge`)
  and `python Live_Demo/run_demo.py 14` (leaderboard + figures).
- Direct: `python -m journal.demo3d --left cpp --right nbv --structure girder_bridge`.

---

## 10. Honest limitations and what reviewers will ask

- **Simulation only.** Real crack images and real 3D geometry, but no flight data, lighting, GPS error or
  real camera model. Phrase it as real-image-in-the-loop simulation.
- **3D is lightweight.** Axis-aligned boxes and axis-aligned camera directions; no curved surfaces, cables or
  free camera rotation. It is meant for fast, statistically sound comparisons, not photorealism.
- **Detector reuse.** The same DeepCrack patches appear on every structure (different random assignment);
  defect appearance does not change with the material of the structure.
- **Strong planners.** The NBV planner uses the known structure map. Where it beats RL, say so: the paper's
  message is *when* learning helps (robustness, close-up control, mission-level trade-offs) and *what it needs*
  (demonstrations), not that RL always wins.
- **Budget.** `day` (3 seeds) is enough for a first submission draft; use `paper` (5 seeds) before submitting.
- **Prior work.** UADS-DRL and the 2025 HRL viewpoint-planning paper must be cited and contrasted (section 1).

---

## 11. References

1. W. Tang, M. R. Jahanshahi, "Uncertainty-aware autonomous robotic inspection based on active vision and deep reinforcement learning," *Structural Health Monitoring 2025 (IWSHM)*, DEStech.
2. W. Tang, *Development of Vision-Based Autonomous Robotic Inspection for Structural Health Monitoring and Condition Assessment*, PhD thesis, Purdue University, 2024.
3. "Hierarchical reinforcement learning for viewpoint planning with scalable precision in UAV inspection," *Drones*, 9(5):352, 2025.
4. G. Malczyk, M. Kulkarni, K. Alexis, "Semantically-driven deep reinforcement learning for inspection path planning," arXiv:2505.14443, 2025.
5. H. Dhami et al., "GATSBI: An online GTSP-based algorithm for targeted surface bridge inspection and defect detection," arXiv:2406.16625, 2024.
6. V. Mnih et al., DQN, *Nature* 2015; H. van Hasselt et al., Double DQN, *AAAI* 2016; Z. Wang et al., Dueling, *ICML* 2016; W. Dabney et al., QR-DQN, *AAAI* 2018.
7. J. Schulman et al., PPO 2017 and TRPO 2015; V. Mnih et al., A2C, *ICML* 2016; T. Haarnoja et al., SAC, *ICML* 2018; S. Fujimoto et al., TD3, *ICML* 2018; T. Lillicrap et al., DDPG, *ICLR* 2016; A. Kuznetsov et al., TQC, *ICML* 2020.
8. T. Hester et al., "Deep Q-learning from demonstrations," *AAAI* 2018.
9. R. Agarwal et al., "Deep reinforcement learning at the edge of the statistical precipice," *NeurIPS* 2021 (IQM, robust aggregates).
10. Y. Gal, Z. Ghahramani, MC-dropout, *ICML* 2016; Y. Liu et al., DeepCrack, *Neurocomputing* 2019.
11. A. Raffin et al., Stable-Baselines3, *JMLR* 2021 (and sb3-contrib); M. Towers et al., Gymnasium, 2024.

AI tools (Claude, Anthropic) were used for planning, code development and drafting this document. All
experiments, numbers and claims must be reviewed and verified by the team before submission.
