"""Builds the end-sem Colab notebooks in notebooks/ (run: python tools/build_notebooks.py)."""
import os

import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB_DIR = os.path.join(ROOT, "notebooks")
os.makedirs(NB_DIR, exist_ok=True)

SETUP = r'''# ===== Step 0 - setup: run this cell first in EVERY new Colab session =====
# 1. Upload Team08_EndSem_Extension.zip to Google Drive, into  MyDrive/RL_Project/   (change DRIVE_DIR if you use another folder)
#    The zip holds ONLY the end-sem work. Part I (env, trained models, detector cache) is cloned from GitHub below.
# 2. Runtime -> Change runtime type -> CPU is enough (all agents are small MLPs)
import os, sys, glob, json
IN_COLAB = "google.colab" in sys.modules
QUICK = os.environ.get("UAV_QUICK", "0") == "1"          # tiny runs, used only to test the notebook itself
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    DRIVE_DIR = "/content/drive/MyDrive/RL_Project"         # <-- folder that holds the zip
    ZIP = f"{DRIVE_DIR}/Team08_EndSem_Extension.zip"
    PROJ = "/content/uav-active-vision-inspection"           # Part I repo + end-sem files on top
    if not os.path.exists(f"{PROJ}/endsem"):
        assert os.path.exists(ZIP), f"upload the zip to {ZIP} first"
        if not os.path.exists(PROJ):                           # Part I: code, trained models, detector cache
            !GIT_LFS_SKIP_SMUDGE=1 git clone -q --depth 1 https://github.com/leekhithnunna/uav-active-vision-inspection {PROJ}
        !rm -rf /tmp/endsem_zip && unzip -q -o "{ZIP}" -d /tmp/endsem_zip
        !cp -r /tmp/endsem_zip/Team08_EndSem_Extension/. {PROJ}/
    OUT = f"{DRIVE_DIR}/endsem_outputs"                      # everything you train is saved in Drive
    !pip -q install "stable-baselines3==2.9.0" "gymnasium==1.3.0" pyyaml rich
else:                                                          # local Jupyter: notebook lives in <project>/notebooks
    PROJ = os.path.abspath(os.path.join(os.getcwd(), "..")) if os.path.basename(os.getcwd()) == "notebooks" else os.getcwd()
    OUT = os.environ.get("UAV_OUT", os.path.join(PROJ, "endsem_outputs"))
os.makedirs(OUT, exist_ok=True)
os.chdir(PROJ)
sys.path.insert(0, PROJ)
os.environ["OMP_NUM_THREADS"] = "1"                            # small MLPs: 1 thread per process is fastest
import endsem                                                  # also puts uav_inspection/ on sys.path
from endsem.common import PART1, CACHE
REF = f"{PROJ}/endsem_runs"                                    # reference end-sem runs shipped in the zip

def pick(*paths):
    """First existing path: your own run in Drive first, then the shipped reference run."""
    for p in paths:
        if p and os.path.exists(p):
            return p
    return paths[-1]

def steps(full, quick=2000):
    return quick if QUICK else full

print("project :", PROJ)
print("outputs :", OUT)
print("QUICK   :", QUICK)'''

SHOW = r'''import pandas as pd
from IPython.display import Image, display
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
COLS = ["policy", "return_mean", "success_mean", "steps_mean", "defects_found_mean", "false_positives_mean", "miou_mean", "energy_used_mean"]
def table(path, cols=COLS):
    df = pd.read_csv(path)
    return df[[c for c in cols if c in df.columns]].round(3)
def show(path):
    if os.path.exists(path):
        display(Image(filename=path))
    else:
        print("not found:", path)'''


def nb(title, cells):
    n = nbf.v4.new_notebook()
    n.metadata.update({"colab": {"provenance": []}, "kernelspec": {"name": "python3", "display_name": "Python 3"},
                       "language_info": {"name": "python"}})
    n.cells = [nbf.v4.new_markdown_cell(title)]
    for kind, src in cells:
        n.cells.append(nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src))
    return n


def write(name, n):
    nbf.write(n, os.path.join(NB_DIR, name))
    print("wrote", name)


# =====================================================================================================  00
write("00_START_HERE_Setup_and_Checks.ipynb", nb(
    "# Team 08 - End-sem: setup, tests and Part I reproduction\n"
    "**Uncertainty-Aware Active Vision for UAV-Based Infrastructure Inspection Using Deep RL** - 22AIE401\n\n"
    "Run this notebook once to check that everything works. It needs no training (about 3 minutes on CPU).\n\n"
    "| Notebook | Owner | End-sem extension |\n|---|---|---|\n"
    "| `01_EndSem_AgentA_Yeseswini.ipynb` | Yeseswini | E1 Double/Dueling DQN, E2 real-image curriculum |\n"
    "| `02_EndSem_AgentB_Integration_Leekhith.ipynb` | Leekhith | E4 wind-robust PPO, E5 generalisation, integration |\n"
    "| `03_EndSem_AgentC_Mukhesh.ipynb` | Mukhesh | E3 closed-loop, quality-aware supervisor |\n"
    "| `04_Live_Demo_Colab.ipynb` | all | Part I demos 1-9 + end-sem demos 10-12 as GIFs |",
    [("code", SETUP),
     ("md", "## Step 1 - Unit tests\nPart I smoke test plus the end-sem tests. The most important end-sem test, "
            "`test_default_matches_part1`, proves that the extended environment `InspectionEnvX` with default settings "
            "is **step-for-step identical** to the Part I environment, on both detectors. So every Part I number stays valid."),
     ("code", "!cd uav_inspection && python scripts/test_env.py | tail -1\n!python -m pytest endsem/tests -q"),
     ("md", "## Step 2 - Reproduce the Part I headline numbers with the shipped models"),
     ("code", r'''from endsem.env_ext import InspectionEnvX
from endsem.baselines_ext import evaluate, summarize, policy_of, sb3_load
A, B, C = (sb3_load(PART1[k]) for k in ("A", "B", "C"))
def short(rows): s = summarize(rows); return {k: round(s[k][0], 3) for k in ("return", "success", "steps", "energy_used")}
print("Agent A DQN  :", short(evaluate(InspectionEnvX("navigate"), policy_of(A), 20)))
print("Agent B PPO  :", short(evaluate(InspectionEnvX("refine"), policy_of(B), 50)))
print("Full C+A+B   :", short(evaluate(InspectionEnvX("full", nav_policy=policy_of(A), refine_policy=policy_of(B)), policy_of(C), 20)))
print("expected     : A 35.06 / 88.3 steps, B 5.67 / 3.66 steps, full 40.94")'''),
     ("md", "## Step 3 - Reference end-sem results shipped in the zip (`endsem_runs/`)\n"
            "These came from the reference runs made while building this package. Your own runs in the next "
            "notebooks go to `OUT` in Drive and should land close to them."),
     ("code", SHOW + "\n" + r'''for f in sorted(glob.glob(f"{REF}/*/agent*_vs_baselines.csv")):
    print("\n#", os.path.relpath(f, REF)); display(table(f))
f = f"{REF}/agentB_wind/robustness_sweep.csv"
if os.path.exists(f): print("\n# agentB_wind/robustness_sweep.csv"); display(pd.read_csv(f).pivot(index="policy", columns="wind", values="success").round(3))'''),
     ("code", r'''for p in sorted(glob.glob(f"{REF}/plots/*.png")):
    print(os.path.basename(p)); show(p)'''),
     ]))

# =====================================================================================================  01
write("01_EndSem_AgentA_Yeseswini.ipynb", nb(
    "# End-sem - Agent A (Yeseswini): E1 Double/Dueling DQN + E2 real images via DQfD\n"
    "Part I left two open problems for Agent A:\n"
    "1. **Evaluation instability.** Vanilla DQN's evaluation return oscillated late in training (36.2 -> 14.0 -> 30.4), "
    "so the best checkpoint had to be kept.\n"
    "2. **Real images.** On DeepCrack uncertainty it reached only **25 % success** after 500k steps, while the dense raster reached 100 %.\n\n"
    "Training time on Colab CPU: about 7 min per 200k-step run.",
    [("code", SETUP),
     ("md", "## E1 - Vanilla DQN vs Double + Dueling DQN (same seed, same 10 % epsilon decay)\n"
            "* **Double DQN:** the online network *chooses* the next action and the target network *evaluates* it, "
            "which removes the max-operator over-estimation bias.\n"
            "* **Dueling network:** Q(s,a) = V(s) + A(s,a) - mean A. The value of a position is learned once for all 6 actions.\n\n"
            "Code: `endsem/ddqn.py`. Both runs use the 10 % epsilon decay that won your Part I CO5 study, so the comparison isolates the algorithm."),
     ("code", r'''!python endsem/scripts/train_a_endsem.py --variant dqn            --steps {steps(200000)} --episodes {5 if QUICK else 20} --out {OUT}/agentA_vanilla
!python endsem/scripts/train_a_endsem.py --variant double_dueling --steps {steps(200000)} --episodes {5 if QUICK else 20} --out {OUT}/agentA_dd'''),
     ("code", SHOW + "\n" + r'''for run in ("agentA_vanilla", "agentA_dd"):
    print("#", run); display(table(pick(f"{OUT}/{run}/agentA_vs_baselines.csv", f"{REF}/{run}/agentA_vs_baselines.csv")))
    print("over-estimation:", json.load(open(pick(f"{OUT}/{run}/overestimation.json", f"{REF}/{run}/overestimation.json"))))'''),
     ("md", "### CO4 - convergence, stability and sample efficiency"),
     ("code", r'''import numpy as np, matplotlib.pyplot as plt
rows = []
for run in ("agentA_vanilla", "agentA_dd"):
    d = np.load(pick(f"{OUT}/{run}/eval/evaluations.npz", f"{REF}/{run}/eval/evaluations.npz"))
    r = d["results"].mean(1); t = d["timesteps"]
    hit = np.argmax(r >= 35) if (r >= 35).any() else None
    rows.append({"run": run, "best eval return": r.max().round(2), "final eval return": r[-1].round(2),
                 "env steps to eval return >= 35": int(t[hit]) if hit is not None else "never",
                 "std of eval return (2nd half)": r[len(r)//2:].std().round(2)})
display(pd.DataFrame(rows))'''),
     ("code", r'''!python endsem/scripts/make_plots.py --runs {OUT} --out {OUT}/plots
show(pick(f"{OUT}/plots/E1_ddqn_vs_vanilla.png", f"{REF}/plots/E1_ddqn_vs_vanilla.png")); show(pick(f"{OUT}/plots/E1_overestimation.png", f"{REF}/plots/E1_overestimation.png"))'''),
     ("md", "## E2 - Real images: learning from demonstrations (DQfD)\n"
            "**Why Part I failed (25 % success).** On real images, mid altitude only gives view quality q1, so a mean "
            "uncertainty of 0.282 (the calibrated target) needs a **low** view of almost every cell: about 125 one-cell "
            "steps before the success bonus. That is an exploration trap: random exploration practically never completes "
            "such a sweep, so the agent never sees the bonus. The reward is not the problem (the dense raster earns 33.8 vs 15.3).\n\n"
            "**What did NOT work** (reference runs in `endsem_runs/_E2_attempts/`): a threshold curriculum (0.36 -> 0.282), "
            "a bridge-size curriculum (4x8 -> 6x12 -> 8x16), and demonstrations with the TD loss only. All three reached **0 %**. "
            "The last one over-estimates Q by +14.5 for actions the demonstrator never took.\n\n"
            "**What worked: DQfD** (Hester et al., 2018). 100 dense-raster missions go into the replay buffer; the network is "
            "pre-trained for 30k gradient steps on TD loss **+ the large-margin loss** "
            "J_E = max_a[Q(s,a) + l(a_E,a)] - Q(s,a_E), then keeps learning online. Code: `endsem/ddqn.py` (`set_demonstrations`)."),
     ("code", r'''!python endsem/scripts/train_a_endsem.py --variant double --detector learned --demos {5 if QUICK else 100} --pretrain_steps {200 if QUICK else 30000} --lambda_margin 1.0 --steps {steps(200000)} --episodes {5 if QUICK else 20} --out {OUT}/agentA_dqfd'''),
     ("code", r'''display(table(pick(f"{OUT}/agentA_dqfd/agentA_vs_baselines.csv", f"{REF}/agentA_dqfd/agentA_vs_baselines.csv")))
print("over-estimation:", json.load(open(pick(f"{OUT}/agentA_dqfd/overestimation.json", f"{REF}/agentA_dqfd/overestimation.json"))))
print("\nAll E2 attempts (reference runs, 20 real-image bridges):")
display(pd.read_csv(f"{REF}/_E2_attempts/E2_attempts_real_images.csv"))'''),
     ("md", "### (Optional ablations) the attempts that did not work\nRe-run them to see each failure yourself (~10 min each)."),
     ("code", r'''# !python endsem/scripts/train_a_endsem.py --variant double --detector learned --curriculum --unc_start 0.36 --steps 300000 --out {OUT}/agentA_curr_scratch
# !python endsem/scripts/train_a_endsem.py --variant double --detector learned --size_curriculum --steps 300000 --out {OUT}/agentA_size_curriculum
# !python endsem/scripts/train_a_endsem.py --variant double --detector learned --demos 100 --lambda_margin 0 --steps 200000 --out {OUT}/agentA_demos_nomargin'''),
     ("md", "## (Optional) E5 - train on random bridge sizes\nPart I's DQN already generalises zero-shot (see notebook 02). "
            "Training on random sizes (6x12, 8x16, 10x20) and densities (10-30 %) tests whether that improves it further."),
     ("code", r'''# !python endsem/scripts/train_a_endsem.py --variant double_dueling --random_size --steps 300000 --out {OUT}/agentA_randsize'''),
     ("md", "## What to put in the report and viva\n"
            "* E1 table, `E1_ddqn_vs_vanilla.png` (stability) and `E1_overestimation.png`\n"
            "* E2 table: real-image success 25 % (Part I) -> 100 % (DQfD), plus the three attempts that failed and why\n"
            "* Viva: why Double DQN removes over-estimation, why dueling helps when many actions have similar value, "
            "why the real-image task is an exploration trap, and why DQfD needs the margin loss"),
     ]))

# =====================================================================================================  02
write("02_EndSem_AgentB_Integration_Leekhith.ipynb", nb(
    "# End-sem - Agent B (Leekhith): E4 wind-robust PPO, E5 generalisation, end-sem integration\n"
    "Part I Agent B matched the scripted upper bound in calm air (100 %, 3.7 steps). The task was **too easy**: it "
    "could not separate a learned policy from a hand-written one. The end-sem adds **wind**:\n"
    "* a constant per-episode drift (up to 0.2 per step) in distance, angle and lateral offset\n"
    "* Ornstein-Uhlenbeck gusts and multiplicative actuation noise\n"
    "* **motion blur**: the captured view quality drops by the UAV's net motion during the step, so a sharp image needs a steady hover\n"
    "* a drift sensor (IMU/odometry): the observation grows from 6 to 9 values\n\n"
    "Training uses **domain randomisation** (wind strength ~ U(0, 1) every episode). One 500k-step PPO run takes about 10 min.",
    [("code", SETUP),
     ("md", "## E4.1 - Train the wind-robust PPO and run the robustness sweep\n"
            "The sweep evaluates fixed wind strengths 0 / 0.25 / 0.5 / 0.75 / 1.0 on the same 200 seeded targets for: "
            "the new PPO, **Part I PPO**, the scripted ApproachRefiner, and a hand-engineered drift-compensating controller (WindAwareApproach)."),
     ("code", r'''!python endsem/scripts/train_b_wind.py --steps {steps(500000, 5000)} --episodes {10 if QUICK else 200} --out {OUT}/agentB_wind'''),
     ("code", SHOW + "\n" + r'''sweep = pd.read_csv(pick(f"{OUT}/agentB_wind/robustness_sweep.csv", f"{REF}/agentB_wind/robustness_sweep.csv"))
print("SUCCESS rate by wind strength"); display(sweep.pivot(index="policy", columns="wind", values="success").round(3))
print("STEPS to best view by wind strength"); display(sweep.pivot(index="policy", columns="wind", values="steps").round(1))'''),
     ("md", "### (Optional) E4.2 - SAC vs PPO on the same windy task (CO5: off-policy vs on-policy)"),
     ("code", r'''# !python endsem/scripts/train_b_wind.py --algo sac --steps 100000 --episodes 200 --out {OUT}/agentB_wind_sac'''),
     ("md", "### Live demo (viva): the same windy targets, Part I PPO vs wind-robust PPO"),
     ("code", r'''from endsem import demo_endsem as D
res = D.demo_wind(out=f"{OUT}/demo", wind=0.75, b_wind=pick(f"{OUT}/agentB_wind/best/best_model.zip", f"{REF}/agentB_wind/best/best_model.zip"))
show(res["gif"])'''),
     ("md", "## E5 - Zero-shot generalisation of Agent A to unseen bridges\nNo training: the Part I DQN (trained only on "
            "8x16, 20 % defects) flies 6x12 ... 12x24 bridges with 10/20/30 % defects. It still works because the "
            "observation is egocentric and always 118 values."),
     ("code", r'''models = ["DQN Part I=" + PART1["A"]]
dd = pick(f"{OUT}/agentA_dd/best/best_model.zip", f"{REF}/agentA_dd/best/best_model.zip")
if os.path.exists(dd): models.append("Double-Dueling (E1)=" + dd)
args = " ".join(f'"{m}"' for m in models)
!python endsem/scripts/eval_generalisation.py --models {args} --episodes {3 if QUICK else 20} --out {OUT}/generalisation'''),
     ("code", r'''g = pd.read_csv(pick(f"{OUT}/generalisation/generalisation.csv", f"{REF}/generalisation/generalisation.csv"))
display(g.pivot_table(index=["bridge", "defect_ratio"], columns="policy", values="success"))
display(g.pivot_table(index=["bridge", "defect_ratio"], columns="policy", values="steps").round(1))
res = D.demo_generalisation(out=f"{OUT}/demo"); show(res["gif"])'''),
     ("md", "## End-sem integration: Part I hierarchy vs end-sem hierarchy, in calm air and in wind\n"
            "Uses your own runs if they exist, otherwise the reference ones. Agent C comes from Mukhesh (notebook 03)."),
     ("code", r'''A_new = pick(f"{OUT}/agentA_dd/best/best_model.zip", f"{REF}/agentA_dd/best/best_model.zip")
B_new = pick(f"{OUT}/agentB_wind/best/best_model.zip", f"{REF}/agentB_wind/best/best_model.zip")
C_new = pick(f"{OUT}/agentC_final/best/best_model.zip", f"{REF}/agentC_final/best/best_model.zip")
print(A_new, B_new, C_new, sep="\n")
!python endsem/scripts/run_full_endsem.py --a {A_new} --b {B_new} --c {C_new} --winds 0,0.75 --episodes {3 if QUICK else 20} --out {OUT}/full_endsem'''),
     ("code", r'''s = pd.read_csv(f"{OUT}/full_endsem/full_endsem_summary.csv"); display(s.round(3))
print(open(f"{OUT}/full_endsem/demo_mission_wind0.75.txt").read())'''),
     ("md", "## All end-sem figures (team poster and report)"),
     ("code", r'''!python endsem/scripts/make_plots.py --runs {OUT} --out {OUT}/plots
for p in sorted(glob.glob(f"{OUT}/plots/*.png")): print(os.path.basename(p)); show(p)'''),
     ]))

# =====================================================================================================  03
write("03_EndSem_AgentC_Mukhesh.ipynb", nb(
    "# End-sem - Agent C (Mukhesh): E3 closed-loop, quality-aware mission supervisor\n"
    "**Part I finding:** the trained A2C supervisor **never chose Refine** (0 % of decisions), so Agent B was never used "
    "inside the learned hierarchy.\n\n"
    "**End-sem diagnosis: four causes, four fixes** (details in `endsem/scripts/train_c_quality.py`):\n"
    "1. **Option design.** Refine targeted the most uncertain cell *in view*. 67 % of Refine calls happened at low altitude, "
    "where the footprint is one cell, so a Refine earned 0.47 vs 2.97 for Explore. Fix: target the most uncertain cell in the "
    "**5x5 neighbourhood** (`--refine_radius 2`, the UAV flies there first). Refine value x2.2, and the target is a defect 74 % instead of 51 %.\n"
    "2. **Reward.** It only paid +2 for the first detection. Fix: quality-aware reward: + 1.5 x IoU gain, - 0.5 x new false "
    "positives, + 5 x final mIoU on safe return.\n"
    "3. **Observation.** Fix: + max / mean uncertainty of the neighbourhood (6 -> 8 inputs).\n"
    "4. **Exploration trap + representation.** Refine is worth only ~4 % of return, so A2C and PPO never adopt it on their "
    "own. The best memoryless policy of this POMDP is a **mixture** of Explore and Refine (Singh, Jaakkola & Jordan 1994), "
    "which argmax execution destroys. Fix: **behaviour-clone the rule supervisor, fine-tune with PPO, execute stochastically**.\n\n"
    "Training is closed-loop: the learned Agent A and Agent B run inside every option. About 6-10 min per 100k decisions.",
    [("code", SETUP),
     ("md", "## E3.1 - Supervisor with the Part I sub-agents inside (calm air)"),
     ("code", r'''!python endsem/scripts/train_c_quality.py --steps {steps(100000, 1500)} --bc_missions {5 if QUICK else 300} --episodes {3 if QUICK else 40} --out {OUT}/agentC_quality'''),
     ("code", SHOW + "\n" + r'''display(table(pick(f"{OUT}/agentC_quality/agentC_vs_baselines.csv", f"{REF}/agentC_quality/agentC_vs_baselines.csv")))
print("How often each option is chosen (evaluation):")
display(pd.read_csv(pick(f"{OUT}/agentC_quality/option_usage.csv", f"{REF}/agentC_quality/option_usage.csv")))'''),
     ("md", "## E3.2 - FINAL supervisor: closed loop with the END-SEM Agent A and Agent B inside, random wind\n"
            "Part I's `agentC_withA` lesson taken all the way: train C with exactly the sub-agents it will command "
            "(Double-Dueling A from notebook 01, wind-robust B from notebook 02) and under random wind, so it learns that "
            "windy refines cost more battery. (Trained in calm air, the supervisor emptied the battery in 20 % of windy missions.)"),
     ("code", r'''A_new = pick(f"{OUT}/agentA_dd/best/best_model.zip", f"{REF}/agentA_dd/best/best_model.zip")
B_new = pick(f"{OUT}/agentB_wind/best/best_model.zip", f"{REF}/agentB_wind/best/best_model.zip")
!python endsem/scripts/train_c_quality.py --nav {A_new} --refine {B_new} --wind 1.0 --steps {steps(100000, 1500)} --bc_missions {5 if QUICK else 300} --episodes {3 if QUICK else 40} --out {OUT}/agentC_final'''),
     ("code", r'''display(table(pick(f"{OUT}/agentC_final/agentC_vs_baselines.csv", f"{REF}/agentC_final/agentC_vs_baselines.csv")))
display(pd.read_csv(pick(f"{OUT}/agentC_final/option_usage.csv", f"{REF}/agentC_final/option_usage.csv")))'''),
     ("md", "## E3.3 - Ablations (CO2/CO5): which fix matters?\nEach run is 50k decisions (~5 min). Skip them if time is short."),
     ("code", r'''# !python endsem/scripts/train_c_quality.py --algo a2c --bc_missions 0 --steps 50000 --out {OUT}/agentC_abl_a2c_nobc
# !python endsem/scripts/train_c_quality.py --refine_radius -1          --steps 50000 --out {OUT}/agentC_abl_footprint
# !python endsem/scripts/train_c_quality.py --no_obs_ext                --steps 50000 --out {OUT}/agentC_abl_obs6'''),
     ("md", "## E3.4 - Learning curves (CO4)"),
     ("code", r'''import numpy as np, matplotlib.pyplot as plt
run = pick(f"{OUT}/agentC_final", f"{REF}/agentC_final")
m = pd.concat([pd.read_csv(f, skiprows=1) for f in glob.glob(f"{run}/monitor/*.monitor.csv")]).sort_values("t")
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].plot(m["r"].rolling(100, min_periods=5).mean().values); ax[0].set_title("mission return (quality reward)")
ax[1].plot(m["miou"].rolling(100, min_periods=5).mean().values); ax[1].set_title("final mIoU per mission")
ax[2].plot(m["success"].astype(float).rolling(100, min_periods=5).mean().values); ax[2].set_title("safe return rate")
for a in ax: a.set_xlabel("training mission")
plt.tight_layout(); plt.show()'''),
     ("md", "## Live demo (viva): same bridge, same A and B inside, Part I supervisor vs end-sem supervisor"),
     ("code", r'''from endsem import demo_endsem as D
res = D.demo_supervisor(out=f"{OUT}/demo", c_quality=pick(f"{OUT}/agentC_final/best/best_model.zip", f"{REF}/agentC_final/best/best_model.zip"))
show(res["gif"])'''),
     ("code", r'''!python endsem/scripts/make_plots.py --runs {OUT} --out {OUT}/plots
show(pick(f"{OUT}/plots/E3_supervisor_options_quality.png", f"{REF}/plots/E3_supervisor_options_quality.png"))'''),
     ]))

# =====================================================================================================  04
write("04_Live_Demo_Colab.ipynb", nb(
    "# Team 08 - Live demo in Colab (Part I demos 1-9 + end-sem demos 10-12)\n"
    "The Live_Demo folder was built for a laptop with pop-up windows. In Colab every demo runs headless and saves a "
    "GIF/PNG, which is shown below each cell. On a laptop, `python Live_Demo/run_demo.py` still gives the interactive menu (now 1-12).",
    [("code", SETUP),
     ("code", r'''# Live_Demo setup for Colab: real DeepCrack test images for demo 5 and temp folders
import zipfile
DC = "/content/deepcrack" if IN_COLAB else os.path.join(PROJ, "data", "DeepCrack", "extracted")
if not os.path.exists(os.path.join(DC, "test_img")):
    z = os.path.join(PROJ, "data", "DeepCrack", "DeepCrack.zip")
    if os.path.exists(z):
        zipfile.ZipFile(z).extractall(DC)
    else:                                                      # DeepCrack is not in the zip: fetch it from GitHub
        DCR = "/content/DeepCrack_repo" if IN_COLAB else os.path.join(PROJ, "data", "DeepCrack_repo")
        if not os.path.exists(DCR):
            !git clone -q --depth 1 https://github.com/yhlleo/DeepCrack.git {DCR}
        zipfile.ZipFile(os.path.join(DCR, "dataset", "DeepCrack.zip")).extractall(DC)
sys.path.insert(0, os.path.join(PROJ, "Live_Demo"))
from demo_core import paths
cfg = paths.config()
cfg["detector"]["deepcrack_dir"] = DC
cfg["output"]["tmp_train"] = "/tmp/uav_demo_burst"
SEED = ["--seed", "1000"]
from IPython.display import Image, display
def show(name):
    for kind in ("gifs", "frames", "snapshots"):
        p = paths.out_dir(kind) / name
        if p.exists(): return display(Image(filename=str(p)))
    print("not found:", name)'''),
     ("md", "## Part I - Demo 3: Agent A (DQN) vs dense raster"),
     ("code", "import demos.d3_agentA_vs_raster as d3\nd3.main(['--save', '--fast'] + SEED); show('agentA_vs_raster.gif')"),
     ("md", "## Part I - Demo 4: Agent B (PPO) view refinement vs FixedOrbit"),
     ("code", "import demos.d4_agentB_refine as d4\nd4.main(['--save', '--fast'] + SEED); show('agentB_refine.gif')"),
     ("md", "## Part I - Demo 5: real-image detector (U-Net + MC-dropout on DeepCrack TEST patches)"),
     ("code", "import demos.d5_detector_views as d5\nd5.main(['--save'] + SEED); show('detector_crack.png')"),
     ("md", "## Part I - Demo 7: full hierarchy C -> A / B"),
     ("code", "import demos.d7_full_mission as d7\nd7.main(['--save', '--fast'] + SEED); show('full_mission.gif')"),
     ("md", "## Part I - Demo 9: results dashboard"),
     ("code", "import demos.d9_results_dashboard as d9\nd9.main(['--headless'] + SEED)\nfor n in ('results_A.png', 'results_B.png', 'results_C.png', 'results_full.png'): show(n)"),
     ("md", "## END-SEM - Demo 10: E4 wind-robust Agent B"),
     ("code", "import demos.d10_endsem_wind as d10\nd10.main(['--save'] + SEED); show('E4_wind_refine.gif')"),
     ("md", "## END-SEM - Demo 11: E3 quality-aware supervisor uses Refine"),
     ("code", "import demos.d11_endsem_supervisor as d11\nd11.main(['--save'] + SEED); show('E3_supervisor_mission.gif')"),
     ("md", "## END-SEM - Demo 12: E5 zero-shot generalisation to a 12x24 bridge"),
     ("code", "import demos.d12_endsem_generalisation as d12\nd12.main(['--save'] + SEED); show('E5_generalisation.gif')"),
     ("md", "Other Part I demos (1 environment tour, 2 Agent A step-through, 6 Agent C, 8 learning burst) work the same way: "
            "`import demos.d1_env_tour as d1; d1.main(['--save'] + SEED)`."),
     ]))
