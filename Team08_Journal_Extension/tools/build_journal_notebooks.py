"""Builds the journal Colab notebooks in notebooks/journal/ (run: python tools/build_journal_notebooks.py)."""
import os

import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB_DIR = os.path.join(ROOT, "notebooks", "journal")
os.makedirs(NB_DIR, exist_ok=True)

SETUP = r'''# ===== Step 0 - setup: run this cell first in EVERY new Colab session =====
# Google Drive folder MyDrive/RL_Project/ must contain BOTH zips (do not unzip them):
#   Team08_EndSem_Extension.zip   (end-sem work)       Team08_Journal_Extension.zip   (this journal work)
# Part I (environment, trained models, real-image detector cache) is cloned from GitHub automatically.
import os, sys, glob, json
IN_COLAB = "google.colab" in sys.modules
PRESET = "day"          # "day" = 3 seeds, fits one day on free Colab | "paper" = 5 seeds, longer | "quick" = smoke test
if os.environ.get("UAV_QUICK") == "1":
    PRESET = "quick"
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    DRIVE_DIR = "/content/drive/MyDrive/RL_Project"         # <-- shared team folder (see README, section 2)
    PROJ = "/content/uav-active-vision-inspection"
    if not os.path.exists(f"{PROJ}/journal"):
        for z in ("Team08_EndSem_Extension.zip", "Team08_Journal_Extension.zip"):
            assert os.path.exists(f"{DRIVE_DIR}/{z}"), f"upload {z} to {DRIVE_DIR} first"
        if not os.path.exists(PROJ):
            !GIT_LFS_SKIP_SMUDGE=1 git clone -q --depth 1 https://github.com/leekhithnunna/uav-active-vision-inspection {PROJ}
        for z, top in (("Team08_EndSem_Extension.zip", "Team08_EndSem_Extension"), ("Team08_Journal_Extension.zip", "Team08_Journal_Extension")):
            !rm -rf /tmp/_z && unzip -q -o "{DRIVE_DIR}/{z}" -d /tmp/_z && cp -r /tmp/_z/{top}/. {PROJ}/
    OUT = f"{DRIVE_DIR}/journal_outputs"                     # everything you train is saved in Drive
    !pip -q install "stable-baselines3==2.9.0" "sb3-contrib==2.9.0" "gymnasium==1.3.0" pyyaml rich
else:
    PROJ = os.path.abspath(os.path.join(os.getcwd(), "..", "..")) if os.path.basename(os.getcwd()) == "journal" else os.getcwd()
    OUT = os.environ.get("UAV_OUT", os.path.join(PROJ, "journal_outputs"))
RUNS = f"{OUT}/journal_runs"                                   # one folder per (world, agent, algorithm, seed)
REF = f"{PROJ}/journal_runs_reference"                         # reference runs shipped in the zip
os.makedirs(RUNS, exist_ok=True)
os.chdir(PROJ); sys.path.insert(0, PROJ)
os.environ["OMP_NUM_THREADS"] = "1"
import journal
from journal.registry import CORE, PRESETS
BENCH = f"python journal/scripts/benchmark.py --preset {PRESET} --parallel 2 --runs {RUNS}"
print("project :", PROJ); print("runs    :", RUNS); print("preset  :", PRESET, PRESETS[PRESET])'''

SHOW = r'''import pandas as pd
from IPython.display import Image, Markdown, display
def show(p):
    display(Image(filename=p)) if os.path.exists(p) else print("not found:", p)
def leaderboard(runs, world=None, agent=None):
    !python journal/scripts/stats.py --runs {runs} --out {runs}/_tables > /dev/null
    for f in sorted(glob.glob(f"{runs}/_tables/*.csv")):
        stem = os.path.basename(f)[:-4]
        if (world and not stem.startswith(world)) or (agent and f"_{agent}_" not in stem + "_"):
            continue
        t = pd.read_csv(f)
        keep = [c for c in t.columns if not c.endswith("_ci") and c not in ("kind", "n_episodes", "best_baseline", "ci_over")]
        print("\n#", stem); display(t[keep].round(3))'''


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


write("J00_START_HERE_Journal_Setup.ipynb", nb(
    "# Team 08 - Journal extension: setup, tests, reference results\n"
    "Real-image-in-the-loop benchmark for UAV active-vision inspection in **2D and lightweight 3D**, with a "
    "multi-algorithm, multi-seed comparison at every decision level.\n\n"
    "| Notebook | Owner | Runs |\n|---|---|---|\n"
    "| `J01_Journal_AgentA_Yeseswini` | Yeseswini | Agent A zoo (DQN, Double-Dueling, QR-DQN, PPO, DQfD) in 2D + 3D |\n"
    "| `J02_Journal_AgentB_Leekhith` | Leekhith | Agent B zoo (PPO, SAC, TD3, DDPG) in 2D + 3D under wind, all baselines |\n"
    "| `J03_Journal_AgentC_Flat_Mukhesh` | Mukhesh | flat single agent (2D + 3D), then supervisor zoo with the best A and B |\n"
    "| `J04_Journal_Results_and_Demo` | Leekhith | statistics, LaTeX tables, figures, 3D demo |\n\n"
    "**Order:** J00 (everyone) -> J01 and J02 in parallel -> J03 -> J04. About 2-3 h per member on free Colab.",
    [("code", SETUP),
     ("md", "## Step 1 - tests (Part I, end-sem, journal)"),
     ("code", "!cd uav_inspection && python scripts/test_env.py | tail -1\n!python -m pytest endsem/tests journal/tests -q 2>&1 | tail -2"),
     ("md", "## Step 2 - the 3D world and its baselines in 1 minute"),
     ("code", r'''from journal import worlds
from journal.env3d import STRUCTURES, geometry
for s in STRUCTURES:
    g = geometry(s); print(f"{s:14s} {len(g['C']):4d} surface patches, {len(g['lat']):5d} waypoints")
env = worlds.make_env("3d", "A")
for name, pol in worlds.baselines_for("3d", "A", env).items():
    rows = worlds.evaluate_rows(env, pol, 3)
    print(f"{name:24s}", {k: round(sum(r[k] for r in rows) / 3, 3) for k in ("success", "steps", "energy_used", "miou")})'''),
     ("md", "## Step 3 - reference results shipped in the zip (1 seed, made while building the package)"),
     ("code", SHOW + "\nleaderboard(REF)"),
     ("code", r'''!python journal/scripts/plots.py --runs {REF} --out {REF}/_figures > /dev/null
for p in sorted(glob.glob(f"{REF}/_figures/*.png")): print(os.path.basename(p)); show(p)'''),
     ]))

write("J01_Journal_AgentA_Yeseswini.ipynb", nb(
    "# Journal - Agent A (Yeseswini): navigation algorithm zoo, 2D + 3D, real-image uncertainty\n"
    "Algorithms (CORE set): **DQN, Double-Dueling DQN, QR-DQN (distributional), PPO, DQfD** (Double DQN + "
    "NBV-planner demonstrations + large-margin loss). Recurrent PPO (LSTM memory for the POMDP) is optional "
    "(`--algos rppo`, ~3x slower). Baselines: dense raster, "
    "**information-gain NBV planner**, 3D coverage path planner (CPP).\n\n"
    "Every run is resume-safe: if Colab disconnects, run the setup cell and the same cell again; finished runs are skipped.",
    [("code", SETUP),
     ("md", "## A.1 - 2D bridge (real DeepCrack uncertainty) - 5 algorithms x 3 seeds (~40 min)"),
     ("code", "!{BENCH} --world 2d --agent A"),
     ("md", "## A.2 - 3D bridge - 5 algorithms x 3 seeds (~50 min). Tests also include 4 UNSEEN 3D structures (zero-shot)."),
     ("code", "!{BENCH} --world 3d --agent A"),
     ("md", "## A.3 - (optional) Recurrent PPO (LSTM memory for the POMDP), ~17 min per run"),
     ("code", "# !{BENCH} --world 3d --agent A --algos rppo"),
     ("md", "## A.4 - (optional, CO5 / generalisation) train on RANDOM 3D bridges, then test on the unseen ones"),
     ("code", '# !{BENCH} --world 3d --agent A --algos dqfd,ppo --extra "--random_structures --tag rand"'),
     ("md", "## A.5 - results"),
     ("code", SHOW + "\nleaderboard(RUNS, agent='A')"),
     ("code", r'''!python journal/scripts/plots.py --runs {RUNS} --out {OUT}/journal_figures > /dev/null
for f in ("F1_2d_A_bars", "F1_3d_A_bars", "F2_2d_A_curves", "F2_3d_A_curves", "F4_3d_A_unseen"): show(f"{OUT}/journal_figures/{f}.png")'''),
     ]))

write("J02_Journal_AgentB_Leekhith.ipynb", nb(
    "# Journal - Agent B (Leekhith): view-refinement algorithm zoo under wind, 2D + 3D\n"
    "Algorithms (CORE): **PPO, SAC, TD3, DDPG** (continuous control; on-policy vs off-policy, deterministic vs "
    "maximum-entropy). TQC (distributional critic) is optional (`--algos tqc`, ~3x slower). Training with domain-randomised wind U(0, 1); tests at wind 0 / 0.5 / 1.0. "
    "In 3D the close-up is real 3D geometry (stand-off along the surface normal + two tangential offsets, occlusion, "
    "collisions). Baselines: scripted head-on approach, wind-aware scripted controller.",
    [("code", SETUP),
     ("md", "## B.1 - 2D (~30 min)"),
     ("code", "!{BENCH} --world 2d --agent B"),
     ("md", "## B.2 - 3D (~30 min)"),
     ("code", "!{BENCH} --world 3d --agent B"),
     ("md", "## B.3 - all non-learning baselines on the same test seeds (needed by the statistics, ~10 min)"),
     ("code", "!python journal/scripts/eval_baselines.py --runs {RUNS}" + "{' --quick' if PRESET == 'quick' else ''}"),
     ("md", "## B.4 - results"),
     ("code", SHOW + "\nleaderboard(RUNS, agent='B')"),
     ("code", r'''!python journal/scripts/plots.py --runs {RUNS} --out {OUT}/journal_figures > /dev/null
for f in ("F1_2d_B_bars", "F1_3d_B_bars", "F3_2d_B_wind", "F3_3d_B_wind", "F2_3d_B_curves"): show(f"{OUT}/journal_figures/{f}.png")'''),
     ]))

write("J03_Journal_AgentC_Flat_Mukhesh.ipynb", nb(
    "# Journal - Agent C + flat agent (Mukhesh): does the hierarchy help?\n"
    "* **Flat single agent** (UADS-DRL-style, no hierarchy): ONE policy over primitive moves + a scripted close-up "
    "macro + return home, trained on the same quality-aware objective. Can start right away.\n"
    "* **Supervisor zoo** (A2C, PPO, DQN, BC+PPO) commanding the BEST trained Agent A and Agent B "
    "(picked automatically from the shared runs folder; needs J01 and J02 first). Falls back to the end-sem / "
    "planner sub-agents if those are not finished.",
    [("code", SETUP),
     ("md", "## C.1 - flat single agent, 2D + 3D (~40 min) - start this while J01 / J02 are running"),
     ("code", "!{BENCH} --world 2d --agent flat\n!{BENCH} --world 3d --agent flat"),
     ("md", "## C.2 - which sub-agents will the supervisor command? (run after J01 and J02 have finished)"),
     ("code", r'''from journal.worlds import default_subagents
for w in ("2d", "3d"):
    print(w, {k: v[1] for k, v in default_subagents(w, RUNS).items()})'''),
     ("md", "## C.3 - supervisor zoo, 2D + 3D (~60 min)"),
     ("code", "!{BENCH} --world 2d --agent C\n!{BENCH} --world 3d --agent C"),
     ("md", "## C.4 - results: hierarchy vs flat vs rule"),
     ("code", SHOW + "\nleaderboard(RUNS, agent='C'); leaderboard(RUNS, agent='flat')"),
     ("code", r'''!python journal/scripts/plots.py --runs {RUNS} --out {OUT}/journal_figures > /dev/null
for f in ("F5_2d_system", "F5_3d_system", "F1_3d_C_bars", "F1_3d_flat_bars"): show(f"{OUT}/journal_figures/{f}.png")'''),
     ]))

write("J04_Journal_Results_and_Demo.ipynb", nb(
    "# Journal - results, LaTeX tables, figures, 3D live demo\nRun after J01-J03. Everything is read from the shared runs folder.",
    [("code", SETUP),
     ("md", "## R.1 - baselines (skipped automatically if J02 already ran them)"),
     ("code", r'''if not glob.glob(f"{RUNS}/baselines_*/episodes.csv"):
    !python journal/scripts/eval_baselines.py --runs {RUNS} {'--quick' if PRESET == 'quick' else ''}'''),
     ("md", "## R.2 - statistics: mean +- 95 % CI over seeds, IQM, Mann-Whitney vs best baseline (Holm)"),
     ("code", "!python journal/scripts/stats.py --runs {RUNS} --out {OUT}/journal_tables > /dev/null\n"
              "from IPython.display import Markdown, display\n"
              "display(Markdown(open(f'{OUT}/journal_tables/leaderboard.md').read()))"),
     ("md", "## R.3 - all figures"),
     ("code", r'''!python journal/scripts/plots.py --runs {RUNS} --out {OUT}/journal_figures > /dev/null
from IPython.display import Image
for p in sorted(glob.glob(f"{OUT}/journal_figures/*.png")): print(os.path.basename(p)); display(Image(filename=p))'''),
     ("md", "## R.4 - 3D live demo: planners vs the best trained 3D Agent A"),
     ("code", r'''from journal.demo3d import demo
best = None
for f in glob.glob(f"{RUNS}/3d_A_*_s0/summary.json"):
    s = json.load(open(f))
    if s.get("tag"): continue
    score = s["test"]["success"] * 100 - s["test"]["steps"] / 10
    if best is None or score > best[0]: best = (score, os.path.dirname(f), s["algo"])
right = f"{best[1]}/best_model.zip:{best[2]}" if best else "nbv"
print("right panel:", right)
res = demo("nbv", right, "girder_bridge", out=f"{OUT}/journal_demo"); display(Image(filename=res["gif"]))
res = demo("cpp", right, "long_bridge", out=f"{OUT}/journal_demo"); display(Image(filename=res["gif"]))'''),
     ("md", "## R.5 - download tables + figures as one zip (for Overleaf / slides)"),
     ("code", r'''!cd {OUT} && zip -qr journal_results.zip journal_tables journal_figures journal_demo
print(f"{OUT}/journal_results.zip")
if IN_COLAB:
    from google.colab import files; files.download(f"{OUT}/journal_results.zip")'''),
     ]))
