"""
All end-sem figures from the run folders (each figure is skipped if its inputs do not exist yet).

Expected layout under --runs (the notebooks use exactly these names):
  agentA_vanilla/  agentA_dd/  agentA_curriculum/  agentB_wind/  agentC_quality/  generalisation/  full_endsem/

  !python endsem/scripts/make_plots.py --runs $OUT --out $OUT/plots
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--runs", default="runs")
p.add_argument("--out", default=None)
args = p.parse_args()
OUT = args.out or os.path.join(args.runs, "plots")
os.makedirs(OUT, exist_ok=True)
R = lambda *x: os.path.join(args.runs, *x)  # noqa: E731
COL = {"end": "#991245", "p1": "#6b7280", "base": "#d97706", "hand": "#2563eb", "ok": "#059669"}
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
made = []
from matplotlib.ticker import FuncFormatter  # noqa: E402
KFMT = FuncFormatter(lambda x, _: f"{x / 1000:.0f}k")


def monitor(folder):
    files = glob.glob(os.path.join(folder, "monitor", "*.monitor.csv")) or glob.glob(os.path.join(folder, "monitor_train.monitor.csv"))
    if not files:
        return None
    df = pd.concat([pd.read_csv(f, skiprows=1) for f in files]).sort_values("t").reset_index(drop=True)
    df["env_steps"] = df["l"].cumsum()
    return df


def save(fig, name):
    path = os.path.join(OUT, name)
    if not name.startswith("E5"):
        fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    made.append(path)


# ---------------- E1: vanilla vs Double-Dueling DQN ----------------
runs = {"vanilla DQN": R("agentA_vanilla"), "Double + Dueling DQN": R("agentA_dd")}
if any(os.path.exists(os.path.join(v, "eval", "evaluations.npz")) for v in runs.values()):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for (name, d), c in zip(runs.items(), (COL["p1"], COL["end"])):
        m = monitor(d)
        if m is not None:
            ax[0].plot(m["env_steps"], m["r"].rolling(50, min_periods=5).mean(), color=c, label=name)
        ev = os.path.join(d, "eval", "evaluations.npz")
        if os.path.exists(ev):
            e = np.load(ev)
            ax[1].plot(e["timesteps"], e["results"].mean(1), "-o", ms=3, color=c, label=name)
            late = e["results"].mean(1)[len(e["timesteps"]) // 2:]
            ax[2].bar(name, late.std(), color=c)
    ax[0].set(title="Training return (rolling 50 episodes)", xlabel="env steps")
    ax[0].xaxis.set_major_formatter(KFMT); ax[1].xaxis.set_major_formatter(KFMT)
    ax[1].set(title="Evaluation return (10 episodes every 10k steps)", xlabel="env steps")
    ax[2].set(title="Late-training evaluation instability\n(std of eval return, 2nd half)", ylabel="std")
    ax[0].legend(); ax[1].legend()
    save(fig, "E1_ddqn_vs_vanilla.png")
    ov = {n: json.load(open(os.path.join(d, "overestimation.json"))) for n, d in runs.items()
          if os.path.exists(os.path.join(d, "overestimation.json"))}
    if ov:
        fig, ax = plt.subplots(figsize=(6, 4))
        names = list(ov)
        x = np.arange(len(names))
        ax.bar(x - 0.2, [ov[n]["q_pred_mean"] for n in names], 0.4, label="predicted max Q(s0)", color=COL["base"])
        ax.bar(x + 0.2, [ov[n]["return_mean"] for n in names], 0.4, label="actual discounted return", color=COL["ok"])
        ax.set_xticks(x, names)
        ax.set_title("Q-value over-estimation check")
        ax.legend()
        save(fig, "E1_overestimation.png")

# ---------------- E2: real images (DQfD) and the attempts that failed ----------------
f = R("_E2_attempts", "E2_attempts_real_images.csv")
if os.path.exists(f):
    t = pd.read_csv(f)
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    col = [COL["p1"]] + [COL["base"]] * (len(t) - 3) + [COL["end"], COL["hand"]]
    ax[0].barh(t["attempt"], t["success"], color=col)
    ax[0].set(title="Agent A on REAL-image uncertainty: success", xlim=(0, 1.05))
    ax[0].invert_yaxis()
    ax[1].barh(t["attempt"], t["energy_used"], color=col)
    ax[1].set(title="energy used (1.0 = battery empty)")
    ax[1].set_yticks([])
    ax[1].invert_yaxis()
    save(fig, "E2_real_image_attempts.png")
d = R("agentA_dqfd")
if os.path.exists(os.path.join(d, "eval", "evaluations.npz")):
    e = np.load(os.path.join(d, "eval", "evaluations.npz"))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(e["timesteps"], e["results"].mean(1), "o-", color=COL["end"], label="DQfD (end-sem)")
    ax.axhline(33.77, ls="--", color=COL["hand"], label="dense raster (demonstrator)")
    ax.axhline(15.27, ls=":", color=COL["p1"], label="Part I DQN after 500k steps")
    ax.set(title="E2: evaluation return on real images", xlabel="env steps after pre-training", ylim=(0, 40))
    ax.legend()
    save(fig, "E2_dqfd_eval_curve.png")

# ---------------- E3: quality-aware supervisor ----------------
d = R("agentC_final") if os.path.exists(R("agentC_final", "option_usage.csv")) else R("agentC_quality")
if os.path.exists(os.path.join(d, "option_usage.csv")):
    u = pd.read_csv(os.path.join(d, "option_usage.csv"))
    t = pd.read_csv(os.path.join(d, "agentC_vs_baselines.csv"))
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    bottom = np.zeros(len(u))
    for col, c in zip(("explore", "refine", "return"), (COL["hand"], COL["end"], COL["p1"])):
        ax[0].barh(u["policy"], u[col], left=bottom, color=c, label=col)
        bottom += u[col].values
    ax[0].set(title="How often each option is chosen", xlim=(0, 1))
    ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=False)
    ax[1].barh(t["policy"], t["miou_mean"], xerr=t["miou_ci95"], color=COL["ok"], capsize=3)
    ax[1].set(title="Segmentation quality (mIoU on defects)")
    ax[1].set_yticks([])
    ax[2].barh(t["policy"], t["energy_used_mean"], xerr=t["energy_used_ci95"], color=COL["base"], capsize=3)
    ax[2].set(title="Energy used")
    ax[2].set_yticks([])
    save(fig, "E3_supervisor_options_quality.png")

# ---------------- E4: wind robustness ----------------
f = R("agentB_wind", "robustness_sweep.csv")
if os.path.exists(f):
    s = pd.read_csv(f)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    style = {"wind-robust": (COL["end"], "o-"), "Part I": (COL["p1"], "s--"), "WindAware": (COL["hand"], "d-."),
             "Approach": (COL["base"], "^:")}
    for pol, g in s.groupby("policy"):
        c, ls = next((v for k, v in style.items() if k.lower() in pol.lower()), ("k", "-"))
        ax[0].plot(g["wind"], g["success"], ls, color=c, label=pol)
        ax[1].plot(g["wind"], g["steps"], ls, color=c, label=pol)
    ax[0].set(title="Agent B success vs wind strength", xlabel="wind strength", ylabel="success", ylim=(0, 1.05))
    ax[1].set(title="Steps to best view (30 = timeout)", xlabel="wind strength")
    ax[0].legend(fontsize=8)
    save(fig, "E4_wind_robustness.png")
    m = monitor(R("agentB_wind"))
    if m is not None:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(m["env_steps"], m["success"].astype(float).rolling(500, min_periods=20).mean(), color=COL["end"])
        ax.set(title="Wind-robust PPO: training success (random wind 0..1)", xlabel="env steps", ylim=(0, 1.05))
        ax.xaxis.set_major_formatter(KFMT)
        save(fig, "E4_training_curve.png")

# ---------------- E5: generalisation ----------------
f = R("generalisation", "generalisation.csv")
if os.path.exists(f):
    g = pd.read_csv(f)
    learned = [p_ for p_ in g["policy"].unique() if "raster" not in p_]
    n = len(learned)
    fig = plt.figure(figsize=(5.2 * n + 6, 4.4))
    gs = fig.add_gridspec(1, n + 2, width_ratios=[1] * n + [0.06, 1.5], wspace=0.35)
    for i, pol in enumerate(learned):
        ax = fig.add_subplot(gs[0, i])
        piv = g[g.policy == pol].pivot(index="bridge", columns="defect_ratio", values="success")
        piv = piv.loc[sorted(piv.index, key=lambda b_: int(b_.split("x")[0]))]
        im = ax.imshow(piv.values, vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
        ax.set_xticks(range(piv.shape[1]), [f"{c:.0%}" for c in piv.columns])
        ax.set_yticks(range(piv.shape[0]), piv.index)
        for (r, c), v in np.ndenumerate(piv.values):
            ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=10)
        ax.set(title=f"{pol}\nsuccess (trained on 8x16, 20 %)", xlabel="defect ratio")
    fig.colorbar(im, cax=fig.add_subplot(gs[0, n]))
    axl = fig.add_subplot(gs[0, n + 1])
    base = g[g.policy == "raster_low (dense)"].set_index(["bridge", "defect_ratio"])["steps"]
    for pol in learned:
        x = g[g.policy == pol].set_index(["bridge", "defect_ratio"])["steps"]
        ratio = (1 - x / base).groupby(level=0).mean()
        ratio = ratio.loc[sorted(ratio.index, key=lambda b_: int(b_.split("x")[0]))]
        axl.plot(ratio.index, 100 * ratio.values, "o-", label=pol)
    axl.axhline(0, color="k", lw=0.8)
    axl.set(title="Steps saved vs dense raster (%)\n(mean over densities)", xlabel="bridge size")
    axl.legend(fontsize=8)
    save(fig, "E5_generalisation.png")

# ---------------- integration ----------------
f = R("full_endsem", "full_endsem_summary.csv")
if os.path.exists(f):
    s = pd.read_csv(f)
    winds = sorted(s["wind"].unique())
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
    for k, metric in enumerate(("miou", "defects_found", "energy_used")):
        width = 0.8 / len(winds)
        for j, w in enumerate(winds):
            g = s[s.wind == w]
            y = np.arange(len(g))
            ax[k].barh(y + j * width, g[metric], width, label=f"wind {w}")
            if k == 0:
                ax[k].set_yticks(y + width / 2, g["config"])
            else:
                ax[k].set_yticks([])
        ax[k].set_title(metric)
    ax[0].legend()
    save(fig, "INT_full_endsem.png")

print("figures:")
for m_ in made:
    print("  ", m_)
if not made:
    print("  (nothing yet - train the agents first)")
