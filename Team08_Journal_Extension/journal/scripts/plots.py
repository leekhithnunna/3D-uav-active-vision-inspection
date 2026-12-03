"""
Journal figures from the run folders.

  python journal/scripts/plots.py --runs OUT/journal_runs --out OUT/journal_figures

  F1_<world>_<agent>_bars.png      main test metrics per policy (mean +- 95 % CI), RL vs baselines
  F2_<world>_<agent>_curves.png    validation return during training (mean +- CI over seeds)
  F3_<world>_B_wind.png            Agent B success vs wind strength
  F4_3d_A_unseen.png               zero-shot success / steps on unseen 3D structures
  F5_<world>_system.png            whole systems: hierarchy (C + A + B) vs flat agent vs rule baseline
"""
import argparse
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats import COLS, NICE, load, table  # noqa: E402

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
RL_C, BASE_C = "#991245", "#6b7280"


def save(fig, out, name, made):
    fig.tight_layout()
    p = os.path.join(out, name)
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    made.append(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="journal_runs")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(a.runs, "_figures")
    os.makedirs(out, exist_ok=True)
    df = load(a.runs)
    made = []

    # F1 bars
    for (world, agent), g in df[df.setting == "train-structure"].groupby(["world", "agent"]):
        t, cols = table(g, agent)
        cols = [c for c in cols if c != "refine_share"][:6]
        fig, ax = plt.subplots(1, len(cols), figsize=(3.1 * len(cols), 0.42 * len(t) + 1.6))
        ax = np.atleast_1d(ax)
        for k, c in enumerate(cols):
            col = [RL_C if kd == "RL" else BASE_C for kd in t["kind"]]
            ax[k].barh(t["policy"], t[c], xerr=t[c + "_ci"].fillna(0), color=col, capsize=2)
            ax[k].set_title(NICE.get(c, c))
            ax[k].invert_yaxis()
            if k:
                ax[k].set_yticks([])
        fig.suptitle(f"{world.upper()} Agent {agent} - test, real-image uncertainty (red = RL, grey = baseline)")
        save(fig, out, f"F1_{world}_{agent}_bars.png", made)

    # F2 learning curves
    groups = {}
    for f in glob.glob(os.path.join(a.runs, "*", "summary.json")):
        s = json.load(open(f))
        ev = os.path.join(os.path.dirname(f), "eval", "evaluations.npz")
        if "algo" in s and os.path.exists(ev):
            groups.setdefault((s["world"], s["agent"]), {}).setdefault(s["algo"] + (f"_{s['tag']}" if s.get("tag") else ""), []).append(np.load(ev))
    for (world, agent), algos in groups.items():
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        for algo, evs in sorted(algos.items()):
            n = min(len(e["timesteps"]) for e in evs)
            x = evs[0]["timesteps"][:n]
            y = np.array([e["results"].mean(1)[:n] for e in evs])
            m = y.mean(0)
            ax.plot(x, m, label=f"{algo} ({len(evs)} seeds)")
            if len(evs) > 1:
                h = 1.96 * y.std(0, ddof=1) / np.sqrt(len(evs))
                ax.fill_between(x, m - h, m + h, alpha=0.2)
        ax.set(title=f"{world.upper()} Agent {agent}: validation return during training", xlabel="environment steps")
        ax.legend(fontsize=8)
        save(fig, out, f"F2_{world}_{agent}_curves.png", made)

    # F3 wind robustness
    for world, g in df[(df.agent == "B") & df.setting.str.startswith("wind=")].groupby("world"):
        g = g.assign(w=g.setting.str.slice(5).astype(float))
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for algo, h in g.groupby("algo"):
            s = h.groupby("w")["success"].mean()
            kind = h["kind"].iloc[0]
            ax.plot(s.index, s.values, "o-" if kind == "RL" else "s--", label=algo, color=None if kind == "RL" else BASE_C)
        ax.set(title=f"{world.upper()} Agent B: success vs wind strength", xlabel="wind strength", ylabel="success",
               ylim=(0, 1.05))
        ax.legend(fontsize=8)
        save(fig, out, f"F3_{world}_B_wind.png", made)

    # F4 generalisation 3D
    g = df[(df.world == "3d") & (df.agent == "A")]
    if g.setting.str.startswith("unseen").any():
        g = g.assign(structure=g.setting.str.replace("unseen:", "", regex=False).str.replace("train-structure", "girder_bridge (train)"))
        piv = g.pivot_table(index="algo", columns="structure", values="success", aggfunc="mean")
        fig, ax = plt.subplots(figsize=(1.6 * piv.shape[1] + 3, 0.45 * piv.shape[0] + 1.5))
        im = ax.imshow(piv.values, vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
        ax.set_xticks(range(piv.shape[1]), piv.columns, rotation=20, ha="right")
        ax.set_yticks(range(piv.shape[0]), piv.index)
        for (i, j), v in np.ndenumerate(piv.values):
            ax.text(j, i, "-" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=9)
        plt.colorbar(im, ax=ax, fraction=0.03)
        ax.set_title("3D Agent A: success on unseen structures (zero-shot)")
        save(fig, out, "F4_3d_A_unseen.png", made)

    # F5 system level: hierarchy vs flat vs rule
    for world in df.world.unique():
        g = df[(df.world == world) & df.agent.isin(["C", "flat"]) & (df.setting == "train-structure")]
        if g.empty:
            continue
        g = g.assign(system=np.where(g.agent == "C", "hierarchy C:" + g.algo, "flat:" + g.algo))
        g.loc[g.kind == "baseline", "system"] = g.loc[g.kind == "baseline", "algo"]
        metrics = [m for m in ("miou", "defects_found", "energy_used", "success") if m in g]
        means = g.groupby("system")[metrics].mean().sort_values("miou")          # ONE order for every panel
        colors = [RL_C if x.startswith("hier") else ("#2563eb" if x.startswith("flat") else BASE_C) for x in means.index]
        fig, ax = plt.subplots(1, len(metrics), figsize=(3.4 * len(metrics), 0.4 * len(means) + 1.6), sharey=True)
        for k, m in enumerate(metrics):
            ax[k].barh(means.index, means[m].values, color=colors)
            ax[k].set_title(NICE.get(m, m))
        fig.suptitle(f"{world.upper()} whole system: hierarchy (red) vs flat single agent (blue) vs rule (grey)")
        save(fig, out, f"F5_{world}_system.png", made)

    print("figures:\n  " + "\n  ".join(made))


if __name__ == "__main__":
    main()
