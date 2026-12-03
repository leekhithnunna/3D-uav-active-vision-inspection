"""
End-sem live demos (GIF / PNG output, so they work the same in Colab, Jupyter and on a laptop).

  demo_wind(...)          E4  Part I PPO vs wind-robust PPO on the SAME windy target (drift, blur, view quality)
  demo_supervisor(...)    E3  Part I supervisor vs quality-aware supervisor on the same bridge (Refine is used)
  demo_generalisation(...) E5 Part I DQN flying a 12 x 24 bridge it never saw vs the dense raster

Command line (from the project root):
  python -m endsem.demo_endsem wind          --out endsem_demo
  python -m endsem.demo_endsem supervisor    --out endsem_demo
  python -m endsem.demo_endsem generalisation --out endsem_demo
Every function returns {"gif": path, "png": path, "summary": {...}} and prints a short narration.
"""
import argparse
import os

import matplotlib
import numpy as np

from . import _uav_path  # noqa: F401
from .baselines_ext import RasterNavX, sb3_load
from .common import PART1, ROOT
from .env_ext import InspectionEnvX

CRIMSON, GREY, BLUE, GREEN = "#991245", "#595959", "#1f77b4", "#1a7f3c"
OPT_COL = [BLUE, CRIMSON, GREY]
OPT_NAME = ["EXPLORE", "REFINE", "RETURN"]

REF = os.path.join(ROOT, "endsem_runs")            # reference end-sem models shipped with the package
DEFAULT_MODELS = {
    "A_end": os.path.join(REF, "agentA_dd", "best", "best_model.zip"),
    "B_wind": os.path.join(REF, "agentB_wind", "best", "best_model.zip"),
    "C_quality": os.path.join(REF, "agentC_final", "best", "best_model.zip"),
}


def _plt():
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 12, "axes.titleweight": "bold",
                         "axes.spines.top": False, "axes.spines.right": False})
    return plt


def _gif(fig, update, n, path, fps=5, dpi=70):
    from PIL import Image
    fig.set_dpi(dpi)
    frames = []
    for i in range(n):
        update(i)
        fig.canvas.draw()
        img = Image.frombuffer("RGBA", fig.canvas.get_width_height(), bytes(fig.canvas.buffer_rgba())).convert("RGB")
        frames.append(img.quantize(colors=128, method=Image.Quantize.FASTOCTREE))
    frames[0].save(path, save_all=True, append_images=frames[1:] + [frames[-1]] * fps * 2,
                   duration=int(1000 / fps), loop=0)


class _Pol:
    def __init__(self, model, stochastic=False):
        self.m, self.stochastic = model, stochastic
        self.dim = model.observation_space.shape[0]

    def __call__(self, o):
        return self.m.predict(o[:self.dim], deterministic=not self.stochastic)[0]


# =====================================================================================================  E4
def demo_wind(out="endsem_demo", seed=1000, wind=0.75, b_wind=None, b_part1=None, n_targets=3):
    """Same windy targets, Part I PPO vs wind-robust PPO."""
    plt = _plt()
    os.makedirs(out, exist_ok=True)
    pols = {"Part I PPO (never saw wind)": _Pol(sb3_load(b_part1 or PART1["B"])),
            "End-sem wind-robust PPO": _Pol(sb3_load(b_wind or DEFAULT_MODELS["B_wind"]))}
    traces = {k: [] for k in pols}
    summary = {k: {"success": 0, "steps": 0} for k in pols}
    for e in range(n_targets):
        for name, pol in pols.items():
            env = InspectionEnvX("refine", wind=wind, wind_random=False, refine_obs_len=9)
            obs, _ = env.reset(seed=seed + e)
            tr = [dict(d=env.d, th=env.th, lat=env.lat, s=env.s, q=int(env.best_q[env.target]), drift=np.zeros(3),
                       a=np.zeros(3))]
            done = False
            while not done:
                a = np.asarray(pol(obs), np.float32)
                obs, r, term, trunc, info = env.step(a)
                done = term or trunc
                tr.append(dict(d=env.d, th=env.th, lat=env.lat, s=env.s, q=int(env.best_q[env.target]),
                               drift=env.drift.copy(), a=np.clip(a, -1, 1)))
            traces[name].append((tr, bool(info["success"])))
            summary[name]["success"] += int(info["success"]) / n_targets
            summary[name]["steps"] += (len(tr) - 1) / n_targets
    print(f"[E4] wind strength {wind}, {n_targets} targets (seeds {seed}..{seed + n_targets - 1})")
    for k, v in summary.items():
        print(f"   {k:30s} success {v['success']:.2f}   mean steps {v['steps']:.1f}")

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), gridspec_kw={"height_ratios": [1.4, 1]})
    fig.subplots_adjust(hspace=0.42, wspace=0.25)
    fig.suptitle(f"E4 - Agent B in wind (strength {wind}): Part I PPO vs wind-robust PPO", color=CRIMSON, weight="bold")
    names = list(pols)
    index = [(e, k) for e in range(n_targets)
             for k in list(range(max(len(traces[n][e][0]) for n in names))) + [10 ** 6] * 4]

    def update(i):
        e, k = index[i]
        for col, name in enumerate(names):
            tr, ok = traces[name][e]
            kk = min(k, len(tr) - 1)
            ax = axes[0, col]
            ax.clear()
            th = [t["th"] for t in tr[:kk + 1]]
            d = [t["d"] for t in tr[:kk + 1]]
            ax.plot(th, d, "-", color=CRIMSON if col else GREY, lw=2)
            ax.plot(th[-1], d[-1], "^", ms=16, color=CRIMSON if col else GREY, mec="white")
            dr = tr[kk]["drift"]
            ax.annotate("", xy=(th[-1] + 3 * dr[1], d[-1] + 3 * dr[0]), xytext=(th[-1], d[-1]),
                        arrowprops=dict(arrowstyle="->", color=BLUE, lw=2.5))
            ax.plot(0, 0, "*", ms=22, color=GREEN)
            ax.set(xlim=(-1.05, 1.05), ylim=(-0.05, 1.05), xlabel="viewing angle", ylabel="distance to crack")
            status = (" - BEST VIEW q4" if ok else " - timeout") if kk == len(tr) - 1 else ""
            ax.set_title(f"{name}\ntarget {e + 1}: step {kk}{status}", fontsize=12)
            ax.text(-1.0, 1.0, "blue arrow = wind drift (x3)\ngreen star = ideal view", fontsize=9, va="top")
            ax2 = axes[1, col]
            ax2.clear()
            ax2.plot([t["s"] for t in tr[:kk + 1]], "o-", color=CRIMSON if col else GREY, label="geometric quality s")
            ax2.step(range(kk + 1), [t["q"] / 4 for t in tr[:kk + 1]], where="post", color=GREEN,
                     label="best CAPTURED level q/4 (after blur)")
            ax2.axhline(0.875, ls="--", color="k", lw=0.8)
            ax2.set(ylim=(0, 1.05), xlim=(-0.5, 30.5), xlabel="step")
            ax2.legend(loc="lower right", fontsize=9)
            speed = np.linalg.norm(tr[kk]["a"]) * 0.2
            ax2.set_title(f"commanded speed {speed:.2f}  (fast moves blur the image)", fontsize=11)

    gif = os.path.join(out, "E4_wind_refine.gif")
    _gif(fig, update, len(index), gif)
    png = os.path.join(out, "E4_wind_refine_end.png")
    update(len(index) - 1)
    fig.savefig(png, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return {"gif": gif, "png": png, "summary": summary}


# =====================================================================================================  E3
def _mission(env, sup, seed):
    obs, info = env.reset(seed=seed)
    H, W = env.H, env.W
    frames = [dict(u=env.cell_u().reshape(H, W).copy(), seen=(env.best_q >= 0).reshape(H, W).copy(), pos=list(env.pos),
                   opt=None, info=info)]
    done = False
    while not done:
        a = int(sup(obs))
        obs, r, term, trunc, info = env.step(a)
        done = term or trunc
        frames.append(dict(u=env.cell_u().reshape(H, W).copy(), seen=(env.best_q >= 0).reshape(H, W).copy(),
                           pos=list(env.pos), opt=a, info=info))
    return frames, env.defect.reshape(H, W).copy()


def demo_supervisor(out="endsem_demo", seed=1000, c_quality=None, a=None, b=None, wind=0.0):
    """Same bridge, same learned A and B inside (end-sem A and B by default): Part I vs end-sem supervisor."""
    plt = _plt()
    os.makedirs(out, exist_ok=True)
    A = _Pol(sb3_load(a or (DEFAULT_MODELS["A_end"] if os.path.exists(DEFAULT_MODELS["A_end"]) else PART1["A"])))
    B = _Pol(sb3_load(b or (DEFAULT_MODELS["B_wind"] if os.path.exists(DEFAULT_MODELS["B_wind"]) else PART1["B"])))
    sups = {"Part I supervisor (A2C)": _Pol(sb3_load(PART1["C"])),
            "End-sem quality-aware supervisor": _Pol(sb3_load(c_quality or DEFAULT_MODELS["C_quality"]),
                                                     stochastic=True)}
    import torch as th
    runs = {}
    for name, sup in sups.items():
        th.manual_seed(0)                                   # stochastic supervisor -> reproducible demo
        env = InspectionEnvX("full", nav_policy=A, refine_policy=B, sup_reward="quality", sup_obs_ext=True,
                             refine_obs_len=9, wind=wind, wind_random=False, refine_radius=2)
        runs[name] = _mission(env, sup, seed)
    print(f"[E3] bridge seed {seed}: same learned Agent A + Agent B inside, wind {wind}")
    summary = {}
    for name, (fr, _) in runs.items():
        opts = [f["opt"] for f in fr[1:]]
        inf = fr[-1]["info"]
        summary[name] = dict(decisions=len(opts), refine=opts.count(1), defects=inf["defects_found"],
                             miou=round(inf["miou"], 3), energy=round(inf["energy_used"], 3),
                             false_pos=inf["false_positives"])
        print(f"   {name:34s} decisions {len(opts):2d}  refine {opts.count(1):2d}  defects {inf['defects_found']}/"
              f"{inf['defects_total']}  mIoU {inf['miou']:.3f}  energy {inf['energy_used']:.3f}")

    fig, axes = plt.subplots(2, 2, figsize=(15, 7.5), gridspec_kw={"height_ratios": [2.2, 1]})
    fig.suptitle("E3 - Mission supervisor: who uses Refine, and what it buys", color=CRIMSON, weight="bold")
    names = list(runs)
    n = max(len(runs[k][0]) for k in names)
    cmap = plt.get_cmap("RdYlGn_r")

    def update(i):
        for col, name in enumerate(names):
            fr, defect = runs[name]
            k = min(i, len(fr) - 1)
            f = fr[k]
            ax = axes[0, col]
            ax.clear()
            rgb = cmap(f["u"])
            rgb[~f["seen"]] = (0.82, 0.82, 0.82, 1)
            ax.imshow(rgb, interpolation="nearest")
            rr, cc = np.nonzero(defect & f["seen"])
            ax.scatter(cc, rr, marker="x", c="k", s=25, lw=1.2)
            ax.plot(f["pos"][1], f["pos"][0], "^", ms=15, color=CRIMSON, mec="white", mew=2)
            ax.set_xticks([]); ax.set_yticks([])
            inf = f["info"]
            last = OPT_NAME[f["opt"]] if f["opt"] is not None else "start"
            ax.set_title(f"{name}\ndecision {k}: {last} | defects {inf['defects_found']}/{inf['defects_total']}  "
                         f"mIoU {inf['miou']:.3f}  battery {1 - inf['energy_used']:.2f}", fontsize=11)
            ax2 = axes[1, col]
            ax2.clear()
            opts = [x["opt"] for x in fr[1:k + 1]]
            ax2.bar(range(len(opts)), [1] * len(opts), color=[OPT_COL[o] for o in opts], width=0.9)
            ax2.set(xlim=(-0.5, n), ylim=(0, 1), yticks=[], xlabel="decision")
            ax2.set_title(f"options so far: explore {opts.count(0)}  REFINE {opts.count(1)}  return {opts.count(2)}",
                          fontsize=11)

    gif = os.path.join(out, "E3_supervisor_mission.gif")
    _gif(fig, update, n + 3, gif, fps=3)
    png = os.path.join(out, "E3_supervisor_mission_end.png")
    update(n + 2)
    fig.savefig(png, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return {"gif": gif, "png": png, "summary": summary}


# =====================================================================================================  E5
def demo_generalisation(out="endsem_demo", seed=1018, size=(12, 24), a=None):
    """Part I DQN (trained only on 8x16) on a bigger unseen bridge vs the dense raster.
    Default seed 1018 is a representative bridge: its DQN step count (204) equals the 20-bridge mean."""
    plt = _plt()
    os.makedirs(out, exist_ok=True)
    A = _Pol(sb3_load(a or PART1["A"]))
    res = {}
    for name in ("DQN Part I (trained on 8x16 only)", "dense raster (low altitude)"):
        env = InspectionEnvX("navigate", height=size[0], width=size[1])
        pol = A if name.startswith("DQN") else RasterNavX(2, env=env)
        obs, info = env.reset(seed=seed)
        if hasattr(pol, "reset"):
            pol.reset()
        fr = [dict(u=env.cell_u().reshape(*size).copy(), seen=(env.best_q >= 0).reshape(*size).copy(),
                   pos=list(env.pos), alt=env.alt, info=info)]
        done = False
        while not done:
            obs, r, term, trunc, info = env.step(pol(obs))
            done = term or trunc
            fr.append(dict(u=env.cell_u().reshape(*size).copy(), seen=(env.best_q >= 0).reshape(*size).copy(),
                           pos=list(env.pos), alt=env.alt, info=info))
        res[name] = fr
    print(f"[E5] unseen {size[0]}x{size[1]} bridge (seed {seed}), no retraining")
    summary = {}
    for name, fr in res.items():
        inf = fr[-1]["info"]
        summary[name] = dict(success=inf["success"], steps=inf["steps"], energy=round(inf["energy_used"], 3),
                             coverage=round(inf["coverage"], 3))
        print(f"   {name:36s} success {inf['success']}  steps {inf['steps']}  energy {inf['energy_used']:.3f}")
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    fig.suptitle(f"E5 - Zero-shot generalisation to an unseen {size[0]}x{size[1]} bridge", color=CRIMSON, weight="bold")
    names = list(res)
    n = max(len(v) for v in res.values())
    cmap = plt.get_cmap("RdYlGn_r")
    ALT = ["HIGH", "MID", "LOW"]
    idx = list(range(0, n, 3)) + [n - 1] * 4

    def update(i):
        k0 = idx[i]
        for row, name in enumerate(names):
            fr = res[name]
            k = min(k0, len(fr) - 1)
            f = fr[k]
            ax = axes[row]
            ax.clear()
            rgb = cmap(f["u"])
            rgb[~f["seen"]] = (0.82, 0.82, 0.82, 1)
            ax.imshow(rgb, interpolation="nearest")
            path = np.array([x["pos"] for x in fr[:k + 1]])
            ax.plot(path[:, 1], path[:, 0], "-", color="k", lw=1.2, alpha=0.6)
            ax.plot(f["pos"][1], f["pos"][0], "^", ms=13, color=CRIMSON, mec="white", mew=2)
            ax.set_xticks([]); ax.set_yticks([])
            inf = f["info"]
            done_txt = (" - DONE" if inf["success"] else "") if k == len(fr) - 1 else ""
            ax.set_title(f"{name}: step {k}{done_txt} | altitude {ALT[f['alt']]} | coverage {inf['coverage']:.2f} | "
                         f"battery {1 - inf['energy_used']:.2f}", fontsize=11)

    gif = os.path.join(out, "E5_generalisation.gif")
    _gif(fig, update, len(idx), gif, fps=8)
    png = os.path.join(out, "E5_generalisation_end.png")
    update(len(idx) - 1)
    fig.savefig(png, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return {"gif": gif, "png": png, "summary": summary}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("demo", choices=["wind", "supervisor", "generalisation", "all"])
    ap.add_argument("--out", default="endsem_demo")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--wind", type=float, default=0.75)
    a = ap.parse_args()
    if a.demo in ("wind", "all"):
        print(demo_wind(a.out, a.seed, a.wind)["gif"])
    if a.demo in ("supervisor", "all"):
        print(demo_supervisor(a.out, a.seed)["gif"])
    if a.demo in ("generalisation", "all"):
        print(demo_generalisation(a.out, 1018 if a.seed == 1000 else a.seed)["gif"])
