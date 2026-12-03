"""
3D live demo (GIF + PNG): two policies inspect the SAME 3D bridge side by side.

Surface patches are coloured by the real-image uncertainty (green = confident, red = uncertain,
grey = not seen yet); black crosses = true defects already seen; the line is the flight path and the
arrow the camera direction.

  python -m journal.demo3d --left nbv --right path/to/best_model.zip:ddqn --structure girder_bridge
  python -m journal.demo3d --left cpp --right nbv --structure long_bridge         (no trained model needed)
Policies: nbv | cpp | <model.zip>:<algo>   (Agent A navigation, mode "navigate")
"""
import argparse
import os

import matplotlib
import numpy as np

from . import _paths  # noqa: F401
from .baselines import CPPPlanner3D, NBVPlanner3D
from .env3d import DIRS
from .worlds import make_env

CRIMSON = "#991245"


def _policy(spec, env):
    if spec == "nbv":
        return NBVPlanner3D(env), "NBV info-gain planner"
    if spec == "cpp":
        return CPPPlanner3D(env), "Coverage path planner"
    from .registry import Policy, load
    path, algo = spec.rsplit(":", 1)
    return Policy(load(path, algo)), f"RL Agent A ({algo})"


def _rollout(env, pol, seed, max_frames=2000):
    obs, info = env.reset(seed=seed)
    if hasattr(pol, "reset"):
        pol.reset()
    e = env.unwrapped
    frames, done = [], False
    while True:
        frames.append(dict(u=e.cell_u().copy(), seen=(e.best_q >= 0).copy(), pos=e.lat[e.pos].copy(), dir=e.dir,
                           info=dict(info)))
        if done or len(frames) > max_frames:
            break
        obs, r, term, trunc, info = env.step(pol(obs))
        done = term or trunc
    return frames, e


def _draw_boxes(ax, boxes):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    for (x0, y0, z0, x1, y1, z1) in boxes:
        v = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0], [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]])
        f = [[v[i] for i in q] for q in ([0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [0, 3, 7, 4])]
        ax.add_collection3d(Poly3DCollection(f, facecolors=(0.85, 0.85, 0.85, 0.15), edgecolors=(0.4, 0.4, 0.4, 0.5), lw=0.4))


def demo(left="nbv", right="cpp", structure="girder_bridge", seed=10_000, out="journal_demo", every=4):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    os.makedirs(out, exist_ok=True)
    runs = []
    for spec in (left, right):
        env = make_env("3d", "A", structure=structure)
        pol, label = _policy(spec, env)
        frames, e = _rollout(env, pol, seed)
        runs.append((label, frames, e))
        inf = frames[-1]["info"]
        print(f"[3D] {label:26s} success {inf.get('success')}  steps {inf['steps']}  coverage {inf['coverage']:.2f}  "
              f"energy {inf['energy_used']:.3f}  defects {inf['defects_found']}/{inf['defects_total']}  mIoU {inf['miou']:.3f}")
    cmap = plt.get_cmap("RdYlGn_r")
    fig = plt.figure(figsize=(14, 6.2))
    axes = [fig.add_subplot(1, 2, k + 1, projection="3d") for k in range(2)]
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.84, wspace=0)
    n = max(len(r[1]) for r in runs)
    idx = list(range(0, n, every)) + [n - 1] * 6

    def update(i):
        for ax, (label, frames, e) in zip(axes, runs):
            ax.cla()
            k = min(i, len(frames) - 1)
            f = frames[k]
            _draw_boxes(ax, e.g["boxes"])
            col = np.where(f["seen"][:, None], cmap(np.clip(f["u"], 0, 1)), np.array([[0.75, 0.75, 0.75, 0.35]]))
            ax.scatter(*e.C.T, c=col, s=14, depthshade=False)
            dfound = f["seen"] & e.defect
            ax.scatter(*e.C[dfound].T, marker="x", c="k", s=18)
            path = np.array([x["pos"] for x in frames[:k + 1]])
            ax.plot(*path.T, "-", color=CRIMSON, lw=1.2, alpha=0.8)
            ax.scatter(*f["pos"], marker="^", s=90, color=CRIMSON)
            ax.quiver(*f["pos"], *(DIRS[f["dir"]] * 1.5), color="#2563eb", lw=2)
            lo, hi = e.lat.min(0), e.lat.max(0)
            ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), zlim=(0, hi[2]))
            ax.set_box_aspect((hi[0] - lo[0], hi[1] - lo[1], hi[2]), zoom=1.45)
            ax.view_init(elev=22, azim=-60 + 0.15 * i)
            ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
            inf = f["info"]
            ax.set_title(f"{label}\nstep {k}  coverage {inf['coverage']:.2f}  battery {1 - inf['energy_used']:.2f}  "
                         f"mIoU {inf['miou']:.2f}", fontsize=10)
        fig.suptitle(f"3D inspection of '{structure}' with real-image (DeepCrack U-Net) uncertainty", color=CRIMSON,
                     weight="bold")

    frames_img = []
    fig.set_dpi(65)
    for i in idx:
        update(i)
        fig.canvas.draw()
        img = Image.frombuffer("RGBA", fig.canvas.get_width_height(), bytes(fig.canvas.buffer_rgba())).convert("RGB")
        frames_img.append(img.quantize(colors=128, method=Image.Quantize.FASTOCTREE))
    gif = os.path.join(out, f"3d_{structure}_{left.split(':')[-1]}_vs_{right.split(':')[-1]}.gif")
    frames_img[0].save(gif, save_all=True, append_images=frames_img[1:], duration=150, loop=0)
    png = gif.replace(".gif", "_end.png")
    update(idx[-1])
    fig.savefig(png, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return {"gif": gif, "png": png}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--left", default="cpp")
    ap.add_argument("--right", default="nbv")
    ap.add_argument("--structure", default="girder_bridge")
    ap.add_argument("--seed", type=int, default=10_000)
    ap.add_argument("--out", default="journal_demo")
    a = ap.parse_args()
    print(demo(a.left, a.right, a.structure, a.seed, a.out))
