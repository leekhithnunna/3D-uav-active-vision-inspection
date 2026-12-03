"""
Baselines that work on ANY bridge size (E5) and shared helpers for the end-sem scripts.
On the Part I 8 x 16 bridge, RasterNavX(alt) produces exactly the same waypoints as env.baselines.RasterNav(alt).
"""
import csv
import os

import numpy as np

from . import _uav_path  # noqa: F401
from env.baselines import KEYS, summarize  # noqa: F401  (re-exported)

# Loading SB3 models saved under another Python / SB3 version: schedules are only needed for training.
CUSTOM_OBJECTS = {"learning_rate": 0.0, "lr_schedule": lambda _: 0.0,
                  "clip_range": lambda _: 0.2, "exploration_schedule": lambda _: 0.0}

EXTRA_KEYS = ["real_detector"]


def _serpentine(rows, c_lo, c_hi):
    wps = []
    for i, r in enumerate(rows):
        cols = range(c_lo, c_hi + 1) if i % 2 == 0 else range(c_hi, c_lo - 1, -1)
        wps += [(r, c) for c in cols]
    return wps


def raster_plan(altitude, H, W):
    """Lawnmower rows/cols for a footprint radius of 2 (high), 1 (mid) or 0 (low)."""
    if altitude == 2:
        return list(range(H)), 0, W - 1
    rad = 2 if altitude == 0 else 1
    step = 2 * rad + 1 - (1 if altitude == 0 else 0)        # high: 4, mid: 3 (matches Part I plans)
    rows = list(range(rad, H, step))
    if rows[-1] + rad < H - 1:
        rows.append(H - 1 - rad)
    return rows, rad, W - 1 - rad


class RasterNavX:
    """Lawnmower scan at a fixed altitude on a bridge of any size (reads env.H / env.W each reset)."""

    def __init__(self, altitude=1, env=None):
        self.altitude, self.env = altitude, env
        self.reset()

    def reset(self):
        H, W = (self.env.H, self.env.W) if self.env is not None else (8, 16)
        self.H, self.W = H, W
        self.wps = _serpentine(*raster_plan(self.altitude, H, W))
        self.i = 0

    def __call__(self, obs):
        H, W = (self.env.H, self.env.W) if self.env is not None else (self.H, self.W)
        if (H, W) != (self.H, self.W):                   # bridge size changed (random-size episodes)
            self.reset()
        r, c = int(round(obs[-4] * (H - 1))), int(round(obs[-3] * (W - 1)))
        alt = int(round(obs[-2] * 2))
        if alt != self.altitude:
            return 5 if alt < self.altitude else 4
        if (r, c) == self.wps[self.i]:
            self.i = (self.i + 1) % len(self.wps)
        tr, tc = self.wps[self.i]
        if tr != r:
            return 0 if tr < r else 1
        return 2 if tc > c else 3


class WindAwareApproach:
    """Scripted refiner that subtracts the measured drift (a hand-tuned 'P + feed-forward' controller).
    A strong hand-engineered baseline for E4; it uses the drift sensor exactly like the PPO agent can."""

    def __call__(self, obs):
        d, th, lat = obs[0], obs[1], obs[2]
        drift = np.asarray(obs[6:9]) * 0.1 if len(obs) >= 9 else np.zeros(3)
        return np.clip((-np.array([d, th, lat]) - drift) / 0.2, -1, 1).astype(np.float32)


def detect_algo(path):
    """Read the algorithm from the model's own metadata (the `data` JSON inside the SB3 .zip)."""
    import json
    import zipfile
    with zipfile.ZipFile(path) as z:
        d = json.loads(z.read("data"))
    keys = set(d)
    mod = d["policy_class"].get("__module__", "") if isinstance(d.get("policy_class"), dict) else ""
    if "double" in keys or "endsem" in mod:
        return "DoubleDuelingDQN"
    if "exploration_fraction" in keys:
        return "DQN"
    if "target_entropy" in keys:
        return "SAC"
    if "clip_range" in keys:
        return "PPO"
    return "A2C"


def sb3_load(path, algo=None):
    """Load any SB3 model (DQN / PPO / A2C / SAC / DoubleDuelingDQN) on CPU; algo is auto-detected if None."""
    import stable_baselines3 as sb3
    algo = algo or detect_algo(path)
    if algo == "DoubleDuelingDQN":
        from .ddqn import DoubleDuelingDQN as cls
    else:
        cls = getattr(sb3, algo)
    return cls.load(str(path), device="cpu", custom_objects=CUSTOM_OBJECTS)


def policy_of(model):
    return lambda obs: model.predict(obs, deterministic=True)[0]


def evaluate(env, policy, n_episodes=20, seed0=1000):
    """Same as env.baselines.evaluate, plus the bridge size / detector used in each episode."""
    rows = []
    for i in range(n_episodes):
        obs, info = env.reset(seed=seed0 + i)
        if hasattr(policy, "reset"):
            policy.reset()
        ret, done = 0.0, False
        while not done:
            obs, r, term, trunc, info = env.step(policy(obs))
            ret += r
            done = term or trunc
        row = {k: info[k] for k in KEYS if k in info}
        row["return"], row["success"] = ret, float(info["success"])
        row["real_detector"] = float(info.get("real_detector", False))
        rows.append(row)
    return rows


def ci95(values):
    v = np.asarray(values, float)
    return 1.96 * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0


def write_table(path, results, extra=None):
    """results: {policy_name: rows}. Writes mean / std / ci95 per metric, one row per policy."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        extra = extra or {}
        cols = list(extra.keys())
        w.writerow(["policy"] + cols + [f"{k}_mean" for k in KEYS] + [f"{k}_std" for k in KEYS]
                   + [f"{k}_ci95" for k in KEYS] + ["n"])
        for name, rows in results.items():
            s = summarize(rows)
            w.writerow([name] + [extra[c] for c in cols] + [s[k][0] for k in KEYS] + [s[k][1] for k in KEYS]
                       + [ci95([r[k] for r in rows]) for k in KEYS] + [len(rows)])


def print_table(results, keys=("return", "success", "steps", "defects_found", "miou", "energy_used")):
    print(f"{'policy':44s} " + " ".join(f"{k[:9]:>9s}" for k in keys))
    for name, rows in results.items():
        s = summarize(rows)
        print(f"{name:44s} " + " ".join(f"{s[k][0]:9.3f}" for k in keys))
