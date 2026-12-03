"""Shared helpers for the end-sem training scripts (paths, logging, callbacks)."""
import json
import os
import time

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from . import _uav_path  # noqa: F401

ROOT = _uav_path.ROOT


def default_path(*candidates):
    """First existing path among candidates (relative to the project root)."""
    for c in candidates:
        p = c if os.path.isabs(c) else os.path.join(ROOT, c)
        if os.path.exists(p):
            return p
    return os.path.join(ROOT, candidates[0])


# Part I artefacts. The end-sem package keeps them in models/ and data/; the original repo layout is a fallback.
CACHE = default_path("data/detector_cache.npz", "For_Mukhesh/detector_cache.npz")
PART1 = {
    "A": default_path("models/partI/agentA_dqn.zip", "uav_inspection/agentA/best/best_model.zip"),
    "A_learned": default_path("models/partI/agentA_dqn_learned.zip", "uav_inspection/agentA_learned/best/best_model.zip"),
    "B": default_path("models/partI/agentB_ppo.zip", "For_Leekhith/agentB/best/best_model.zip"),
    "B_learned": default_path("models/partI/agentB_ppo_learned.zip", "For_Leekhith/agentB_learned/best/best_model.zip"),
    "C": default_path("models/partI/agentC_a2c.zip", "For_Mukhesh/agentC/best/best_model.zip"),
    "C_withA": default_path("models/partI/agentC_a2c_withA.zip", "For_Mukhesh/agentC_withA/best/best_model.zip"),
    "C_learned": default_path("models/partI/agentC_a2c_learned.zip", "For_Mukhesh/agentC_learned/best/best_model.zip"),
}


def save_hparams(out, hp=None, args=None, **kw):
    """Write hyperparams.json = algorithm settings (hp) + command-line arguments (args) + extras."""
    os.makedirs(out, exist_ok=True)
    kw = {**(vars(args) if args is not None else {}), **(hp or {}), **kw}
    clean = {k: (v if isinstance(v, (int, float, str, bool, list, type(None))) else str(v)) for k, v in kw.items()}
    with open(os.path.join(out, "hyperparams.json"), "w") as f:
        json.dump(clean, f, indent=2)


class Timer:
    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *a):
        self.minutes = (time.time() - self.t0) / 60


class CurriculumCallback(BaseCallback):
    """E2: linearly raises the share of real-image episodes and tightens the success threshold.

    p_real(t)      : p0 -> p1 between start and end (fractions of training)
    success_unc(t) : unc0 -> unc1 over the same window (None = keep detector default)
    Works with a single env or a VecEnv (calls env_method on every copy)."""

    def __init__(self, total, p0=0.0, p1=1.0, start=0.0, end=0.6, unc0=None, unc1=None, log_every=5000):
        super().__init__()
        self.total, self.p0, self.p1, self.start, self.end = total, p0, p1, start, end
        self.unc0, self.unc1, self.log_every = unc0, unc1, log_every
        self.history = []

    def _frac(self):
        x = self.num_timesteps / max(self.total, 1)
        return float(np.clip((x - self.start) / max(self.end - self.start, 1e-9), 0, 1))

    def _apply(self):
        f = self._frac()
        p = self.p0 + f * (self.p1 - self.p0)
        self.training_env.env_method("set_p_real", p)
        unc = None
        if self.unc0 is not None and self.unc1 is not None:
            unc = self.unc0 + f * (self.unc1 - self.unc0)
            self.training_env.env_method("set_success_unc", unc)
        return p, unc

    def _on_training_start(self):
        self._apply()

    def _on_step(self):
        if self.num_timesteps % 1000 == 0:
            p, unc = self._apply()
            self.logger.record("curriculum/p_real", p)
            if unc is not None:
                self.logger.record("curriculum/success_unc", unc)
            if self.num_timesteps % self.log_every == 0:
                self.history.append((self.num_timesteps, p, unc))
        return True


class SizeCurriculumCallback(BaseCallback):
    """E2: horizon curriculum. Small bridges first (a full low-altitude sweep of 4x8 is only 32 steps, so the
    success bonus is easy to discover), then bigger ones. Stage k is active during the k-th part of the
    curriculum window; the previous stage stays in the mix (no forgetting). After `end`, only the final size."""

    def __init__(self, total, stages=((4, 8), (6, 12), (8, 16)), end=0.6, verbose=0):
        super().__init__(verbose)
        self.total, self.stages, self.end = total, [tuple(s) for s in stages], end
        self.current = None

    def _choices(self):
        f = self.num_timesteps / max(self.total, 1)
        if f >= self.end:
            return len(self.stages) - 1, [self.stages[-1]]
        k = min(int(f / self.end * len(self.stages)), len(self.stages) - 1)
        return k, self.stages[max(0, k - 1):k + 1]

    def _apply(self):
        k, ch = self._choices()
        if ch != self.current:
            self.training_env.env_method("set_size_choices", ch)
            self.current = ch
            if self.verbose:
                print(f"[size curriculum] step {self.num_timesteps}: bridge sizes {ch}")
        self.logger.record("curriculum/size_stage", k)

    def _on_training_start(self):
        self._apply()

    def _on_step(self):
        if self.num_timesteps % 1000 == 0:
            self._apply()
        return True


class OptionUsageCallback(BaseCallback):
    """E3: logs how often the supervisor picks Explore / Refine / Return during training."""

    def __init__(self):
        super().__init__()
        self.counts = np.zeros(3)

    def _on_step(self):
        acts = self.locals.get("actions")
        if acts is not None:
            for a in np.asarray(acts).ravel():
                self.counts[int(a)] += 1
        if self.num_timesteps % 2000 == 0 and self.counts.sum() > 0:
            p = self.counts / self.counts.sum()
            for i, n in enumerate(("explore", "refine", "return")):
                self.logger.record(f"options/{n}", float(p[i]))
            self.counts[:] = 0
        return True


def option_usage(env, sup_policy, n_episodes=20, seed0=1000):
    """Fraction of supervisor decisions that were Explore / Refine / Return (evaluation)."""
    counts = np.zeros(3)
    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed0 + i)
        if hasattr(sup_policy, "reset"):
            sup_policy.reset()
        done = False
        while not done:
            a = int(sup_policy(obs))
            counts[a] += 1
            obs, r, term, trunc, _ = env.step(a)
            done = term or trunc
    return counts / max(counts.sum(), 1)
