"""
Environment factory for the journal benchmark: world (2d / 3d) x agent (A, B, C, flat) x detector.

2d = the Part I bridge grid via endsem.env_ext.InspectionEnvX (end-sem knobs: wind, quality reward,
     neighbourhood Refine). 3d = journal.env3d.Inspection3DEnv. detector "learned" = real DeepCrack
     uncertainty (default for the journal), "analytic" = Part I analytic tables (toy setting, for reference).
"""
import os

import numpy as np

from . import _paths  # noqa: F401
from .baselines import (ApproachRefiner3D, CPPPlanner3D, FlatEnv, NBVPlanner2D, NBVPlanner3D, RulePlus,
                        WindAware3D)

ROOT = _paths.ROOT


def _add_wind_hook():
    """Give the end-sem 2D env the same curriculum hook as the 3D env (without editing the end-sem package)."""
    from endsem.env_ext import InspectionEnvX
    if not hasattr(InspectionEnvX, "set_wind"):
        InspectionEnvX.set_wind = lambda self, w: setattr(self, "wind", float(w))


_add_wind_hook()
TEST_SEED0 = 10_000          # test episodes never overlap training / validation seeds
N_TEST = {"A": 20, "B": 100, "C": 20, "flat": 20}


def first(*paths):
    for p in paths:
        if p and os.path.exists(p if os.path.isabs(p) else os.path.join(ROOT, p)):
            return p if os.path.isabs(p) else os.path.join(ROOT, p)
    return None


CACHE = first("For_Mukhesh/detector_cache.npz", "data/detector_cache.npz")


def default_subagents(world, runs_dir=None):
    """Sub-agents used inside the supervisor / hierarchy, best available first:
    journal runs (runs_dir/<world>_<agent>_<algo>_s0/best_model.zip) -> end-sem reference -> Part I / scripted."""
    import glob
    from .registry import Policy, load

    def best_run(agent):
        if not runs_dir:
            return None
        cands = []
        for f in glob.glob(os.path.join(runs_dir, f"{world}_{agent}_*", "summary.json")):
            import json
            s = json.load(open(f))
            ok = s["test"].get("success", 0) >= 0.9 or agent == "B"     # only use a sub-agent that actually works
            if ok and s.get("detector") == "learned" and not s.get("tag") and \
                    os.path.exists(os.path.join(os.path.dirname(f), "best_model.zip")):
                key = s["test"].get("success", 0) * 100 + s["test"].get("return", 0)
                cands.append((key, os.path.dirname(f), s["algo"]))
        return max(cands) if cands else None

    out = {}
    for agent in ("A", "B"):
        r = best_run(agent)
        if r:
            out[agent] = (Policy(load(os.path.join(r[1], "best_model.zip"), r[2])), f"journal {world} {agent} {r[2]}")
    if world == "2d":
        from endsem.baselines_ext import sb3_load
        if "A" not in out:
            p = first("endsem_runs/agentA_dqfd/best/best_model.zip", "uav_inspection/agentA_learned/best/best_model.zip")
            out["A"] = (Policy(sb3_load(p)), "end-sem DQfD (real images)")
        if "B" not in out:
            p = first("endsem_runs/agentB_wind/best/best_model.zip")
            if p:
                out["B"] = (Policy(sb3_load(p)), "end-sem wind-robust PPO")
            else:
                from env.baselines import ApproachRefiner
                out["B"] = (ApproachRefiner(), "scripted approach")
    else:
        out.setdefault("A", (None, "NBV planner (no trained 3D Agent A yet)"))
        out.setdefault("B", (ApproachRefiner3D(), "scripted approach (no trained 3D Agent B yet)"))
    return out


def make_env(world, agent, detector="learned", wind=0.0, wind_random=True, structure="girder_bridge",
             structures=None, random_structures=False, height=8, width=16, defect_ratio=0.2, subagents=None,
             runs_dir=None):
    learned = detector == "learned"
    if world == "2d":
        from endsem.env_ext import InspectionEnvX
        kw = dict(detector=detector, cache_path=CACHE if learned else None, height=height, width=width,
                  defect_ratio=defect_ratio)
        if agent == "A":
            return InspectionEnvX("navigate", **kw)
        if agent == "B":
            return InspectionEnvX("refine", wind=wind, wind_random=wind_random, refine_obs_len=9, **kw)
        if agent == "flat":
            return FlatEnv(InspectionEnvX("navigate", sup_obs_ext=True, refine_radius=2, **kw))
        sub = subagents or default_subagents("2d", runs_dir)
        return InspectionEnvX("full", nav_policy=sub["A"][0], refine_policy=sub["B"][0], sup_reward="quality",
                              sup_obs_ext=True, refine_radius=2, refine_obs_len=9, wind=wind, wind_random=wind_random,
                              **kw)
    from .env3d import Inspection3DEnv
    kw = dict(detector=detector, cache_path=CACHE if learned else None, structure=structure, structures=structures,
              random_structures=random_structures, defect_ratio=defect_ratio)
    if agent == "A":
        return Inspection3DEnv("navigate", **kw)
    if agent == "B":
        return Inspection3DEnv("refine", wind=wind, wind_random=wind_random, **kw)
    if agent == "flat":
        return FlatEnv(Inspection3DEnv("navigate", **kw))
    sub = subagents or default_subagents("3d", runs_dir)
    env = Inspection3DEnv("full", nav_policy=sub["A"][0] or (lambda o: 0), refine_policy=sub["B"][0],
                          wind=wind, wind_random=wind_random, **kw)
    if sub["A"][0] is None:
        env.nav_policy = NBVPlanner3D(env)
    return env


def baselines_for(world, agent, env):
    """Non-learning baselines evaluated next to every learned agent."""
    from env.baselines import ApproachRefiner
    from endsem.baselines_ext import RasterNavX, WindAwareApproach
    e = env.unwrapped if hasattr(env, "unwrapped") else env
    if agent == "A":
        if world == "2d":
            return {"raster_low (dense)": RasterNavX(2, env=e), "raster_mid": RasterNavX(1, env=e),
                    "NBV info-gain planner": NBVPlanner2D(env)}
        return {"CPP coverage planner": CPPPlanner3D(env), "NBV info-gain planner": NBVPlanner3D(env)}
    if agent == "B":
        if world == "2d":
            return {"scripted approach": ApproachRefiner(), "wind-aware scripted": WindAwareApproach()}
        return {"scripted approach": ApproachRefiner3D(), "wind-aware scripted": WindAware3D()}
    if agent == "C":
        return {"RulePlus supervisor": RulePlus(unc=e.success_unc)}
    return {}


def evaluate_rows(env, policy, n, seed0=TEST_SEED0, extra=None):
    """Per-episode test metrics (one dict per episode)."""
    rows = []
    for i in range(n):
        obs, info = env.reset(seed=seed0 + i)
        if hasattr(policy, "reset"):
            policy.reset()
        ret, done, opts = 0.0, False, [0, 0, 0]
        while not done:
            a = policy(obs)
            if isinstance(getattr(env, "action_space", None), __import__("gymnasium").spaces.Discrete) and env.action_space.n == 3:
                opts[int(a)] += 1
            obs, r, term, trunc, info = env.step(a)
            ret += r
            done = term or trunc
        row = {k: float(info.get(k, np.nan)) for k in ("coverage", "mean_uncertainty", "defects_found",
                                                       "false_positives", "defects_total", "miou", "energy_used", "steps")}
        row.update(episode=i, seed=seed0 + i, ret=ret, success=float(info["success"]))
        if sum(opts):
            row["refine_share"] = opts[1] / sum(opts)
        if extra:
            row.update(extra)
        rows.append(row)
    return rows
