"""pytest for the journal extension.   Run from the project root:   python -m pytest journal/tests -q"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from journal import worlds  # noqa: E402
from journal.env3d import (STRUCTURES, TEST_STRUCTURES, Inspection3DEnv, _segment_blocked, build_patches,  # noqa: E402
                           geometry, random_structure)
from journal.baselines import CPPPlanner3D, FlatEnv, NBVPlanner2D, NBVPlanner3D, RulePlus  # noqa: E402
from journal.registry import ALGOS, Policy, make_model  # noqa: E402


def test_patches_hidden_faces_removed():
    C, N = build_patches([(0, 0, 0, 2, 1, 1), (2, 0, 0, 3, 1, 1)])     # two touching boxes on the ground
    assert not np.any(np.isclose(C[:, 0], 2.0) & (np.abs(N[:, 0]) > 0.5)), "shared face must be hidden"
    assert not np.any(np.isclose(C[:, 2], 0.0)), "ground faces must be hidden"
    assert len(C) == 3 + 3 + 3 + 2                    # 3x1x1 block: top 3, front 3, back 3, two end faces


def test_ray_occlusion():
    boxes = [(0, 0, 0, 1, 1, 1)]
    a = np.array([[[-1, 0.5, 0.5]]]); b = np.array([[[2, 0.5, 0.5]]])
    assert _segment_blocked(a, b, boxes)[0, 0]
    c = np.array([[[-1, 0.5, 2.0]]]); d = np.array([[[2, 0.5, 2.0]]])
    assert not _segment_blocked(c, d, boxes)[0, 0]


@pytest.mark.parametrize("name", list(STRUCTURES))
def test_structures_fully_inspectable(name):
    g = geometry(name)
    assert (g["Q"] >= 0).any((0, 1)).all(), "every patch must be visible from some waypoint"
    assert g["Q"].max() <= 3, "waypoint views are capped at q3 (q4 needs Agent B)"


@pytest.mark.parametrize("mode", ["navigate", "refine", "supervise"])
@pytest.mark.parametrize("detector", ["learned", "analytic"])
def test_env3d_api(mode, detector):
    env = Inspection3DEnv(mode, detector=detector, cache_path=worlds.CACHE)
    obs, info = env.reset(seed=1)
    assert env.observation_space.contains(obs)
    for _ in range(30):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        assert env.observation_space.contains(obs) and np.isfinite(r)
        if term or trunc:
            obs, _ = env.reset()


def test_planners_succeed_3d():
    for pol_cls in (NBVPlanner3D, CPPPlanner3D):
        env = worlds.make_env("3d", "A")
        rows = worlds.evaluate_rows(env, pol_cls(env), 2)
        assert np.mean([r["success"] for r in rows]) == 1.0


def test_planners_generalise_3d():
    for s in TEST_STRUCTURES:
        env = worlds.make_env("3d", "A", structure=s)
        rows = worlds.evaluate_rows(env, NBVPlanner3D(env), 1)
        assert rows[0]["success"] == 1.0, s


def test_random_structures():
    rng = np.random.default_rng(0)
    for _ in range(3):
        g = geometry(random_structure(rng))
        assert len(g["C"]) > 50
    env = worlds.make_env("3d", "A", random_structures=True)
    sizes = {env.reset(seed=s)[1]["patches"] for s in range(4)}
    assert len(sizes) > 1


def test_nbv_2d_real():
    env = worlds.make_env("2d", "A")
    rows = worlds.evaluate_rows(env, NBVPlanner2D(env), 2)
    assert np.mean([r["success"] for r in rows]) == 1.0


@pytest.mark.parametrize("world", ["2d", "3d"])
def test_flat_and_supervisor(world):
    f = worlds.make_env(world, "flat")
    obs, _ = f.reset(seed=0)
    assert f.observation_space.contains(obs)
    for a in range(f.action_space.n - 1):
        obs, r, term, trunc, info = f.step(a)
    obs, r, term, trunc, info = f.step(f.action_space.n - 1)          # return home
    assert term and info["success"]
    c = worlds.make_env(world, "C")
    rows = worlds.evaluate_rows(c, RulePlus(unc=c.unwrapped.success_unc), 1)
    assert rows[0]["success"] == 1.0


@pytest.mark.parametrize("agent", ["A", "B", "C", "flat"])
def test_every_algorithm_builds(agent):
    from stable_baselines3.common.env_util import make_vec_env
    from journal.registry import n_envs_for
    for algo in ALGOS[agent]:
        venv = make_vec_env(lambda: worlds.make_env("3d", agent), n_envs=n_envs_for(algo, agent))
        m = make_model(algo, agent, venv, seed=0)
        a = Policy(m)(venv.envs[0].reset(seed=0)[0])
        assert venv.action_space.contains(np.asarray(a).reshape(venv.action_space.shape) if agent == "B" else int(a))
