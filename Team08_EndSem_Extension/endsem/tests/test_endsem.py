"""
pytest for the end-sem extension.   Run from the project root:   python -m pytest endsem/tests -q
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import endsem  # noqa: E402,F401
from endsem.env_ext import InspectionEnvX  # noqa: E402
from endsem.baselines_ext import RasterNavX, WindAwareApproach, evaluate, summarize  # noqa: E402
from env import InspectionEnv  # noqa: E402
from env.baselines import RasterNav, ApproachRefiner, RuleSupervisor  # noqa: E402

CACHE = os.path.join(ROOT, "data", "detector_cache.npz")
if not os.path.exists(CACHE):                                   # inside the original repo layout
    CACHE = os.path.join(ROOT, "For_Mukhesh", "detector_cache.npz")


def _rollout(env, actions_fn, seed, n=60):
    obs, info = env.reset(seed=seed)
    out = [obs.copy()]
    for t in range(n):
        obs, r, term, trunc, info = env.step(actions_fn(t))
        out.append(np.concatenate([obs, [r, term, trunc]]))
        if term or trunc:
            break
    return np.array(out, dtype=object), info


@pytest.mark.parametrize("detector", ["analytic", "learned"])
@pytest.mark.parametrize("mode", ["navigate", "refine", "supervise"])
def test_default_matches_part1(mode, detector):
    """InspectionEnvX with default knobs == Part I InspectionEnv, step for step."""
    kw = dict(detector=detector, cache_path=CACHE if detector == "learned" else None)
    for seed in (1000, 1001, 7):
        a, b = InspectionEnv(mode, **kw), InspectionEnvX(mode, **kw)
        rng = np.random.default_rng(seed)
        acts = [a.action_space.sample() for _ in range(60)] if mode != "refine" else \
            [rng.uniform(-1, 1, 3).astype(np.float32) for _ in range(60)]
        a.action_space.seed(seed)
        ra, ia = _rollout(a, lambda t: acts[t], seed)
        rb, ib = _rollout(b, lambda t: acts[t], seed)
        assert len(ra) == len(rb)
        for x, y in zip(ra, rb):
            np.testing.assert_allclose(np.asarray(x, float), np.asarray(y, float), atol=1e-6)
        for k in ("coverage", "mean_uncertainty", "defects_found", "miou", "energy_used", "success"):
            assert ia[k] == pytest.approx(ib[k])


def test_raster_x_matches_part1():
    for alt in (0, 1, 2):
        ra = summarize(evaluate(InspectionEnv("navigate"), RasterNav(alt), 5))
        e = InspectionEnvX("navigate")
        rb = summarize(evaluate(e, RasterNavX(alt, env=e), 5))
        assert ra["return"][0] == pytest.approx(rb["return"][0])
        assert ra["steps"][0] == pytest.approx(rb["steps"][0])


def test_supervisor_default_matches():
    ra = summarize(evaluate(InspectionEnv("supervise"), RuleSupervisor(), 5))
    rb = summarize(evaluate(InspectionEnvX("supervise"), RuleSupervisor(), 5))
    assert ra["return"][0] == pytest.approx(rb["return"][0])


@pytest.mark.parametrize("size", [(6, 12), (10, 20), (12, 24), (7, 13)])
def test_generalisation_sizes(size):
    e = InspectionEnvX("navigate", height=size[0], width=size[1])
    obs, _ = e.reset(seed=0)
    assert obs.shape == (118,)
    assert e.observation_space.contains(obs)
    s = summarize(evaluate(e, RasterNavX(2, env=e), 3))
    assert s["success"][0] == 1.0, "dense raster must finish on every size (battery scales with area)"


def test_random_size_and_density():
    e = InspectionEnvX("navigate", size_choices=[(6, 12), (8, 16), (10, 20)], ratio_range=(0.1, 0.3))
    sizes = set()
    for s in range(10):
        e.reset(seed=s)
        sizes.add((e.H, e.W))
    assert len(sizes) > 1


def test_wind_refine():
    e = InspectionEnvX("refine", wind=1.0)
    obs, _ = e.reset(seed=3)
    assert obs.shape == (9,) and e.observation_space.contains(obs)
    s_plain = summarize(evaluate(e, ApproachRefiner(), 30))
    s_aware = summarize(evaluate(e, WindAwareApproach(), 30))
    assert s_aware["success"][0] >= s_plain["success"][0]
    e6 = InspectionEnvX("refine", wind=1.0, refine_obs_len=6)    # Part I PPO can still run under wind
    assert e6.reset(seed=0)[0].shape == (6,)


def test_curriculum_mixed_detector():
    e = InspectionEnvX("navigate", detector="mixed", cache_path=CACHE, p_real=0.5)
    flags = []
    for s in range(30):
        _, info = e.reset(seed=s)
        flags.append(info["real_detector"])
    assert 0 < sum(flags) < 30
    e.set_p_real(1.0)
    assert e.reset(seed=1)[1]["real_detector"]


def test_quality_supervisor():
    e = InspectionEnvX("supervise", sup_reward="quality", sup_obs_ext=True)
    obs, _ = e.reset(seed=0)
    assert obs.shape == (8,)
    s = summarize(evaluate(e, RuleSupervisor(), 3))
    assert s["success"][0] == 1.0


def test_double_dueling_dqn_learns_api():
    from endsem.ddqn import DoubleDuelingDQN
    e = InspectionEnvX("navigate")
    m = DoubleDuelingDQN("MlpPolicy", e, learning_starts=50, buffer_size=1000, batch_size=16,
                         train_freq=4, target_update_interval=100, device="cpu", seed=0)
    m.learn(400)
    a, _ = m.predict(e.reset(seed=0)[0], deterministic=True)
    assert 0 <= int(a) < 6
