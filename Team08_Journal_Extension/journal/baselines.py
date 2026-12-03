"""
Non-learning baselines (journal) and the flat single-agent wrapper.

3D
  NBVPlanner3D       greedy information-gain next-best-view planner: picks the move / camera direction with the
                     largest EXPECTED uncertainty reduction per energy (detector prior only, no hidden truth);
                     when nothing nearby helps, it flies (BFS shortest path) to the best (gain / distance) waypoint.
  CPPPlanner3D       coverage path planning: one stand-off viewpoint (1.5 m) per surface patch, visited in
                     nearest-neighbour order (dense survey, the "raster" of 3D).
  ApproachRefiner3D  scripted close-up: go straight to the ideal head-on stand-off (Part I upper bound).
  WindAware3D        scripted close-up that also cancels the measured drift.
2D
  NBVPlanner2D       the same information-gain NBV idea on the Part I bridge grid (altitude = footprint / quality).
Both
  FlatEnv            ONE policy, no hierarchy (UADS-DRL-style): primitive moves + "close-up" macro + "return home".
"""
from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import _paths  # noqa: F401
from .env3d import DIRS, MAX_STEPS as MAX3

DIR_TURN_COST = 0.5


def _bfs(nbr, start):
    dist = np.full(len(nbr), -1, int)
    parent = np.full(len(nbr), -1, int)
    pmove = np.full(len(nbr), -1, int)
    dist[start] = 0
    q = deque([start])
    while q:
        i = q.popleft()
        for k, j in enumerate(nbr[i]):
            if j >= 0 and dist[j] < 0:
                dist[j], parent[j], pmove[j] = dist[i] + 1, i, k
                q.append(j)
    return dist, parent, pmove


def _first_move(parent, pmove, start, goal):
    node = goal
    while parent[node] != start and parent[node] >= 0:
        node = parent[node]
    return int(pmove[node])


class NBVPlanner3D:
    def __init__(self, env, min_gain=0.05):
        self.env, self.min_gain = env, min_gain

    def reset(self):
        pass

    def __call__(self, obs=None):
        e = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env
        here = e.expected_gain(e.pos)                     # (6,)
        best_a, best_s = None, self.min_gain
        for d in range(6):
            s = here[d] / DIR_TURN_COST if d != e.dir else here[d] / DIR_TURN_COST * 0.5
            if s > best_s:
                best_a, best_s = 6 + d, s
        for k, j in enumerate(e.nbr[e.pos]):
            if j >= 0:
                s = e.expected_gain(j).max()
                if s > best_s:
                    best_a, best_s = k, s
        if best_a is not None:
            return best_a
        G = e.expected_gain(np.arange(len(e.lat))).max(-1)       # global: best waypoint per gain / distance
        dist, parent, pmove = _bfs(e.nbr, e.pos)
        score = np.where(dist > 0, G / (1.0 + dist), -1)
        goal = int(np.argmax(score))
        if score[goal] <= 0:
            return 4                                              # nothing left to gain: climb (harmless)
        return _first_move(parent, pmove, e.pos, goal)


class CPPPlanner3D:
    def __init__(self, env, standoff=1.5):
        self.env, self.standoff = env, standoff
        self.plan, self.i = [], 0

    def reset(self):
        e = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env
        if not hasattr(e, "lat"):
            return
        vps = {}
        for p in range(e.P):
            for off in (self.standoff, 0.5, 2.5):
                key = tuple(np.round((e.C[p] + off * e.Nrm[p]) * 2).astype(int))
                if key in e.g["index"]:
                    vps.setdefault((e.g["index"][key], int(np.argmax(DIRS @ -e.Nrm[p]))), None)
                    break
        todo = list(vps)
        plan, cur = [], e.base
        while todo:                                                # nearest-neighbour tour
            d = [np.abs(e.lat[v[0]] - e.lat[cur]).sum() for v in todo]
            nxt = todo.pop(int(np.argmin(d)))
            plan.append(nxt)
            cur = nxt[0]
        self.plan, self.i, self._for = plan, 0, id(e.g)

    def __call__(self, obs=None):
        e = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env
        if not self.plan or getattr(self, "_for", None) != id(e.g):
            self.reset()
        while self.i < len(self.plan):
            pos, d = self.plan[self.i]
            if e.pos == pos:
                if e.dir != d:
                    return 6 + d
                self.i += 1
                continue
            dist, parent, pmove = _bfs(e.nbr, e.pos)
            if dist[pos] < 0:
                self.i += 1
                continue
            return _first_move(parent, pmove, e.pos, pos)
        return 4


class ApproachRefiner3D:
    def __call__(self, obs):
        target = np.array([(0.3 - 0.25) / 3.25, 0.0, 0.0])
        delta = (target - obs[:3]) * np.array([3.25, 2, 2]) / 0.2
        return np.clip(delta, -1, 1).astype(np.float32)


class WindAware3D:
    def __call__(self, obs):
        target = np.array([(0.3 - 0.25) / 3.25, 0.0, 0.0])
        drift = np.asarray(obs[6:9]) * 0.1
        delta = ((target - obs[:3]) * np.array([3.25, 2, 2]) - drift) / 0.2
        return np.clip(delta, -1, 1).astype(np.float32)


class RulePlus:
    """Rule supervisor (journal baseline): Explore twice, Refine once; return home when the inspection
    criteria are met (coverage >= cov and mean uncertainty <= unc) or the battery is below 15 %."""

    def __init__(self, cov=0.95, unc=0.282, low=0.15):
        self.cov, self.unc, self.low = cov, unc, low
        self.reset()

    def reset(self):
        self.k = 0

    def __call__(self, obs):
        self.k += 1
        if obs[0] < self.low or (obs[1] >= self.cov and obs[2] <= self.unc):
            return 2
        return 1 if self.k % 3 == 0 else 0


# ------------------------------------------------------------------------------------------- 2D NBV
class NBVPlanner2D:
    """Greedy information-gain planner on the Part I grid (works with InspectionEnvX of any size)."""

    def __init__(self, env, min_gain=0.05):
        self.env, self.min_gain = env, min_gain
        u = getattr(env.unwrapped, "u_tab", None)

    def reset(self):
        pass

    def _ubar(self, e):
        if getattr(e, "_use_real", False):
            return 0.2 * e.c_u[e.def_pool].mean(0) + 0.8 * e.c_u[e.clean_pool].mean(0)
        from env.inspection_env import U_DEFECT, U_CLEAN
        return 0.2 * np.array(U_DEFECT) + 0.8 * np.array(U_CLEAN)

    def _gain(self, e, r, c, alt, u, ubar):
        from env.inspection_env import ALT_RADIUS
        rad = ALT_RADIUS[alt]
        q = e.alt_q[alt]
        cells = np.array([e._idx(i, j) for i in range(max(0, r - rad), min(e.H, r + rad + 1))
                          for j in range(max(0, c - rad), min(e.W, c + rad + 1))])
        bq = e.best_q[cells]
        now = np.where(bq >= 0, ubar[np.clip(bq, 0, None)], 1.0)          # expected u now (prior only)
        return float(np.where(q > bq, np.clip(now - ubar[q], 0, None), 0).sum())

    def __call__(self, obs=None):
        from env.inspection_env import MOVES
        e = self.env.unwrapped
        u, ubar = e.cell_u(), self._ubar(e)
        r, c = e.pos
        best, best_s = None, self.min_gain
        for a, (dr, dc) in MOVES.items():
            nr, nc = r + dr, c + dc
            if 0 <= nr < e.H and 0 <= nc < e.W:
                s = self._gain(e, nr, nc, e.alt, u, ubar)
                if s > best_s:
                    best, best_s = a, s
        for a, na in ((4, e.alt - 1), (5, e.alt + 1)):
            if 0 <= na <= 2:
                s = self._gain(e, r, c, na, u, ubar) / 2
                if s > best_s:
                    best, best_s = a, s
        if best is not None:
            return best
        if e.alt != 2:
            return 5                                         # nothing nearby: go lower for better views
        cand = [(self._gain(e, i, j, e.alt, u, ubar) / (1 + abs(i - r) + abs(j - c)), i, j)
                for i in range(e.H) for j in range(e.W)]
        s, i, j = max(cand)
        if s <= 0:
            return 4
        if i != r:
            return 0 if i < r else 1
        return 2 if j > c else 3


# ------------------------------------------------------------------------------------------- flat agent
class FlatEnv(gym.Env):
    """Non-hierarchical baseline: ONE policy chooses primitive navigation actions, a 'close-up' macro
    (scripted head-on refiner on the most uncertain nearby patch) or 'return home'. Objective = the
    quality-aware supervisor reward of the hierarchy, so the two are compared on the same task.
    The scripted close-up has privileged geometry, i.e. the comparison is conservative (favours flat)."""

    def __init__(self, base_env, step_penalty=0.01):
        self.e = base_env
        self.step_penalty = step_penalty
        e = base_env
        self.is3d = e.__class__.__name__ == "Inspection3DEnv"
        self.n_nav = 12 if self.is3d else 6
        nav_dim = e.observation_space.shape[0]
        self.observation_space = spaces.Box(-1.0, 1.0, (nav_dim + 8,), np.float32)
        self.action_space = spaces.Discrete(self.n_nav + 2)
        self.max_steps = 600 if self.is3d else 400
        self.close = ApproachRefiner3D() if self.is3d else __import__("env.baselines", fromlist=["x"]).ApproachRefiner()

    @property
    def unwrapped(self):
        return self.e

    def _obs(self):
        return np.concatenate([self.e.nav_obs(), self.e.sup_obs()]).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        _, info = self.e.reset(seed=seed)
        self.t = 0
        return self._obs(), info

    def step(self, a):
        from env.inspection_env import W_DEF_C, W_ENERGY_C, FAIL_C, REFINE_K, BASE
        e, a = self.e, int(a)
        self.t += 1
        e.t = self.t
        m0, bat0, iou0 = e.metrics(), e.battery, e._iou_sum()
        terminated = False
        if a < self.n_nav:
            e._nav_step(a)
        elif a == self.n_nav:
            e._refine_start(e._most_uncertain_in_view())
            for _ in range(REFINE_K):
                _, ok = e._refine_step(self.close(e.refine_obs()))
                if ok or e.battery <= 0:
                    break
            if self.is3d:
                e._snap_after_refine()
        else:
            if self.is3d:
                e.battery -= e.cost_move * np.abs(e.lat[e.pos] - e.lat[e.base]).sum()
                e.pos = e.base
            else:
                e.battery -= e.cost_move * (abs(e.pos[0] - BASE[0]) + abs(e.pos[1] - BASE[1]))
                e.pos = list(BASE)
            terminated = True
        m1 = e.metrics()
        r = (W_DEF_C * (m1["defects_found"] - m0["defects_found"]) - W_ENERGY_C * (bat0 - e.battery)
             + 1.5 * (e._iou_sum() - iou0) - 0.5 * max(0, m1["false_positives"] - m0["false_positives"])
             - self.step_penalty)
        if terminated and e.battery > 0:
            r += 5.0 * m1["miou"]
        if e.battery <= 0:
            r += FAIL_C
            terminated = True
        success = terminated and e.battery > 0 and a == self.n_nav + 1
        truncated = (not terminated) and self.t >= self.max_steps
        if truncated:
            r += FAIL_C                    # time limit reached without returning home = failed mission
        info = dict(m1, success=bool(success), out_of_bounds=False)
        return self._obs(), float(r), terminated, truncated, info
