"""
Lightweight 3D inspection environment with REAL-IMAGE uncertainty (journal extension).

World
  * A structure = a set of axis-aligned boxes (deck, girders, piers ...). Every exposed box face is cut into
    1 x 1 surface PATCHES (centre, outward normal). Faces touching the ground or another box are hidden.
  * The UAV flies on a 3D lattice of waypoints (cell centres, spacing 1) around the structure and points its
    camera along one of 6 axis directions (+x, -x, +y, -y, +z up, -z down).
  * A patch is seen from (position, direction) if it is inside the camera field of view (half-angle 50 deg),
    faces the camera, is closer than 3.6 and the line of sight is NOT blocked by any box (ray-casting, slab
    test). This gives real occlusion: e.g. a deck soffit is only visible from below, between the girders.
  * View quality q in {0..4}: s = 1 - 0.35 (dist - 0.25) - 0.5 (1 - cos(incidence)); waypoint views give
    q = min(3, floor(4 s + 0.5)); the best level q = 4 needs a close, head-on refinement (Agent B).
  * Detector = the Part I real-image cache (U-Net + MC-dropout on DeepCrack TEST patches): each defective /
    clean surface patch is bound to a real image patch; uncertainty, detection and IoU at level q are the
    U-Net's own outputs for that image at that resolution. detector="analytic" uses the Part I analytic tables.
  * Everything that depends only on geometry (the visibility / quality table for every waypoint x direction x
    patch) is precomputed once per structure, so a step costs a few array look-ups (hundreds of steps / s).

Same interface as endsem.env_ext.InspectionEnvX, modes:
  navigate  (Agent A)  Discrete(12): 0-5 move +x -x +y -y +z -z, 6-11 point camera +x -x +y -y +z -z
  refine    (Agent B)  Box(3): continuous change of (stand-off along the patch normal, offset t1, offset t2)
  supervise / full (C) Discrete(3) options: Explore (Agent A x 5) / Refine (Agent B) / Return home
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from . import _paths  # noqa: F401
from env.inspection_env import (U_DEFECT, U_CLEAN, P_DETECT, P_FALSE, IOU_DEF, N_Q,
                                W_UNC, STEP_PEN, REVISIT_PEN, OOB_PEN, SUCCESS_BONUS_A, BATTERY_BONUS_A,
                                W_UNC_B, ACT_PEN_B, SHAPE_B, SUCCESS_B, TIMEOUT_B, GAMMA_SHAPE,
                                W_DEF_C, W_ENERGY_C, FAIL_C, EXPLORE_K, REFINE_K)

DIRS = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
DIR_NAMES = ["+x", "-x", "+y", "-y", "up", "down"]
FOV_COS = np.cos(np.radians(50))
MAX_DIST = 3.6
MARGIN = 3                      # lattice extends this far around the structure
P_REF = 128                     # Part I bridge had 128 cells -> costs scale with patch count

COST_MOVE, COST_TURN, COST_REFINE = 0.004, 0.002, 0.008
MAX_STEPS = {"navigate": 400, "refine": 30, "supervise": 100, "full": 100}
W_IOU_C, W_FP_C, W_RET_C = 1.5, 0.5, 5.0
WIND_BIAS_MAX, WIND_GUST_SIGMA, WIND_GUST_THETA, ACT_NOISE, BLUR_K = 0.20, 0.04, 0.3, 0.15, 0.5

# ------------------------------------------------------------------------------------------- structures
STRUCTURES = {
    # name: list of boxes (xmin, ymin, zmin, xmax, ymax, zmax); ground is z = 0
    "girder_bridge": [(0, 0, 4, 16, 4, 5),          # deck
                      (0, 0, 3, 16, 1, 4), (0, 3, 3, 16, 4, 4),   # two girders under the deck
                      (3, 1, 0, 4, 3, 3), (12, 1, 0, 13, 3, 3)],  # two piers
    "long_bridge": [(0, 0, 4, 24, 4, 5), (0, 0, 3, 24, 1, 4), (0, 3, 3, 24, 4, 4),
                    (4, 1, 0, 5, 3, 3), (12, 1, 0, 13, 3, 3), (19, 1, 0, 20, 3, 3)],
    "high_bridge": [(0, 0, 6, 14, 4, 7), (0, 0, 5, 14, 1, 6), (0, 3, 5, 14, 4, 6),
                    (6, 1, 0, 8, 3, 5)],
    "wide_deck": [(0, 0, 4, 14, 6, 5), (0, 0, 3, 14, 1, 4), (0, 5, 3, 14, 6, 4), (0, 2, 3, 14, 4, 4),
                  (3, 1, 0, 4, 2, 3), (3, 4, 0, 4, 5, 3), (10, 1, 0, 11, 2, 3), (10, 4, 0, 11, 5, 3)],
    "pier_wall": [(0, 0, 0, 3, 10, 6), (3, 0, 0, 6, 2, 3)],   # retaining wall + abutment (no deck)
}
TRAIN_STRUCTURES = ["girder_bridge"]
TEST_STRUCTURES = ["long_bridge", "high_bridge", "wide_deck", "pier_wall"]


def random_structure(rng):
    """Random girder bridge (used for domain-randomised training and as a generalisation family)."""
    L = int(rng.integers(10, 21)); W = int(rng.choice([3, 4, 5])); h = int(rng.integers(3, 6))
    boxes = [(0, 0, h + 1, L, W, h + 2), (0, 0, h, L, 1, h + 1), (0, W - 1, h, L, W, h + 1)]
    n_piers = int(rng.integers(1, 4))
    xs = np.linspace(2, L - 3, n_piers).round().astype(int) if n_piers > 1 else [L // 2]
    for x in xs:
        boxes.append((int(x), 1, 0, int(x) + 1, W - 1, h))
    return boxes


# ------------------------------------------------------------------------------------------- geometry
def _inside(points, boxes, eps=1e-6):
    p = np.asarray(points, float)[:, None, :]
    b = np.asarray(boxes, float)[None]
    return np.any(np.all((p > b[..., :3] + eps) & (p < b[..., 3:] - eps), axis=2), axis=1)


def build_patches(boxes):
    """Exposed 1x1 face patches: centres (P,3), normals (P,3)."""
    C, N = [], []
    for (x0, y0, z0, x1, y1, z1) in boxes:
        for axis in range(3):
            lo, hi = (x0, y0, z0)[axis], (x1, y1, z1)[axis]
            other = [a for a in range(3) if a != axis]
            r0 = range(int((x0, y0, z0)[other[0]]), int((x1, y1, z1)[other[0]]))
            r1 = range(int((x0, y0, z0)[other[1]]), int((x1, y1, z1)[other[1]]))
            for plane, sign in ((lo, -1), (hi, +1)):
                for u in r0:
                    for v in r1:
                        c = np.zeros(3); c[axis] = plane; c[other[0]] = u + 0.5; c[other[1]] = v + 0.5
                        n = np.zeros(3); n[axis] = sign
                        C.append(c); N.append(n)
    C, N = np.array(C), np.array(N)
    probe = C + 0.05 * N
    keep = (~_inside(probe, boxes)) & (probe[:, 2] > 0)        # not covered by another box, not on the ground
    C, N = C[keep], N[keep]
    _, idx = np.unique(np.round(C * 10).astype(int), axis=0, return_index=True)   # remove duplicates
    idx = np.sort(idx)
    return C[idx], N[idx]


def build_lattice(boxes):
    b = np.asarray(boxes, float)
    lo = np.floor(b[:, :3].min(0)) - MARGIN
    hi = np.ceil(b[:, 3:].max(0)) + MARGIN
    lo[2] = 0
    g = np.stack(np.meshgrid(*[np.arange(lo[i], hi[i]) + 0.5 for i in range(3)], indexing="ij"), -1).reshape(-1, 3)
    g = g[~_inside(g, boxes)]
    return g


def _segment_blocked(P0, P1, boxes):
    """P0 (N,1,3), P1 (1,M,3) -> (N,M) bool: does the open segment pass through any box interior?"""
    d = P1 - P0
    blocked = np.zeros(np.broadcast_shapes(P0.shape[:2], P1.shape[:2]), bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / d
        for bx in boxes:
            b0, b1 = np.array(bx[:3], float), np.array(bx[3:], float)
            t0 = (b0 - P0) * inv
            t1 = (b1 - P0) * inv
            tmin = np.nanmax(np.minimum(t0, t1), axis=-1)
            tmax = np.nanmin(np.maximum(t0, t1), axis=-1)
            blocked |= (tmax > np.maximum(tmin, 1e-4)) & (tmin < 1 - 1e-4) & (tmax > 1e-4)
    return blocked


def quality_score(dist, cos_inc):
    return 1 - 0.35 * (dist - 0.25) - 0.5 * (1 - cos_inc)


def build_qtable(lattice, C, N, boxes):
    """q[pos, dir, patch] in {-1 (not seen), 0..3}."""
    v = C[None] - lattice[:, None]                                   # (L,P,3) camera -> patch
    dist = np.linalg.norm(v, axis=-1)
    vn = v / np.maximum(dist[..., None], 1e-9)
    cos_inc = np.einsum("lpk,pk->lp", -vn, N)                        # patch faces the camera?
    ok = (dist <= MAX_DIST) & (cos_inc > 0.2)
    target = C + 0.02 * N
    occl = np.zeros_like(ok)
    for s in range(0, len(lattice), 256):                           # ray casting in chunks
        sl = slice(s, s + 256)
        occl[sl] = _segment_blocked(lattice[sl, None], target[None], boxes)
    ok &= ~occl
    s = quality_score(dist, cos_inc)
    q = np.minimum(3, np.floor(4 * s + 0.5)).astype(np.int8)
    q = np.where(ok, np.maximum(q, 0), -1).astype(np.int8)
    cos_fov = np.einsum("lpk,dk->ldp", vn, DIRS)                    # (L,6,P)
    Q = np.where(cos_fov >= FOV_COS, q[:, None, :], -1).astype(np.int8)
    return Q


_CACHE = {}


def geometry(name_or_boxes):
    key = name_or_boxes if isinstance(name_or_boxes, str) else str(name_or_boxes)
    if key not in _CACHE:
        boxes = STRUCTURES[name_or_boxes] if isinstance(name_or_boxes, str) else name_or_boxes
        C, N = build_patches(boxes)
        lat = build_lattice(boxes)
        Q = build_qtable(lat, C, N, boxes)
        index = {tuple(np.round(p * 2).astype(int)): i for i, p in enumerate(lat)}
        nbr = np.full((len(lat), 6), -1, int)
        for i, p in enumerate(lat):
            for k, dvec in enumerate(DIRS):
                nbr[i, k] = index.get(tuple(np.round((p + dvec) * 2).astype(int)), -1)
        # tangent frames of the patches (for the continuous refiner)
        T1 = np.where(np.abs(N[:, :1]) > 0.5, np.array([[0, 1, 0]]), np.array([[1, 0, 0]])).astype(float)
        T2 = np.cross(N, T1)
        if len(_CACHE) > 64:
            _CACHE.clear()
        _CACHE[key] = dict(boxes=boxes, C=C, N=N, T1=T1, T2=T2, lat=lat, Q=Q, nbr=nbr, index=index)
    return _CACHE[key]


# ------------------------------------------------------------------------------------------- environment
class Inspection3DEnv(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, mode="navigate", detector="learned", cache_path=None, structure="girder_bridge",
                 structures=None, random_structures=False, defect_ratio=0.2, success_cov=0.95,
                 success_unc=None, nav_policy=None, refine_policy=None, wind=0.0, wind_random=True,
                 sup_reward="quality", render_mode=None):
        assert mode in MAX_STEPS
        self.mode, self.detector, self.render_mode = mode, detector, render_mode
        self.structure_choices = structures or [structure]
        self.random_structures = random_structures
        self.defect_ratio, self.success_cov = defect_ratio, success_cov
        self.wind, self.wind_random, self.sup_reward = float(wind), wind_random, sup_reward
        self.nav_policy, self.refine_policy = nav_policy, refine_policy
        if detector == "learned":
            assert cache_path is not None, "detector='learned' needs cache_path (Part I detector_cache.npz)"
            c = np.load(cache_path)
            self.c_u, self.c_pdef, self.c_iou = c["u"].astype(np.float32), c["pdef"].astype(bool), c["iou"].astype(np.float32)
            isd = c["is_defect"].astype(bool)
            self.def_pool, self.clean_pool = np.where(isd)[0], np.where(~isd)[0]
            self.ubar = 0.2 * self.c_u[isd].mean(0) + 0.8 * self.c_u[~isd].mean(0)    # prior per quality level
            self.success_unc = float(c["success_unc"]) if success_unc is None else success_unc
        else:
            self.ubar = 0.2 * np.array(U_DEFECT) + 0.8 * np.array(U_CLEAN)
            # same calibration rule as the real cache (0.282 = ubar[q2] + 0.03): most patches need >= q2
            self.success_unc = float(self.ubar[2] + 0.03) if success_unc is None else success_unc
        if mode == "navigate":
            self.observation_space = spaces.Box(-1.0, 1.0, (NAV_DIM,), np.float32)
            self.action_space = spaces.Discrete(12)
        elif mode == "refine":
            self.observation_space = spaces.Box(-1.0, 1.0, (9,), np.float32)
            self.action_space = spaces.Box(-1.0, 1.0, (3,), np.float32)
        else:
            self.observation_space = spaces.Box(0.0, 1.0, (8,), np.float32)
            self.action_space = spaces.Discrete(3)
            if mode == "full":
                assert nav_policy is not None and refine_policy is not None
            from .baselines import NBVPlanner3D, ApproachRefiner3D
            self.nav_policy = nav_policy or NBVPlanner3D(self)
            self.refine_policy = refine_policy or ApproachRefiner3D()

    def set_wind(self, w):
        """Curriculum hook (Agent B training): maximum wind strength for the next episodes."""
        self.wind = float(w)

    # ---------------------------------------------------------------- world
    def _load_structure(self):
        rng = self.np_random
        if self.random_structures:
            g = geometry(random_structure(rng))
        else:
            g = geometry(self.structure_choices[int(rng.integers(len(self.structure_choices)))])
        self.g = g
        self.C, self.Nrm, self.Q, self.nbr, self.lat = g["C"], g["N"], g["Q"], g["nbr"], g["lat"]
        self.P = len(self.C)
        self.scale = self.P / P_REF
        self.max_steps = MAX_STEPS[self.mode] if self.mode == "refine" else int(MAX_STEPS[self.mode] * max(1.0, self.scale / 2))
        self.cost_move, self.cost_turn = COST_MOVE / self.scale, COST_TURN / self.scale
        self.cost_refine = COST_REFINE / self.scale
        bmin = self.lat.min(0)
        self.base = int(np.argmin(np.linalg.norm(self.lat - np.array([bmin[0], bmin[1], 0.5]), axis=1)))
        self.span = np.maximum(self.lat.max(0) - bmin, 1.0)

    def _new_world(self):
        self._load_structure()
        rng, P = self.np_random, self.P
        n_def = int(round(self.defect_ratio * P))
        self.defect = np.zeros(P, bool)
        self.defect[rng.choice(P, n_def, replace=False)] = True
        if self.detector == "learned":
            pid = np.empty(P, int)
            pid[self.defect] = rng.choice(self.def_pool, n_def, replace=len(self.def_pool) < n_def)
            pid[~self.defect] = rng.choice(self.clean_pool, P - n_def, replace=len(self.clean_pool) < P - n_def)
            self.u_tab, self.pdef_tab, self.iou_tab = self.c_u[pid], self.c_pdef[pid], self.c_iou[pid]
        else:
            base = np.where(self.defect[:, None], U_DEFECT, U_CLEAN) + rng.normal(0, 0.03, (P, N_Q))
            self.u_tab = np.minimum.accumulate(np.clip(base, 0.01, 1.0), axis=1)
            r = rng.random((P, N_Q))
            self.pdef_tab = np.where(self.defect[:, None], r < P_DETECT, r < P_FALSE)
            self.iou_tab = np.where(self.defect[:, None], np.clip(IOU_DEF + rng.normal(0, 0.05, (P, N_Q)), 0, 1), 0.0)
        self.best_q = np.full(P, -1, int)
        self.pos, self.dir = self.base, 4                                  # start at the base, camera up
        self.battery, self.t = 1.0, 0
        self.visits = np.zeros(len(self.lat), np.int16)

    # ---------------------------------------------------------------- shared helpers (same names as 2D env)
    def cell_u(self):
        seen = self.best_q >= 0
        return np.where(seen, self.u_tab[np.arange(self.P), np.clip(self.best_q, 0, None)], 1.0)

    def _footprint(self):
        return np.nonzero(self.Q[self.pos, self.dir] >= 0)[0]

    def _observe(self):
        q = self.Q[self.pos, self.dir].astype(int)
        u0 = self.cell_u()
        vis = q >= 0
        new = int(np.sum(vis & (self.best_q < 0)))
        self.best_q = np.where(vis, np.maximum(self.best_q, q), self.best_q)
        return new, float(np.sum(u0 - self.cell_u()))

    def metrics(self):
        P = self.P
        seen = self.best_q >= 0
        q = np.clip(self.best_q, 0, None)
        det = self.pdef_tab[np.arange(P), q] & seen
        iou = np.where(seen, self.iou_tab[np.arange(P), q], 0.0)
        return {"coverage": float(seen.mean()), "mean_uncertainty": float(self.cell_u().mean()),
                "defects_found": int(np.sum(det & self.defect)), "false_positives": int(np.sum(det & ~self.defect)),
                "defects_total": int(self.defect.sum()), "miou": float(iou[self.defect].mean()) if self.defect.any() else 0.0,
                "energy_used": float(1 - self.battery), "steps": int(self.t), "out_of_bounds": False, "success": False,
                "patches": int(P), "structure": f"{P}p"}

    def _iou_sum(self):
        q = np.clip(self.best_q, 0, None)
        iou = np.where(self.best_q >= 0, self.iou_tab[np.arange(self.P), q], 0.0)
        return float(iou[self.defect].sum())

    def _nav_success(self):
        m = self.metrics()
        return m["coverage"] >= self.success_cov and m["mean_uncertainty"] <= self.success_unc

    def expected_gain(self, pos_idx):
        """Expected uncertainty reduction for each camera direction at waypoint(s) pos_idx (uses only the
        detector PRIOR per quality level, never the hidden truth)."""
        now = np.where(self.best_q >= 0, self.ubar[np.clip(self.best_q, 0, None)], 1.0)   # expected u now
        q = self.Q[pos_idx].astype(int)                               # (..., 6, P)
        better = q > self.best_q                                      # only views that IMPROVE a patch count
        exp_u = np.where(better, self.ubar[np.clip(q, 0, None)], 9.0)
        return np.clip(now - exp_u, 0, None).sum(-1)

    # ---------------------------------------------------------------- Agent A
    def nav_obs(self):
        g_here = self.expected_gain(self.pos)                             # (6,)
        nb = self.nbr[self.pos]
        valid = nb >= 0
        g_nb = np.zeros(6)
        if valid.any():
            g_nb[valid] = self.expected_gain(nb[valid]).max(-1)
        now = np.where(self.best_q >= 0, self.ubar[np.clip(self.best_q, 0, None)], 1.0)
        w = np.clip(now - self.ubar[3], 0, None)                          # what is still worth looking at
        p = self.lat[self.pos]
        if w.sum() > 1e-6:
            centroid = (self.C * w[:, None]).sum(0) / w.sum()
            vec = (centroid - p) / self.span
        else:
            vec = np.zeros(3)
        dir1h = np.eye(6)[self.dir]
        m = self.metrics()
        o = np.concatenate([np.tanh(g_here / 5), np.tanh(g_nb / 5), valid.astype(float),
                            (p - self.lat.min(0)) / self.span, dir1h, np.clip(vec, -1, 1),
                            [np.linalg.norm(vec) / 1.8, max(self.battery, 0), m["coverage"], m["mean_uncertainty"],
                             min(1.0, self.t / self.max_steps), min(1.0, self.visits[self.pos] / 4)]])
        return np.clip(o, -1, 1).astype(np.float32)

    def _nav_step(self, a):
        a, oob = int(a), False
        if a < 6:
            nxt = self.nbr[self.pos, a]
            if nxt >= 0:
                self.pos = int(nxt)
            else:
                oob = True                                                # would hit the structure / leave the area
            self.battery -= self.cost_move
        else:
            self.dir = a - 6
            self.battery -= self.cost_turn
        self.visits[self.pos] += 1
        new, du = self._observe()
        revisit = new == 0 and du < 1e-6
        r = W_UNC * du / self.scale - STEP_PEN - REVISIT_PEN * revisit - OOB_PEN * oob
        return r, oob

    # ---------------------------------------------------------------- Agent B (continuous close-up)
    def _refine_start(self, target):
        rng = self.np_random
        self.target = int(target)
        c, n = self.C[target], self.Nrm[target]
        rel = self.lat[self.pos] - c
        self.dn = float(np.clip(rel @ n, 0.6, 3.5)) if self.mode != "refine" else float(rng.uniform(1.0, 3.0))
        self.a1 = float(np.clip(rel @ self.g["T1"][target], -2, 2)) if self.mode != "refine" else float(rng.uniform(-2, 2))
        self.a2 = float(np.clip(rel @ self.g["T2"][target], -2, 2)) if self.mode != "refine" else float(rng.uniform(-2, 2))
        if self.mode == "refine":
            for _ in range(20):                                           # start must be in free space
                if not _inside(self._ref_point()[None], self.g["boxes"])[0]:
                    break
                self.dn, self.a1, self.a2 = float(rng.uniform(1.0, 3.0)), float(rng.uniform(-2, 2)), float(rng.uniform(-2, 2))
        self.drift = np.zeros(3, np.float32)
        if self.wind > 0:
            st = float(rng.uniform(0, self.wind)) if self.wind_random else self.wind
            d = rng.normal(size=3); d /= np.linalg.norm(d) + 1e-8
            self.w_strength, self.w_bias, self.w_gust = st, (WIND_BIAS_MAX * st * d).astype(np.float32), np.zeros(3, np.float32)
        self.s = self._ref_quality(clip=False)          # shaping potential (unclipped)
        self.r_t = 0

    def _ref_point(self):
        t = self.target
        return self.C[t] + self.dn * self.Nrm[t] + self.a1 * self.g["T1"][t] + self.a2 * self.g["T2"][t]

    def _ref_quality(self, blur=0.0, clip=True):
        """View quality of the close-up. clip=False gives the raw score, used as the shaping POTENTIAL:
        far / oblique starts have a raw score < 0, and a clipped potential would be flat there (no signal)."""
        t = self.target
        v = self.C[t] - self._ref_point()
        dist = np.linalg.norm(v)
        cos_inc = float((-v / max(dist, 1e-9)) @ self.Nrm[t])
        raw = quality_score(dist, cos_inc) - blur
        return float(np.clip(raw, 0, 1)) if clip else float(min(raw, 1.0))

    def refine_obs(self):
        horizon = MAX_STEPS["refine"] if self.mode == "refine" else REFINE_K
        o = [(self.dn - 0.25) / 3.25, self.a1 / 2, self.a2 / 2, self.cell_u()[self.target], max(self.battery, 0),
             max(0.0, 1 - self.r_t / horizon)] + list(np.clip(self.drift / 0.1, -1, 1))
        return np.clip(np.array(o, np.float32), -1, 1)

    def _refine_step(self, a):
        a = np.clip(np.asarray(a, np.float32), -1, 1)
        move = 0.2 * a                                        # max 0.2 m per step on each axis
        blur = 0.0
        if self.wind > 0:
            rng = self.np_random
            self.w_gust = ((1 - WIND_GUST_THETA) * self.w_gust + WIND_GUST_SIGMA * self.w_strength * rng.normal(size=3)).astype(np.float32)
            cmd = move.copy()
            move = move * (1 + ACT_NOISE * self.w_strength * rng.normal(size=3)) + self.w_bias + self.w_gust
            self.drift = (move - cmd).astype(np.float32)
            blur = BLUR_K * float(np.linalg.norm(move))
        old = (self.dn, self.a1, self.a2)
        self.dn = float(np.clip(self.dn + move[0], 0.25, 3.5))
        self.a1 = float(np.clip(self.a1 + move[1], -2, 2))
        self.a2 = float(np.clip(self.a2 + move[2], -2, 2))
        crash = bool(_inside(self._ref_point()[None], self.g["boxes"])[0])
        if crash:
            self.dn, self.a1, self.a2 = old
        self.battery -= self.cost_refine
        self.r_t += 1
        u_prev, s_prev = self.cell_u()[self.target], self.s
        self.s = self._ref_quality(clip=False)
        p = self._ref_point()
        visible = not _segment_blocked(p[None, None], (self.C[self.target] + 0.02 * self.Nrm[self.target])[None, None],
                                       self.g["boxes"])[0, 0]
        if visible:
            q = int(np.floor(4 * self._ref_quality(blur) + 0.5))
            self.best_q[self.target] = max(self.best_q[self.target], min(q, N_Q - 1))
        u_new = self.cell_u()[self.target]
        success = bool(self.best_q[self.target] == N_Q - 1)
        r = (W_UNC_B * (u_prev - u_new) - ACT_PEN_B * float(np.linalg.norm(a))
             + SHAPE_B * (GAMMA_SHAPE * self.s - s_prev) + SUCCESS_B * success - 0.5 * crash)
        return r, success

    def _snap_after_refine(self):
        p = self._ref_point()
        free = np.linalg.norm(self.lat - p, axis=1)
        self.pos = int(np.argmin(free))
        self.dir = int(np.argmax(DIRS @ (self.C[self.target] - self.lat[self.pos])))

    # ---------------------------------------------------------------- Agent C
    def _candidates(self):
        return np.nonzero((self.Q[self.pos] >= 0).any(0))[0]

    def _most_uncertain_in_view(self):
        cand = self._candidates()
        if len(cand) == 0:
            cand = self._footprint() if len(self._footprint()) else np.arange(self.P)
        u = self.cell_u()
        return int(cand[np.argmax(u[cand])])

    def sup_obs(self):
        m = self.metrics()
        dist = np.linalg.norm(self.lat[self.pos] - self.lat[self.base]) / np.linalg.norm(self.span)
        cand = self._candidates()
        u = self.cell_u()[cand] if len(cand) else np.zeros(1)
        return np.array([max(self.battery, 0), m["coverage"], m["mean_uncertainty"],
                         m["defects_found"] / max(m["defects_total"], 1), min(1, dist), min(1, self.t / self.max_steps),
                         float(u.max()), float(u.mean())], np.float32)

    # ---------------------------------------------------------------- gym API
    def _obs(self):
        return {"navigate": self.nav_obs, "refine": self.refine_obs}.get(self.mode, self.sup_obs)()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._new_world()
        self._observe()
        if self.mode == "refine":
            tgt = int(self.np_random.integers(self.P))
            self.best_q[tgt] = max(self.best_q[tgt], int(self.np_random.integers(1, 3)))
            self._refine_start(tgt)
        for p in (self.nav_policy, self.refine_policy):
            if hasattr(p, "reset") and self.mode in ("supervise", "full"):
                p.reset()
        return self._obs(), self.metrics()

    def step(self, action):
        terminated, oob, success = False, False, False
        self.t += 1
        if self.mode == "navigate":
            r, oob = self._nav_step(action)
            if self._nav_success():
                r += SUCCESS_BONUS_A + BATTERY_BONUS_A * max(self.battery, 0)
                terminated = success = True
            elif self.battery <= 0:
                terminated = True
        elif self.mode == "refine":
            r, success = self._refine_step(action)
            terminated = success
            if not terminated and self.t >= self.max_steps:
                r += TIMEOUT_B
        else:
            m0, bat0, iou0 = self.metrics(), self.battery, self._iou_sum()
            a = int(action)
            if a == 0:
                for _ in range(EXPLORE_K):
                    self._nav_step(self.nav_policy(self.nav_obs()))
                    if self.battery <= 0:
                        break
            elif a == 1:
                self._refine_start(self._most_uncertain_in_view())
                for _ in range(REFINE_K):
                    _, ok = self._refine_step(self.refine_policy(self.refine_obs()))
                    if ok or self.battery <= 0:
                        break
                self._snap_after_refine()
            else:
                dist = np.abs(self.lat[self.pos] - self.lat[self.base]).sum()
                self.battery -= self.cost_move * dist
                self.pos = self.base
                terminated = True
            m1 = self.metrics()
            r = W_DEF_C * (m1["defects_found"] - m0["defects_found"]) - W_ENERGY_C * (bat0 - self.battery)
            if self.sup_reward == "quality":
                r += W_IOU_C * (self._iou_sum() - iou0) - W_FP_C * max(0, m1["false_positives"] - m0["false_positives"])
                if a == 2 and self.battery > 0:
                    r += W_RET_C * m1["miou"]
            if self.battery <= 0:
                r += FAIL_C
                terminated = True
            success = terminated and self.battery > 0 and a == 2
        truncated = (not terminated) and self.t >= self.max_steps
        if truncated and self.mode in ("supervise", "full"):
            r += FAIL_C                    # mission time limit reached without returning home = failed mission
        info = self.metrics()
        info["out_of_bounds"], info["success"] = bool(oob), bool(success)
        return self._obs(), float(r), terminated, truncated, info

    def render(self):
        p = self.lat[self.pos]
        m = self.metrics()
        return (f"UAV at {p} camera {DIR_NAMES[self.dir]} | coverage {m['coverage']:.2f} "
                f"mean u {m['mean_uncertainty']:.3f} battery {self.battery:.2f}")


NAV_DIM = 6 + 6 + 6 + 3 + 6 + 3 + 6
