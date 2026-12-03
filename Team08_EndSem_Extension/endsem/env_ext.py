"""
Team 08 - END-SEM extension of the shared environment.

InspectionEnvX is a *parametrised* copy of uav_inspection/env/inspection_env.py (design contract v1.1).
With default arguments it reproduces the Part I environment step-for-step (checked by
endsem/tests/test_endsem.py::test_default_matches_part1), so every Part I model and number stays valid.

New knobs (all off by default):

  height, width, defect_ratio      E5  generalisation: unseen bridge sizes / defect densities.
                                       Agent A's observation stays 118-D (local 7x7 window + 2x4 block
                                       summary via adaptive pooling) so the Part I DQN runs zero-shot.
                                       Battery costs and step limits scale with bridge area.
  p_real, success_unc_schedule     E2  curriculum from the analytic to the real-image (DeepCrack) detector:
                                       each episode uses real-image uncertainty with probability p_real.
  wind                             E4  wind + gusts for Agent B (refine): constant per-episode drift +
                                       Ornstein-Uhlenbeck gusts + actuation noise + motion blur.
                                       Adds 3 observation values (measured drift), so obs is 9-D.
  sup_reward="quality", sup_obs_ext E3  quality-aware supervisor reward (pays for segmentation quality, not
  refine_radius=2                      only for first detections), Refine targets the most uncertain cell in the
                                       5x5 neighbourhood (the UAV flies over to it), and 2 extra supervisor
                                       observations (max / mean uncertainty of that neighbourhood), obs 8-D.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from . import _uav_path  # noqa: F401  (puts uav_inspection/ on sys.path)
from env.inspection_env import (  # Part I constants are imported, never redefined
    N_Q, ALT_RADIUS, ALT_Q, MOVES, BASE, COST_MOVE, COST_ALT, COST_REFINE, DEFECT_RATIO,
    U_DEFECT, U_CLEAN, P_DETECT, P_FALSE, IOU_DEF,
    W_UNC, STEP_PEN, REVISIT_PEN, OOB_PEN, SUCCESS_BONUS_A, BATTERY_BONUS_A,
    W_UNC_B, ACT_PEN_B, SHAPE_B, SUCCESS_B, TIMEOUT_B, GAMMA_SHAPE,
    W_DEF_C, W_ENERGY_C, FAIL_C, VIEW_R, NAV_OBS_DIM, MAX_STEPS, EXPLORE_K, REFINE_K,
)

H0, W0 = 8, 16                    # Part I bridge size (reference for scaling)
BLK_R, BLK_C = 2, 4               # Agent A block summary is always 2 x 4 blocks

# ---- E4 wind model (refine) ----
WIND_BIAS_MAX = 0.20              # max constant drift per step (in normalised d / angle / lateral units)
WIND_GUST_SIGMA = 0.04            # OU gust std at full wind strength
WIND_GUST_THETA = 0.3             # OU mean reversion
ACT_NOISE = 0.15                  # multiplicative actuation noise at full wind strength
BLUR_K = 1.0                      # view quality lost per unit of net UAV motion in the step (motion blur)

# ---- E3 quality-aware supervisor reward ----
W_IOU_C = 1.5                     # reward per unit of summed IoU gain over defective cells
W_FP_C = 0.5                      # penalty per new false positive
W_RET_C = 5.0                     # safe-return bonus x final mIoU


def _pool(a, nr, nc):
    """Adaptive mean pooling of a 2-D array into an (nr, nc) grid (exact reshape when divisible)."""
    h, w = a.shape
    if h % nr == 0 and w % nc == 0:
        return a.reshape(nr, h // nr, nc, w // nc).mean(axis=(1, 3))
    rb = np.linspace(0, h, nr + 1).round().astype(int)
    cb = np.linspace(0, w, nc + 1).round().astype(int)
    return np.array([[a[rb[i]:rb[i + 1], cb[j]:cb[j + 1]].mean() for j in range(nc)] for i in range(nr)])


class InspectionEnvX(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, mode="navigate", detector="analytic", cache_path=None,
                 nav_policy=None, refine_policy=None,
                 success_cov=0.95, success_unc=None, render_mode=None,
                 # ---- end-sem knobs ----
                 height=H0, width=W0, defect_ratio=DEFECT_RATIO, size_choices=None, ratio_range=None,
                 p_real=None, wind=0.0, wind_random=True,
                 sup_reward="default", sup_obs_ext=False, refine_obs_len=None, refine_radius=None,
                 w_iou=W_IOU_C):
        assert mode in MAX_STEPS, f"mode must be one of {list(MAX_STEPS)}"
        assert detector in ("analytic", "learned", "mixed")
        self.mode, self.detector = mode, detector
        self.render_mode = render_mode
        self.success_cov = success_cov
        self.alt_q_analytic = ALT_Q
        self.success_unc_analytic = 0.32
        self.size_choices = size_choices            # e.g. [(6,12),(8,16),(10,20)] -> random per episode
        self.ratio_range = ratio_range              # e.g. (0.1, 0.3) -> random per episode
        self.defect_ratio = defect_ratio
        self.p_real = (1.0 if detector == "learned" else 0.0) if p_real is None else float(p_real)
        self.wind, self.wind_random = float(wind), wind_random
        self.sup_reward, self.sup_obs_ext = sup_reward, sup_obs_ext
        self.refine_radius = refine_radius          # E3: None = Part I (most uncertain cell in the footprint)
        self.w_iou = w_iou                          # E3: weight of the segmentation-quality (IoU) reward
        self.refine_obs_len = refine_obs_len        # 6 -> drop wind sensors (to run Part I PPO under wind)
        self._set_size(height, width)

        self.has_cache = False
        self.alt_q_real, self.success_unc_real = ALT_Q, 0.32
        if detector in ("learned", "mixed"):
            self._load_cache(cache_path)
        self.success_unc_fixed = success_unc        # explicit value always wins
        self._use_real = self.p_real >= 1.0
        self._apply_detector_settings()

        if mode == "navigate":
            self.observation_space = spaces.Box(0.0, 1.0, (NAV_OBS_DIM,), np.float32)
            self.action_space = spaces.Discrete(6)
        elif mode == "refine":
            n = self._refine_dim()
            lo = np.array([0, -1, -1, 0, 0, 0, -1, -1, -1], np.float32)[:n]
            self.observation_space = spaces.Box(lo, np.ones(n, np.float32))
            self.action_space = spaces.Box(-1.0, 1.0, (3,), np.float32)
        else:
            self.observation_space = spaces.Box(0.0, 1.0, (8 if sup_obs_ext else 6,), np.float32)
            self.action_space = spaces.Discrete(3)
            from env.baselines import ApproachRefiner
            from .baselines_ext import RasterNavX
            if mode == "full":
                assert nav_policy is not None and refine_policy is not None, \
                    "full mode needs trained nav_policy and refine_policy"
            self.nav_policy = nav_policy or RasterNavX(altitude=1, env=self)
            self.refine_policy = refine_policy or ApproachRefiner()

    # ------------------------------------------------------------------ setup helpers
    def _refine_dim(self):
        if self.refine_obs_len is not None:
            return self.refine_obs_len
        return 9 if self.wind > 0 else 6

    def _set_size(self, h, w):
        self.H, self.W = int(h), int(w)
        self.N = self.H * self.W
        self.scale = self.N / (H0 * W0)                       # bigger bridge -> bigger battery and time budget
        self.max_steps = MAX_STEPS[self.mode] if self.mode == "refine" else int(round(MAX_STEPS[self.mode] * self.scale))
        self.cost_move, self.cost_alt = COST_MOVE / self.scale, COST_ALT / self.scale
        self.cost_refine = COST_REFINE / self.scale

    def _load_cache(self, path):
        assert path is not None, "detector='learned' / 'mixed' needs cache_path"
        c = np.load(path)
        for k in ("u", "pdef", "iou", "is_defect"):
            assert k in c, f"cache missing key '{k}'"
        self.c_u = c["u"].astype(np.float32)
        self.c_pdef = c["pdef"].astype(bool)
        self.c_iou = c["iou"].astype(np.float32)
        isd = c["is_defect"].astype(bool)
        self.def_pool, self.clean_pool = np.where(isd)[0], np.where(~isd)[0]
        if "success_unc" in c:
            self.success_unc_real = float(c["success_unc"])
        if "alt_q" in c:
            self.alt_q_real = tuple(int(v) for v in c["alt_q"])
        self.has_cache = True

    def _apply_detector_settings(self):
        real = self._use_real
        self.alt_q = self.alt_q_real if real else self.alt_q_analytic
        if real:
            cur = getattr(self, "success_unc_real_cur", None)
            self.success_unc = self.success_unc_real if cur is None else cur
        else:
            self.success_unc = self.success_unc_analytic
        if self.success_unc_fixed is not None:
            self.success_unc = float(self.success_unc_fixed)

    def set_p_real(self, p):
        """Curriculum hook (E2): called by the training callback."""
        self.p_real = float(np.clip(p, 0.0, 1.0))

    def set_size_choices(self, choices):
        """Curriculum hook (E2 size curriculum): bridge sizes to sample from at the next reset."""
        self.size_choices = [tuple(c) for c in choices] if choices else None
        if not self.size_choices:
            self._set_size(H0, W0)

    def set_success_unc(self, value):
        """Curriculum hook (E2): success threshold for REAL-image episodes (None = calibrated cache value).
        Analytic episodes keep their Part I threshold of 0.32."""
        self.success_unc_real_cur = value
        self._apply_detector_settings()

    # ------------------------------------------------------------------ world
    def _new_world(self):
        rng = self.np_random
        if self.size_choices:
            h, w = self.size_choices[int(rng.integers(len(self.size_choices)))]
            self._set_size(h, w)
        ratio = float(rng.uniform(*self.ratio_range)) if self.ratio_range else self.defect_ratio
        # detector choice for this episode (E2 curriculum). Part I path (p_real 0 or 1) draws no extra random numbers.
        if 0.0 < self.p_real < 1.0:
            self._use_real = bool(rng.random() < self.p_real)
        else:
            self._use_real = self.p_real >= 1.0
        self._apply_detector_settings()

        N = self.N
        n_def = int(round(ratio * N))
        self.defect = np.zeros(N, bool)
        self.defect[rng.choice(N, n_def, replace=False)] = True

        if not self._use_real:
            base = np.where(self.defect[:, None], U_DEFECT, U_CLEAN) + rng.normal(0, 0.03, (N, N_Q))
            self.u_tab = np.minimum.accumulate(np.clip(base, 0.01, 1.0), axis=1)
            r = rng.random((N, N_Q))
            self.pdef_tab = np.where(self.defect[:, None], r < P_DETECT, r < P_FALSE)
            self.iou_tab = np.where(self.defect[:, None],
                                    np.clip(IOU_DEF + rng.normal(0, 0.05, (N, N_Q)), 0, 1), 0.0)
        else:
            pid = np.empty(N, int)
            pid[self.defect] = rng.choice(self.def_pool, n_def, replace=len(self.def_pool) < n_def)
            pid[~self.defect] = rng.choice(self.clean_pool, N - n_def, replace=len(self.clean_pool) < N - n_def)
            self.patch_id = pid
            self.u_tab, self.pdef_tab, self.iou_tab = self.c_u[pid], self.c_pdef[pid], self.c_iou[pid]

        self.best_q = np.full(N, -1, int)
        self.pos, self.alt = list(BASE), 0
        self.battery, self.t = 1.0, 0

    def _idx(self, r, c):
        return r * self.W + c

    def cell_u(self):
        seen = self.best_q >= 0
        return np.where(seen, self.u_tab[np.arange(self.N), np.clip(self.best_q, 0, None)], 1.0)

    def _footprint(self):
        rad = ALT_RADIUS[self.alt]
        r0, c0 = self.pos
        return [self._idx(r, c) for r in range(max(0, r0 - rad), min(self.H, r0 + rad + 1))
                for c in range(max(0, c0 - rad), min(self.W, c0 + rad + 1))]

    def _observe(self):
        q = self.alt_q[self.alt]
        u_before = self.cell_u()
        cells = self._footprint()
        new = int(np.sum(self.best_q[cells] < 0))
        self.best_q[cells] = np.maximum(self.best_q[cells], q)
        du = float(np.sum(u_before[cells] - self.cell_u()[cells]))
        return new, du

    def metrics(self):
        N = self.N
        seen = self.best_q >= 0
        q = np.clip(self.best_q, 0, None)
        det = self.pdef_tab[np.arange(N), q] & seen
        iou = np.where(seen, self.iou_tab[np.arange(N), q], 0.0)
        return {
            "coverage": float(seen.mean()),
            "mean_uncertainty": float(self.cell_u().mean()),
            "defects_found": int(np.sum(det & self.defect)),
            "false_positives": int(np.sum(det & ~self.defect)),
            "defects_total": int(self.defect.sum()),
            "miou": float(iou[self.defect].mean()) if self.defect.any() else 0.0,
            "energy_used": float(1.0 - self.battery),
            "steps": int(self.t),
            "out_of_bounds": False,
            "success": False,
            "real_detector": bool(self._use_real),
            "bridge": f"{self.H}x{self.W}",
        }

    def _iou_sum(self):
        q = np.clip(self.best_q, 0, None)
        iou = np.where(self.best_q >= 0, self.iou_tab[np.arange(self.N), q], 0.0)
        return float(iou[self.defect].sum())

    def _nav_success(self):
        m = self.metrics()
        return m["coverage"] >= self.success_cov and m["mean_uncertainty"] <= self.success_unc

    # ------------------------------------------------------------------ Agent A core
    def nav_obs(self):
        H, W = self.H, self.W
        visited = (self.best_q >= 0).reshape(H, W).astype(np.float32)
        u = self.cell_u().reshape(H, W).astype(np.float32)
        pv = np.pad(visited, VIEW_R, constant_values=1.0)
        pu = np.pad(u, VIEW_R, constant_values=0.0)
        r, c = self.pos
        win_v = pv[r:r + 2 * VIEW_R + 1, c:c + 2 * VIEW_R + 1].ravel()
        win_u = pu[r:r + 2 * VIEW_R + 1, c:c + 2 * VIEW_R + 1].ravel()
        blk_v = _pool(visited, BLK_R, BLK_C).ravel()
        blk_u = _pool(u, BLK_R, BLK_C).ravel()
        tail = [r / (H - 1), c / (W - 1), self.alt / 2.0, max(self.battery, 0.0)]
        return np.concatenate([win_v, win_u, blk_v, blk_u, tail]).astype(np.float32)

    def _nav_step(self, a):
        a, oob = int(a), False
        if a < 4:
            dr, dc = MOVES[a]
            nr, nc = self.pos[0] + dr, self.pos[1] + dc
            if 0 <= nr < self.H and 0 <= nc < self.W:
                self.pos = [nr, nc]
            else:
                oob = True
            self.battery -= self.cost_move
        else:
            na = self.alt - 1 if a == 4 else self.alt + 1
            if 0 <= na <= 2:
                self.alt = na
            else:
                oob = True
            self.battery -= self.cost_alt
        new, du = self._observe()
        revisit = new == 0 and du < 1e-6
        r = W_UNC * du / self.scale - STEP_PEN - REVISIT_PEN * revisit - OOB_PEN * oob
        return r, oob

    # ------------------------------------------------------------------ Agent B core (+ E4 wind)
    def _refine_start(self, target):
        rng = self.np_random
        self.target = target
        self.d = float(rng.uniform(0.5, 1.0))
        self.th = float(rng.uniform(-1, 1))
        self.lat = float(rng.uniform(-1, 1))
        self.drift = np.zeros(3, np.float32)
        if self.wind > 0:
            strength = float(rng.uniform(0, self.wind)) if self.wind_random else self.wind
            direction = rng.normal(size=3)
            direction /= np.linalg.norm(direction) + 1e-8
            self.w_strength = strength
            self.w_bias = (WIND_BIAS_MAX * strength * direction).astype(np.float32)
            self.w_gust = np.zeros(3, np.float32)
        self.s = self._quality()
        self.r_t = 0

    def _quality(self, blur=0.0):
        return float(np.clip(1 - 0.6 * self.d - 0.4 * abs(self.th) - 0.3 * abs(self.lat) - blur, 0, 1))

    def refine_obs(self):
        u = self.cell_u()[self.target]
        horizon = MAX_STEPS["refine"] if self.mode == "refine" else REFINE_K
        base = [self.d, self.th, self.lat, u, max(self.battery, 0.0), max(0.0, 1 - self.r_t / horizon)]
        if self._refine_dim() > 6:
            base += list(np.clip(self.drift / 0.1, -1, 1))          # measured drift (IMU / odometry)
        return np.array(base, np.float32)

    def _refine_step(self, a):
        a = np.clip(np.asarray(a, np.float32), -1, 1)
        rng = self.np_random
        move = 0.2 * a
        blur = 0.0
        if self.wind > 0:
            st = self.w_strength
            self.w_gust = ((1 - WIND_GUST_THETA) * self.w_gust
                           + WIND_GUST_SIGMA * st * rng.normal(size=3)).astype(np.float32)
            noise = 1 + ACT_NOISE * st * rng.normal(size=3)
            commanded = move.copy()
            move = move * noise + self.w_bias + self.w_gust
            self.drift = (move - commanded).astype(np.float32)         # what the IMU measures
            blur = BLUR_K * float(np.linalg.norm(move))                # net motion during capture -> motion blur
        self.d = float(np.clip(self.d + move[0], 0, 1))
        self.th = float(np.clip(self.th + move[1], -1, 1))
        self.lat = float(np.clip(self.lat + move[2], -1, 1))
        self.battery -= self.cost_refine
        self.r_t += 1
        u_prev = self.cell_u()[self.target]
        s_prev = self.s
        self.s = self._quality()                     # geometric quality (used for shaping)
        q = int(round(4 * self._quality(blur)))      # captured image quality includes motion blur
        self.best_q[self.target] = max(self.best_q[self.target], q)
        u_new = self.cell_u()[self.target]
        success = bool(self.best_q[self.target] == N_Q - 1)
        r = (W_UNC_B * (u_prev - u_new) - ACT_PEN_B * float(np.linalg.norm(a))
             + SHAPE_B * (GAMMA_SHAPE * self.s - s_prev) + SUCCESS_B * success)
        return r, success

    # ------------------------------------------------------------------ Agent C helpers
    def sup_obs(self):
        m = self.metrics()
        dist = abs(self.pos[0] - BASE[0]) + abs(self.pos[1] - BASE[1])
        o = [max(self.battery, 0.0), m["coverage"], m["mean_uncertainty"],
             m["defects_found"] / max(m["defects_total"], 1),
             dist / (self.H + self.W - 2), min(1.0, self.t / self.max_steps)]
        if self.sup_obs_ext:
            u = self.cell_u()[self._neighbourhood()]
            o += [float(u.max()), float(u.mean())]
        return np.array(o, np.float32)

    def _neighbourhood(self):
        """E3: cells within `refine_radius` of the UAV (Part I: the camera footprint)."""
        if self.refine_radius is None:
            return self._footprint()
        rad = self.refine_radius
        r0, c0 = self.pos
        return [self._idx(r, c) for r in range(max(0, r0 - rad), min(self.H, r0 + rad + 1))
                for c in range(max(0, c0 - rad), min(self.W, c0 + rad + 1))]

    def _most_uncertain_in_view(self):
        cells = self._neighbourhood()
        u = self.cell_u()
        return max(cells, key=lambda i: u[i])

    # ------------------------------------------------------------------ gym API
    def _obs(self):
        if self.mode == "navigate":
            return self.nav_obs()
        if self.mode == "refine":
            return self.refine_obs()
        return self.sup_obs()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._new_world()
        self._observe()
        if self.mode == "refine":
            tgt = int(self.np_random.integers(self.N))
            self.best_q[tgt] = max(self.best_q[tgt], int(self.np_random.integers(1, 3)))
            self._refine_start(tgt)
        if self.mode in ("supervise", "full"):
            for p in (self.nav_policy, self.refine_policy):
                if hasattr(p, "reset"):
                    p.reset()
        return self._obs(), self.metrics()

    def step(self, action):
        terminated, oob, success = False, False, False

        if self.mode == "navigate":
            self.t += 1
            r, oob = self._nav_step(action)
            if self._nav_success():
                r += SUCCESS_BONUS_A + BATTERY_BONUS_A * max(self.battery, 0.0)
                terminated = success = True
            elif self.battery <= 0:
                terminated = True

        elif self.mode == "refine":
            self.t += 1
            r, success = self._refine_step(action)
            terminated = success
            if not terminated and self.t >= self.max_steps:
                r += TIMEOUT_B

        else:  # supervise / full
            self.t += 1
            m0, bat0, iou0 = self.metrics(), self.battery, self._iou_sum()
            a = int(action)
            if a == 0:
                for _ in range(EXPLORE_K):
                    self._nav_step(self.nav_policy(self.nav_obs()))
                    if self.battery <= 0:
                        break
            elif a == 1:
                tgt = self._most_uncertain_in_view()
                if self.refine_radius is not None:                 # E3: fly over to the target cell first
                    tr, tc = divmod(tgt, self.W)
                    self.battery -= self.cost_move * (abs(tr - self.pos[0]) + abs(tc - self.pos[1]))
                    self.pos = [tr, tc]
                self._refine_start(tgt)
                for _ in range(REFINE_K):
                    _, ok = self._refine_step(self.refine_policy(self.refine_obs()))
                    if ok or self.battery <= 0:
                        break
            else:
                dist = abs(self.pos[0] - BASE[0]) + abs(self.pos[1] - BASE[1])
                self.battery -= self.cost_move * dist
                self.pos = list(BASE)
                terminated = True
            m1 = self.metrics()
            r = W_DEF_C * (m1["defects_found"] - m0["defects_found"]) - W_ENERGY_C * (bat0 - self.battery)
            if self.sup_reward == "quality":                              # E3
                r += self.w_iou * (self._iou_sum() - iou0)
                r -= W_FP_C * max(0, m1["false_positives"] - m0["false_positives"])
                if a == 2 and self.battery > 0:
                    r += W_RET_C * m1["miou"]
            if self.battery <= 0:
                r += FAIL_C
                terminated = True
            success = terminated and self.battery > 0 and a == 2

        truncated = (not terminated) and self.t >= self.max_steps
        info = self.metrics()
        info["out_of_bounds"], info["success"] = bool(oob), bool(success)
        return self._obs(), float(r), terminated, truncated, info

    def render(self):
        u = self.cell_u().reshape(self.H, self.W)
        rows = []
        for r in range(self.H):
            row = ""
            for c in range(self.W):
                if [r, c] == self.pos:
                    row += "U"
                elif self.best_q[self._idx(r, c)] < 0:
                    row += "."
                else:
                    row += str(min(9, int(u[r, c] * 10)))
            rows.append(row)
        return "\n".join(rows) + f"\nalt={['high','mid','low'][self.alt]} battery={self.battery:.2f}"
