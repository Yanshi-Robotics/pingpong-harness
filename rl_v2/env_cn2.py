"""V2 MuJoCo Gymnasium environment for 5 V SO-101 + YINHE CN-2 CS (118.0 g) direct-grasp balancing.

Key differences from frozen upstream `balance/sim/env.py`:
  - Uses Real2Sim-calibrated `real2sim/assets/scene_cn2_direct_grasp.xml` (5 V STS3215 SysID gains,
    physical mid-handle oblique seating IoU=0.8965, low-torque `Q_READY_V2` = 0.750 Nm).
  - Online zero-recompile physically clamped 6-DoF Grasp-Pose DR pivoted at the jaw clamp center
    `CLAMP_PIVOT_M = [5.5, -5.0, -78.0] mm` (dx +-2.5 mm jaw flex, dy +-4.0 mm seating, dz +-15 mm depth,
    pitch/yaw +-6 deg swinging blade center +-21 mm, roll +-5 deg) plus Ready-Pose variation DR.
  - Real measured transport dead-time DR [0, 3] steps (0-100 ms ON TOP of M2 5 V servo lag ~100-133 ms)
    with `act_hist = 4` (34-D obs).
  - 5 V actuator gain & torque-ceiling DR [0.876, 1.348] N*m (covers both 65% safety limit & voltage sag)
    and software wrist_flex soft stop [-90, +85] deg matching `real2sim/gripper_guard.py`.
  - Deadzone posture regularization (+-10 deg free zone) so posture penalty never suppresses +-8 deg grasp-tilt leveling.

Blade frame convention (shared identically across env, Poly2Mapper, EstimatorV2, and run_real_v2.py):
  - Origin: `blade_center` site on top of the red rubber.
  - `u` (+Y_paddle): lateral across blade width (+left in wrist image -> -u_img).
  - `w` (+X_paddle): handle-to-tip depth (+far tip -> -v_img).
  - `n` (+Z_paddle): red-rubber outward normal (resting 40 mm ball center sits at h = +0.020 m).
"""
from __future__ import annotations

import colorsys
import json
import math
import os
import sys
from pathlib import Path

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

REPO_ROOT = Path(__file__).resolve().parent.parent
SCENE_V2 = REPO_ROOT / "real2sim" / "assets" / "scene_cn2_direct_grasp.xml"
CN2_CONFIG = REPO_ROOT / "configs" / "cn2_paddle_default.json"
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]

# Blade effective radius for normalization (CN-2 CS width = 148.4 mm -> R = 74.2 mm)
BLADE_RADIUS_M = 0.074
BALL_RADIUS_M = 0.020
# Exact measured CN-2 CS red-rubber contour in blade_center frame (u_lateral_mm, w_depth_mm):
# Upper half (w >= 0) is a ~72 mm circular arc; lower half (w in [-71.5, 0]) widens into rounded
# near-handle shoulders reaching r = 85..91 mm! Shared by raycast, FSM bounds, and V3 edge training.
_CN2_RUBBER_W_MM = np.array(
    [-71.5, -65.0, -55.0, -45.0, -35.0, -25.0, -15.0, -5.0, 5.0, 15.0, 25.0, 35.0, 45.0, 55.0, 65.0, 71.5],
    dtype=np.float64,
)
_CN2_RUBBER_HALF_U_MM = np.array(
    [56.5, 63.5, 69.0, 72.0, 73.5, 74.1, 74.2, 73.8, 73.1, 71.5, 68.8, 64.8, 58.6, 50.2, 37.6, 0.0],
    dtype=np.float64,
)


def cn2_blade_half_u_mm(w_mm: float, margin_mm: float = 0.0) -> float:
    """Return CN-2 red-rubber half-width |u|_max (mm) at blade depth w_mm (clamped with optional margin)."""
    w_lo = float(_CN2_RUBBER_W_MM[0]) - float(margin_mm)
    w_hi = float(_CN2_RUBBER_W_MM[-1]) + float(margin_mm)
    if w_mm < w_lo or w_mm > w_hi:
        return -1.0
    w_clamped = float(np.clip(w_mm, float(_CN2_RUBBER_W_MM[0]), float(_CN2_RUBBER_W_MM[-1])))
    base_u = float(np.interp(w_clamped, _CN2_RUBBER_W_MM, _CN2_RUBBER_HALF_U_MM))
    return base_u + float(margin_mm)


def point_on_cn2_blade_mm(u_mm: float, w_mm: float, margin_mm: float = 0.0) -> bool:
    """Return True iff blade-frame point (u_mm, w_mm) lies inside the true CN-2 red-rubber contour."""
    half_u = cn2_blade_half_u_mm(float(w_mm), margin_mm=float(margin_mm))
    return half_u >= 0.0 and abs(float(u_mm)) <= half_u
# Physical jaw-clamp pivot in gripper frame (where SO-101 jaws grip the CN-2 CS mid-handle)
CLAMP_PIVOT_M = np.array([0.0055, -0.005, -0.078], dtype=np.float64)
GRIPPER_CLAMPED_RAD = 0.18  # ~10.3 deg: snug visual contact on 26 mm wooden handle

# Overhead red-rubber vision error model (calibrated against measured 0.78 x 0.84 mm Poly2 MAE + glare margins)
# Expressed in normalized blade units (/ R): [u_lateral, w_depth]
BN_BIAS_V2 = np.array([0.003, 0.0045], dtype=np.float64) / BLADE_RADIUS_M   # ~3-4.5 mm per-episode calibration bias
BN_OU_V2 = np.array([0.0015, 0.0025], dtype=np.float64) / BLADE_RADIUS_M    # ~1.5-2.5 mm slow drift
BN_WHITE_V2 = np.array([0.0006, 0.0009], dtype=np.float64) / BLADE_RADIUS_M # ~0.6-0.9 mm per-frame jitter (matches Poly2 MAE)
BN_A = float(np.exp(-1.0 / 60.0))
FD_ALPHA = 0.5


def _rot_xyz_quat(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    """Intrinsic XYZ Euler (deg) -> MuJoCo quaternion [w, x, y, z]."""
    rx, ry, rz = np.deg2rad([rx_deg, ry_deg, rz_deg]) * 0.5
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    return np.array(
        [
            cx * cy * cz - sx * sy * sz,
            sx * cy * cz + cx * sy * sz,
            cx * sy * cz - sx * cy * sz,
            cx * cy * sz + sx * sy * cz,
        ],
        dtype=np.float64,
    )


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


class FdVelV2:
    """Bounce-parallax-safe smoothed finite-difference ball velocity shared by training, eval, and hardware.

    Key physical principle:
      - Rolling ball motion on a 75 mm blade stays within <= ~12 mm/frame (~0.36 m/s).
      - Monocular wrist-cam bounce parallax spikes +w by +15..+50 mm on upward lift and drops
        sharply on landing, which otherwise injects huge fake vertical-bounce velocity impulses.
      - Rejecting upward +w parallax spikes, zeroing fake landing -vw crashes, and dividing across
        missed occlusion frames keeps settled rolling identical while damping bounces cleanly.
    """

    def __init__(
        self,
        blade_radius: float = BLADE_RADIUS_M,
        dt: float = 1.0 / 30.0,
        alpha: float = FD_ALPHA,
        max_dw_up: float = 0.12,
        max_dw_dn: float = 0.22,
        max_v: float = 0.95,
    ):
        self.blade_radius = float(blade_radius)
        self.dt = float(max(1e-4, dt))
        self.k = self.blade_radius / self.dt / 0.5  # maps delta(pos/R) -> vel / (0.5 m/s) at nominal dt
        self.alpha = float(alpha)
        self.max_dw_up = float(max_dw_up)
        self.max_dw_dn = float(max_dw_dn)
        self.max_v = float(max_v)
        self.reset()

    def reset(self) -> None:
        self.p: np.ndarray | None = None
        self.v = np.zeros(2, dtype=np.float64)
        self._missed = 0
        self._bounce_cool = 0

    def update(self, p_norm: np.ndarray, visible: bool = True, *, dt: float | None = None) -> np.ndarray:
        """Update with normalized `[u/R, w/R]` and optional elapsed fresh-frame `dt` (seconds).

        When `dt` is provided (e.g. `dt_vis = k_gap * dt_ctrl` or fresh camera timestamp delta),
        velocity and monocular parallax rate gates scale by `dt` so 15 Hz skipped duplicate frames
        NEVER double estimated ball speed or trigger false bounce-parallax clamps.
        """
        if not visible:
            self._missed += 1
            if self.p is None:
                return np.zeros(4, dtype=np.float64)
            self.v = 0.70 * self.v
            return np.r_[self.p, self.v]
        p = np.asarray(p_norm, dtype=np.float64).copy()
        if self.p is not None:
            if dt is not None and math.isfinite(float(dt)) and float(dt) > 1e-4:
                dt_eff = float(np.clip(dt, 0.004, 0.50))
                gap = max(0.25, dt_eff / self.dt)
                k_over_gap = self.blade_radius / dt_eff / 0.5
            else:
                gap = float(self._missed + 1)
                k_over_gap = self.k / gap
            dp = p - self.p
            dw_rate = float(dp[1]) / gap
            if dw_rate > self.max_dw_up:
                # Rising vertical bounce parallax spike: tightly clamp +w jump and damp fake +vw
                p[1] = self.p[1] + self.max_dw_up * gap * 0.45
                self._bounce_cool = 3
                raw_v = np.array([np.clip(dp[0] * k_over_gap, -self.max_v, self.max_v), 0.0], dtype=np.float64)
                self.v = 0.55 * self.v + 0.45 * raw_v
            elif dw_rate < -self.max_dw_dn:
                # Falling back onto rubber from parallax apex: accept true lower w without fake -vw crash
                self._bounce_cool = 2
                raw_v = np.array([np.clip(dp[0] * k_over_gap, -self.max_v, self.max_v), 0.0], dtype=np.float64)
                self.v = 0.50 * self.v + 0.50 * raw_v
            else:
                raw_v = np.clip(dp * k_over_gap, -self.max_v, self.max_v)
                if self._bounce_cool > 0:
                    raw_v[1] *= 0.35
                    self._bounce_cool -= 1
                self.v = (1.0 - self.alpha) * self.v + self.alpha * raw_v
        self.p = p.copy()
        self._missed = 0
        return np.r_[self.p, self.v]


def load_nominal_ready_q_rad(config_path: Path = CN2_CONFIG) -> np.ndarray:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if "q_ready_v2" in cfg and "q_ready_v2_deg" in cfg["q_ready_v2"]:
        return np.deg2rad(np.asarray(cfg["q_ready_v2"]["q_ready_v2_deg"], dtype=np.float64))
    return np.deg2rad(np.array([0.0, -64.47, 16.0, 72.63, -85.89], dtype=np.float64))


class CN2DirectGraspEnv(gym.Env):
    """5 V SO-101 + YINHE CN-2 CS direct-grasp balancing environment."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(
        self,
        obs_mode: str = "controller",
        image_hw: tuple[int, int] = (240, 320),
        max_steps: int = 300,  # 10 s @ 30 Hz
        action_scale: float = 0.04,  # rad/step at |a|=1
        domain_rand: bool = True,
        dr_scale: float = 1.0,  # curriculum scalar in [0, 1]
        min_latency: int = 0,  # pure transport dead-time ON TOP of M2 5V servo lag (~100-133 ms)
        max_latency: int = 3,  # 0..3 steps (0-100 ms transport -> 100-233 ms total camera-to-blade lag)
        act_hist: int = 4,  # covers 3-step transport + servo phase lag -> 14 + 5*4 = 34-D obs
        home_penalty: float = 0.04,
        home_deadzone_deg: float = 10.0,  # free zone for +-8 deg grasp-tilt leveling!
        ball_noise: float = 1.0,
        ball_drop_prob: float = 0.03,
        ball_start_radius: float = 0.025,
        ball_start_speed: float = 0.04,
        ready_pose_rand_deg: float = 6.0,  # simulates teleop-to-ready variation
        success_radius: float = 0.06,
        drop_prob: float = 0.60,  # fraction of DR episodes starting as a vertical drop above rubber
        drop_min_height_m: float = 0.012,  # 12 mm low drop lower bound
        drop_max_height_m: float = 0.120,  # 120 mm low-to-medium vertical drop upper bound
        bounce_dr: bool = True,  # randomize physically passive contact restitution e in [0.0, 0.78]
        parallax_noise: bool = True,  # simulate measured monocular wrist-cam height parallax & occlusion
        fixed_drop_height_m: float | None = None,  # deterministic override for evaluation
        fixed_bounce_solref: tuple[float, float] | None = None,  # deterministic (tc, dr) override
        v3_edge_sim2real: bool = False,  # opt-in V3: full-blade edge recovery + 5V anti-chatter + backlash/sag DR
        v3_quiet_5v: bool = False,  # opt-in V3 quiet-5V shaping: stronger center damping + explicit elbow torque headroom penalty
        grasp_pitch_range_deg: tuple[float, float] | None = None,  # opt-in V4 wide grasp pitch DR relative to nominal 24.17 deg
        grasp_roll_range_deg: tuple[float, float] | None = None,  # opt-in V4 wide grasp roll DR
        fixed_grasp_pitch_deg: float | None = None,  # deterministic relative grasp pitch offset (deg) for wide-grasp eval
        mix_high_margin_ready: bool = False,  # opt-in V4: mix REAL_HIGH_MARGIN_READY_Q_DEG (21 deg margin) with nominal ready
        eval_edge_mode: bool = False,  # deterministic perimeter edge-recovery evaluation spawns (r=45..68 mm + outward roll)
        eval_bg_preset: str | None = None,  # optional named visual background preset when light_model=False
        vis_delay_range: tuple[int, int] = (0, 0),  # opt-in V5: split vision delay (ticks) separate from act_delay
        action_lpf_alpha: float = 1.0,  # opt-in V5: in-env first-order action EMA LPF (1.0 = pass-through)
        qd_ema_alpha: float = 1.0,  # opt-in V5: EMA smoothing on joint velocity qd obs (1.0 = raw qvel)
        backlash_deg_range: tuple[float, float] = (0.0, 0.0),  # opt-in V5: explicit gear backlash hysteresis DR (deg)
        wrist_2dof_mode: bool = False,  # opt-in V5: freeze q[0:3] at ep_home+sag, route actions to bounded 2-DoF wrist tilt
        residual_pd_scale: float = 0.0,  # opt-in V5: bounded RL residual (rad) atop analytical smooth 2-DoF wrist-tilt PD base
        wrist_tilt_max_deg: float = 10.0,  # opt-in V5: symmetric tilt bound (deg) for 2-DoF / residual wrist modes
        control_space: str = "legacy_joint_5dof",  # V6: "legacy_joint_5dof" | "wrist_2dof_residual" | "wrist_2dof_direct"
        residual_max_deg: float = 4.0,  # V6: max residual tilt authority (deg) atop SmoothWristPDController
        residual_gain: float = 1.0,  # V6: residual authority multiplier in [0, 1]
        lock_latency_dr: bool = False,  # V6: never shrink act/vis latency DR toward 0 when dr_scale < 1
        async_vis_hz_range: tuple[float, float] | None = None,  # V6: 12-30 Hz async camera frame-hold DR
        wrist_frustum_clip: bool = False,  # V6: project 3D ball into wrist camera frustum (y_px < 4 -> vis=0)
        uncalibrated_tilt_deg_range: tuple[float, float] | None = None,  # V6: +-6.5 deg uncalibrated static tilt DR
        back_emf_omega_nl_rad_s: float | None = None,  # V6: 5V brushed-DC torque-speed envelope (e.g. 4.4 rad/s)
        blade_scale_dr_range: tuple[float, float] | None = None,  # V6: detected blade scale ratio DR
        light_model: bool | None = None,
        scene_xml: Path = SCENE_V2,
        config_json: Path = CN2_CONFIG,
        seed: int | None = None,
    ):
        assert obs_mode in ("controller", "image")
        assert control_space in ("legacy_joint_5dof", "wrist_2dof_residual", "wrist_2dof_direct")
        self.obs_mode = obs_mode
        self.control_space = str(control_space)
        self._is_v6_task_space = self.control_space in ("wrist_2dof_residual", "wrist_2dof_direct")
        self.residual_max_deg = float(max(0.0, residual_max_deg))
        self.residual_gain = float(np.clip(residual_gain, 0.0, 1.0))
        self.lock_latency_dr = bool(lock_latency_dr or self._is_v6_task_space)
        self.async_vis_hz_range = (
            None
            if async_vis_hz_range is None
            else (max(5.0, float(async_vis_hz_range[0])), max(5.0, float(async_vis_hz_range[1])))
        )
        self.wrist_frustum_clip = bool(wrist_frustum_clip)
        self.uncalibrated_tilt_deg_range = (
            None
            if uncalibrated_tilt_deg_range is None
            else (float(uncalibrated_tilt_deg_range[0]), float(uncalibrated_tilt_deg_range[1]))
        )
        self.back_emf_omega_nl_rad_s = (
            None if back_emf_omega_nl_rad_s is None else float(max(0.2, back_emf_omega_nl_rad_s))
        )
        self.blade_scale_dr_range = (
            None if blade_scale_dr_range is None else (float(blade_scale_dr_range[0]), float(blade_scale_dr_range[1]))
        )
        self.image_hw = image_hw
        self.max_steps = int(max_steps)
        self.action_scale = float(action_scale)
        self.domain_rand = bool(domain_rand)
        self.dr_scale = float(np.clip(dr_scale, 0.0, 1.0))
        self.min_latency = int(min_latency)
        self.max_latency = int(max_latency)
        self.act_hist = int(act_hist)
        self.home_penalty = float(home_penalty)
        self.home_deadzone_rad = float(np.deg2rad(home_deadzone_deg))
        self.ball_noise = float(ball_noise)
        self.ball_drop_prob = float(ball_drop_prob)
        self.ball_start_radius = float(ball_start_radius)
        self.ball_start_speed = float(ball_start_speed)
        self.ready_pose_rand_deg = float(ready_pose_rand_deg)
        self.success_radius = float(success_radius)
        self.drop_prob = float(np.clip(drop_prob, 0.0, 1.0))
        self.drop_min_height_m = float(max(0.002, drop_min_height_m))
        self.drop_max_height_m = float(max(0.003, drop_max_height_m))
        self.bounce_dr = bool(bounce_dr)
        self.parallax_noise = bool(parallax_noise)
        self.fixed_drop_height_m = None if fixed_drop_height_m is None else float(fixed_drop_height_m)
        self.fixed_bounce_solref = None if fixed_bounce_solref is None else (float(fixed_bounce_solref[0]), float(fixed_bounce_solref[1]))
        self.v3_edge_sim2real = bool(v3_edge_sim2real)
        self.v3_quiet_5v = bool(v3_quiet_5v)
        self.grasp_pitch_range_deg = (
            None if grasp_pitch_range_deg is None else (float(grasp_pitch_range_deg[0]), float(grasp_pitch_range_deg[1]))
        )
        self.grasp_roll_range_deg = (
            None if grasp_roll_range_deg is None else (float(grasp_roll_range_deg[0]), float(grasp_roll_range_deg[1]))
        )
        self.fixed_grasp_pitch_deg = None if fixed_grasp_pitch_deg is None else float(fixed_grasp_pitch_deg)
        self.mix_high_margin_ready = bool(mix_high_margin_ready)
        self.eval_edge_mode = bool(eval_edge_mode)
        self.eval_bg_preset = None if eval_bg_preset is None else str(eval_bg_preset)
        v_lo, v_hi = max(0, int(vis_delay_range[0])), max(0, int(vis_delay_range[1]))
        self.vis_delay_range = (min(v_lo, v_hi), max(v_lo, v_hi))
        self.action_lpf_alpha = float(np.clip(action_lpf_alpha, 1e-3, 1.0))
        self.qd_ema_alpha = float(np.clip(qd_ema_alpha, 1e-3, 1.0))
        b_lo, b_hi = max(0.0, float(backlash_deg_range[0])), max(0.0, float(backlash_deg_range[1]))
        self.backlash_deg_range = (min(b_lo, b_hi), max(b_lo, b_hi))
        self.wrist_2dof_mode = bool(wrist_2dof_mode)
        self.residual_pd_scale = float(max(0.0, residual_pd_scale))
        self.wrist_tilt_max_rad = math.radians(float(max(1.0, wrist_tilt_max_deg)))
        self.rng = np.random.default_rng(seed)

        self.nominal_home_q = load_nominal_ready_q_rad(config_json)
        self._high_margin_home_q = np.deg2rad(np.array([0.0, -68.0, 38.0, 64.0, -78.0], dtype=np.float64))
        self.ep_home_q = self.nominal_home_q.copy()

        use_light = (obs_mode == "controller") if light_model is None else bool(light_model)
        self.m = self._load_model(scene_xml, light=use_light)
        if float(self.m.opt.timestep) > 1.0 / 480.0 + 1e-6:
            self.m.opt.timestep = 1.0 / 480.0
        self.n_substeps = max(1, int(round((1.0 / 30.0) / float(self.m.opt.timestep))))
        self.d = mujoco.MjData(self.m)

        m = self.m
        self.q_adr = np.array([m.joint(j).qposadr[0] for j in ARM_JOINTS], dtype=np.int32)
        self.v_adr = np.array([m.joint(j).dofadr[0] for j in ARM_JOINTS], dtype=np.int32)
        self.act_ids = np.array([m.actuator(j).id for j in ARM_JOINTS], dtype=np.int32)
        self.grip_qadr = int(m.joint("gripper").qposadr[0])
        self.grip_act = int(m.actuator("gripper").id)
        self.ball_qadr = int(m.joint("ball_joint").qposadr[0])
        self.ball_vadr = int(m.joint("ball_joint").dofadr[0])
        self.ball_body = int(m.body("ball").id)
        self.ball_geom = int(m.geom("ball_geom").id)
        self.paddle_body = int(m.body("paddle").id)
        self.blade_geom = int(m.geom("paddle_blade").id)
        self.blade_site = int(m.site("blade_center").id)
        self.desk_geom = int(m.geom("desk").id)
        self.cam_id = int(m.camera("wrist").id)
        self.blade_radius = BLADE_RADIUS_M
        self.ball_radius = BALL_RADIUS_M

        jids = [m.joint(j).id for j in ARM_JOINTS]
        self.q_lo = m.jnt_range[jids, 0].copy()
        self.q_hi = m.jnt_range[jids, 1].copy()
        # Enforce software wrist_flex soft stop [-90, +85] deg matching real2sim/gripper_guard.py
        self.q_lo[3] = max(self.q_lo[3], math.radians(-90.0))
        self.q_hi[3] = min(self.q_hi[3], math.radians(85.0))

        self._nominal = {
            "paddle_pos": m.body_pos[self.paddle_body].copy(),
            "paddle_quat": m.body_quat[self.paddle_body].copy(),
            "paddle_mass": float(m.body_mass[self.paddle_body]),
            "paddle_inertia": m.body_inertia[self.paddle_body].copy(),
            "cam_pos": m.cam_pos[self.cam_id].copy(),
            "cam_quat": m.cam_quat[self.cam_id].copy(),
            "cam_fovy": float(m.cam_fovy[self.cam_id]),
            "ball_rgba": m.geom_rgba[self.ball_geom].copy(),
            "ball_mass": float(m.body_mass[self.ball_body]),
            "ball_inertia": m.body_inertia[self.ball_body].copy(),
            "ball_fric": m.geom_friction[self.ball_geom].copy(),
            "blade_fric": m.geom_friction[self.blade_geom].copy(),
            "ball_solref": m.geom_solref[self.ball_geom].copy(),
            "blade_solref": m.geom_solref[self.blade_geom].copy(),
            "ball_solimp": m.geom_solimp[self.ball_geom].copy(),
            "blade_solimp": m.geom_solimp[self.blade_geom].copy(),
            "gain": m.actuator_gainprm[self.act_ids, 0].copy(),
            "bias": m.actuator_biasprm[self.act_ids, :3].copy(),
            "frc": m.actuator_forcerange[self.act_ids].copy(),
            "damping": m.dof_damping[self.v_adr].copy(),
            "frictionloss": m.dof_frictionloss[self.v_adr].copy(),
            "headlight_diff": m.vis.headlight.diffuse.copy(),
            "headlight_amb": m.vis.headlight.ambient.copy(),
        }
        self._rubber_mat_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, "cn2_rubber_mat")
        self._rubber_rgba_nom = m.mat_rgba[self._rubber_mat_id].copy() if self._rubber_mat_id >= 0 else None

        self._renderer: mujoco.Renderer | None = None
        h, w = image_hw
        self.act_dim = 2 if self._is_v6_task_space else 5
        self.obs_dim = 20 if self._is_v6_task_space else (14 + 5 * self.act_hist)
        self.critic_obs_dim = 32
        if obs_mode == "controller":
            self.observation_space = spaces.Box(-np.inf, np.inf, (self.obs_dim,), np.float32)
        else:
            self.observation_space = spaces.Dict({"image": spaces.Box(0, 255, (h, w, 3), np.uint8)})
        self.action_space = spaces.Box(-1.0, 1.0, (self.act_dim,), np.float32)

        self._fd = FdVelV2(blade_radius=self.blade_radius)
        self._ball_obs = np.zeros(4, dtype=np.float64)
        self._hist = np.zeros((self.act_hist, 5), dtype=np.float64)
        self._q_target = self.nominal_home_q.copy()
        self._prev_action = np.zeros(self.act_dim, dtype=np.float64)
        self._prev_raw_action = np.zeros(self.act_dim, dtype=np.float64)
        self._delay_buf: list[np.ndarray] = []
        self._q_cmd_delay_buf: list[np.ndarray] = []
        self._action_delay = min_latency
        self._vis_delay = self.vis_delay_range[0]
        self._vis_delay_buf: list[tuple[np.ndarray, bool, int]] = []
        self._vis_seq_counter: int = 1
        self._last_ingested_seq: int | None = None
        self._ticks_since_fresh_vis: int = 0
        self._ep_vis_hz: float = 30.0
        self._vis_phase_acc: float = 0.0
        self._last_cam_sample: tuple[np.ndarray, bool, int] = (np.zeros(2, dtype=np.float64), True, 1)
        self._last_seen_packet: tuple[np.ndarray, bool, int] = (np.zeros(2, dtype=np.float64), True, 1)
        self._ep_blade_scale_ratio: float = 1.0
        self._q_believed_home = self.nominal_home_q.copy()
        self._q_true_home = self.nominal_home_q.copy()
        self._v6_smooth_ctrl: Any = None
        self._a_lpf = np.zeros(self.act_dim, dtype=np.float64)
        self._qd_ema = np.zeros(5, dtype=np.float64)
        self._q_home_target = self.nominal_home_q.copy()
        self._wrist_tilt_pinv = np.array([[0.0, -1.0], [-1.0, 0.0]], dtype=np.float64)
        self._dq_pd_lpf = np.zeros(2, dtype=np.float64)
        self._img_aug = (1.0, 0.0, 0.0)
        self._glare_blob: tuple[float, float, float, float] | None = None
        self._grasp_tilt_deg = 0.0
        self._torque_cap_nm = 1.348
        self._base_torque_cap_nm = 1.348
        self._deadband_rad = 0.0
        self._q_cmd_applied = self.nominal_home_q.copy()
        self._rail_sag_gain = 0.0
        self._edge_occl_left = 0
        self._bn: dict = {}
        self.t = 0
        self._elbow_sat_steps = 0
        self._wrist_clip_steps = 0
        self._settled_last_90 = 0
        self._last_90_ticks = 0
        self._settled_act_delta_sq = 0.0
        self._settled_act_norm_sq = 0.0
        self._settled_act_ticks = 0
        self._init_drop_height_m = 0.003
        self._peak_bounce_gap_m = 0.0
        self._first_contact_seen = False

    @staticmethod
    def _load_model(scene_xml: Path, light: bool) -> mujoco.MjModel:
        if not light:
            return mujoco.MjModel.from_xml_path(str(scene_xml))
        spec = mujoco.MjSpec.from_file(str(scene_xml))
        # Drop pure visual geoms & unused meshes/materials for fast CPU stepping (>10k RL-steps/s/core)
        for g in [g for g in spec.geoms if g.contype == 0 and g.conaffinity == 0 and g.group != 3]:
            spec.delete(g)
        used_meshes = {g.meshname for g in spec.geoms if g.meshname}
        for mesh in [x for x in spec.meshes if (x.name or Path(x.file).stem) not in used_meshes]:
            spec.delete(mesh)
        for g in spec.geoms:
            g.material = ""
        for mat in list(spec.materials):
            spec.delete(mat)
        for tex in list(spec.textures):
            spec.delete(tex)
        return spec.compile()

    def set_dr_scale(self, scale: float) -> None:
        self.dr_scale = float(np.clip(scale, 0.0, 1.0))

    def blade_frame(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (center, normal_n, lateral_u, depth_w) in world frame.
        Site `blade_center` axes: +X = butt->tip (depth w), +Y = left (lateral u), +Z = rubber normal (n)."""
        c = self.d.site_xpos[self.blade_site].copy()
        R = self.d.site_xmat[self.blade_site].reshape(3, 3)
        w_axis = R[:, 0].copy()  # butt -> tip
        u_axis = R[:, 1].copy()  # lateral left
        n_axis = R[:, 2].copy()  # outward rubber normal
        return c, n_axis, u_axis, w_axis

    def ball_in_blade(self) -> tuple[float, float, float, float]:
        """Return (u_lateral_m, w_depth_m, h_above_rubber_m, world_speed_mps)."""
        c, n, u, w = self.blade_frame()
        rel = self.d.xpos[self.ball_body] - c
        vel = self.d.qvel[self.ball_vadr : self.ball_vadr + 3]
        return float(rel @ u), float(rel @ w), float(rel @ n), float(np.linalg.norm(vel))

    def _restore_nominal(self) -> None:
        m, n = self.m, self._nominal
        m.body_pos[self.paddle_body] = n["paddle_pos"]
        m.body_quat[self.paddle_body] = n["paddle_quat"]
        m.body_mass[self.paddle_body] = n["paddle_mass"]
        m.body_inertia[self.paddle_body] = n["paddle_inertia"]
        m.cam_pos[self.cam_id] = n["cam_pos"]
        m.cam_quat[self.cam_id] = n["cam_quat"]
        m.cam_fovy[self.cam_id] = n["cam_fovy"]
        m.geom_rgba[self.ball_geom] = n["ball_rgba"]
        m.body_mass[self.ball_body] = n["ball_mass"]
        m.body_inertia[self.ball_body] = n["ball_inertia"]
        m.geom_friction[self.ball_geom] = n["ball_fric"]
        m.geom_friction[self.blade_geom] = n["blade_fric"]
        m.geom_solref[self.ball_geom] = n["ball_solref"]
        m.geom_solref[self.blade_geom] = n["blade_solref"]
        m.geom_solimp[self.ball_geom] = n["ball_solimp"]
        m.geom_solimp[self.blade_geom] = n["blade_solimp"]
        m.actuator_gainprm[self.act_ids, 0] = n["gain"]
        m.actuator_biasprm[self.act_ids, :3] = n["bias"]
        m.actuator_forcerange[self.act_ids] = n["frc"]
        m.dof_damping[self.v_adr] = n["damping"]
        m.dof_frictionloss[self.v_adr] = n["frictionloss"]
        self._grasp_tilt_deg = 0.0
        self._torque_cap_nm = 1.348

    def _randomize(self) -> None:
        m, n, r, s = self.m, self._nominal, self.rng, self.dr_scale
        self._restore_nominal()
        if s <= 0.0:
            self._action_delay = self.min_latency
            self._vis_delay = self.vis_delay_range[0]
            self._deadband_rad = math.radians(self.backlash_deg_range[0]) if self.backlash_deg_range[1] > 0.0 else 0.0
            self._rail_sag_gain = 0.0
            return

        # 1. Physically Clamped 6-DoF Grasp-Pose DR (pivoted at actual jaw clamp CLAMP_PIVOT_M!)
        # Physical SO-101 jaw constraints: handle stays clamped between fixed & moving jaws:
        #   dx +-2.5 mm (jaw taper/flex), dy +-4.0 mm (seating height), dz +-15 mm (grasp depth),
        #   pitch/yaw +-6 deg (swings blade center ~+-21 mm laterally!), roll +-5 deg.
        dx = r.uniform(-0.0025, 0.0025) * s
        dy = r.uniform(-0.004, 0.004) * s
        dz = r.uniform(-0.015, 0.015) * s
        if self.fixed_grasp_pitch_deg is not None:
            pitch_d = float(self.fixed_grasp_pitch_deg)
        elif self.grasp_pitch_range_deg is not None:
            pitch_d = float(r.uniform(self.grasp_pitch_range_deg[0], self.grasp_pitch_range_deg[1]) * s)
        else:
            pitch_d = float(r.uniform(-6.0, 6.0) * s)
        yaw_d = float(r.uniform(-6.0, 6.0) * s)
        if self.grasp_roll_range_deg is not None:
            roll_d = float(r.uniform(self.grasp_roll_range_deg[0], self.grasp_roll_range_deg[1]) * s)
        else:
            roll_d = float(r.uniform(-5.0, 5.0) * s)
        q_delta = _rot_xyz_quat(pitch_d, yaw_d, roll_d)
        R_delta = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(R_delta, q_delta)
        R_delta = R_delta.reshape(3, 3)
        m.body_pos[self.paddle_body] = CLAMP_PIVOT_M + R_delta @ (n["paddle_pos"] - CLAMP_PIVOT_M) + np.array([dx, dy, dz])
        m.body_quat[self.paddle_body] = _quat_mul(q_delta, n["paddle_quat"])
        self._grasp_tilt_deg = float(math.hypot(pitch_d, roll_d))
        self._grasp_pitch_d_deg = float(pitch_d)
        self._grasp_roll_d_deg = float(roll_d)

        # Paddle mass/inertia +-5%
        pm_scale = 1.0 + r.uniform(-0.05, 0.05) * s
        m.body_mass[self.paddle_body] = n["paddle_mass"] * pm_scale
        m.body_inertia[self.paddle_body] = n["paddle_inertia"] * pm_scale

        # 2. 5 V STS3215 Actuator DR (gain, damping, friction, torque ceiling [0.876, 1.348] N*m)
        kp = n["gain"] * r.uniform(1.0 - 0.30 * s, 1.0 + 0.30 * s, 5)
        kv = -n["bias"][:, 2] * r.uniform(1.0 - 0.35 * s, 1.0 + 0.35 * s, 5)
        m.actuator_gainprm[self.act_ids, 0] = kp
        m.actuator_biasprm[self.act_ids, 1] = -kp
        m.actuator_biasprm[self.act_ids, 2] = -kv
        m.dof_damping[self.v_adr] = n["damping"] * r.uniform(1.0 - 0.30 * s, 1.0 + 0.30 * s, 5)
        m.dof_frictionloss[self.v_adr] = n["frictionloss"] * r.uniform(1.0 - 0.35 * s, 1.0 + 0.35 * s, 5)
        # Torque ceiling interpolates down to 0.876 Nm (65% safety limit + 5V brownout margin)
        tau_lo = 1.348 - (1.348 - 0.876) * s
        tau_cap = float(r.uniform(tau_lo, 1.348))
        m.actuator_forcerange[self.act_ids, 0] = -tau_cap
        m.actuator_forcerange[self.act_ids, 1] = tau_cap
        self._torque_cap_nm = tau_cap
        self._base_torque_cap_nm = tau_cap
        if self.backlash_deg_range[1] > 0.0:
            b_lo, b_hi = self.backlash_deg_range
            if abs(b_hi - b_lo) <= 1e-9:
                self._deadband_rad = math.radians(b_lo)
            else:
                self._deadband_rad = math.radians(float(r.uniform(b_lo, b_hi) * s))
            self._rail_sag_gain = float(r.uniform(0.0, 0.06) * s) if self.v3_edge_sim2real else 0.0
        elif self.v3_edge_sim2real:
            # Real STS3215 gear backlash / static deadband DR (0..0.35 deg = 1-4 ticks) + bounded 5V rail sag DR (<=6%)
            self._deadband_rad = math.radians(float(r.uniform(0.0, 0.35) * s))
            self._rail_sag_gain = float(r.uniform(0.0, 0.06) * s)
        else:
            self._deadband_rad = 0.0
            self._rail_sag_gain = 0.0

        # 3. Latency DR (locked at full physical range when lock_latency_dr=True; split vis_delay independent of act_delay)
        if self.lock_latency_dr:
            eff_min = self.min_latency
            eff_max = max(eff_min, self.max_latency)
        else:
            eff_min = int(round(self.min_latency * s))
            eff_max = max(eff_min, int(round(self.min_latency + (self.max_latency - self.min_latency) * s)))
        self._action_delay = int(r.integers(eff_min, eff_max + 1))
        if self.vis_delay_range[1] > 0:
            v_lo, v_hi = self.vis_delay_range
            if v_lo == v_hi:
                self._vis_delay = v_lo
            elif self.lock_latency_dr:
                self._vis_delay = int(r.integers(v_lo, v_hi + 1))
            else:
                eff_vlo = int(round(v_lo * s))
                eff_vhi = max(eff_vlo, int(round(v_lo + (v_hi - v_lo) * s)))
                self._vis_delay = int(r.integers(eff_vlo, eff_vhi + 1))
        else:
            self._vis_delay = 0

        # 4. Ball mass, surface friction & physically passive contact restitution DR (e in [0.00, 0.78])
        bm = 1.0 + r.uniform(-0.15, 0.15) * s
        m.body_mass[self.ball_body] = n["ball_mass"] * bm
        m.body_inertia[self.ball_body] = n["ball_inertia"] * bm
        m.geom_friction[self.ball_geom] = n["ball_fric"] * np.array([1.0 + r.uniform(-0.4, 0.4) * s, 1.0, 1.0])
        m.geom_friction[self.blade_geom] = n["blade_fric"] * np.array([1.0 + r.uniform(-0.4, 0.4) * s, 1.0, 1.0])
        if self.bounce_dr:
            if r.uniform() < 0.20:
                tc_b, dr_b = 0.006, float(r.uniform(0.65, 1.0))
            else:
                tc_b = float(r.uniform(0.009, 0.012))
                dr_lo = 0.24 - 0.09 * s  # covers real bounce right from warm-start (0.17 @ s=0.8 -> 0.15 @ s=1.0)
                dr_b = float(r.uniform(max(0.15, dr_lo), 0.36))
            solimp_b = np.array([0.95, 0.99, 0.0005, 0.5, 2.0], dtype=np.float64)
            m.geom_solref[self.ball_geom] = [tc_b, dr_b]
            m.geom_solref[self.blade_geom] = [tc_b, dr_b]
            m.geom_solimp[self.ball_geom] = solimp_b
            m.geom_solimp[self.blade_geom] = solimp_b

        # 5. Visual DR (camera mount, FOV, lighting, rubber shade, background)
        m.cam_pos[self.cam_id] = n["cam_pos"] + r.uniform(-0.004, 0.004, 3) * s
        dq = np.zeros(4, dtype=np.float64)
        axis = r.normal(size=3)
        axis /= max(np.linalg.norm(axis), 1e-6)
        mujoco.mju_axisAngle2Quat(dq, axis, math.radians(float(r.uniform(0.0, 2.5) * s)))
        mujoco.mju_mulQuat(m.cam_quat[self.cam_id], n["cam_quat"], dq)
        m.cam_fovy[self.cam_id] = n["cam_fovy"] + float(r.uniform(-4.0, 4.0) * s)
        m.vis.headlight.diffuse[:] = n["headlight_diff"] * r.uniform(1.0 - 0.35 * s, 1.0 + 0.25 * s)
        m.vis.headlight.ambient[:] = n["headlight_amb"] * r.uniform(1.0 - 0.35 * s, 1.0 + 0.35 * s)
        rgba_b = n["ball_rgba"].copy()
        rgba_b[:3] = np.clip(rgba_b[:3] * r.uniform(0.88, 1.05, 3), 0.0, 1.0)
        m.geom_rgba[self.ball_geom] = rgba_b
        if self._rubber_mat_id >= 0 and self._rubber_rgba_nom is not None:
            rr = self._rubber_rgba_nom.copy()
            rr[0] = float(np.clip(rr[0] * r.uniform(0.82, 1.08), 0.65, 1.0))
            rr[1] = float(np.clip(rr[1] * r.uniform(0.70, 1.35), 0.04, 0.24))
            rr[2] = float(np.clip(rr[2] * r.uniform(0.70, 1.35), 0.04, 0.22))
            m.mat_rgba[self._rubber_mat_id] = rr
        self._img_aug = (
            float(r.uniform(1.0 - 0.18 * s, 1.0 + 0.18 * s)),
            float(r.uniform(-16.0 * s, 16.0 * s)),
            float(r.uniform(0.0, 4.5 * s)),
        )
        # Optional simulated mild specular glare patch on upper image (30% of visual episodes)
        if self.obs_mode == "image" and r.uniform() < 0.30 * s:
            self._glare_blob = (float(r.uniform(0.25, 0.75)), float(r.uniform(0.08, 0.32)), float(r.uniform(0.04, 0.10)), float(r.uniform(15.0, 38.0) * s))
        else:
            self._glare_blob = None
        if self.obs_mode == "image" and m.ntex > 0:
            self._randomize_desk_texture()

    def _randomize_desk_texture(self) -> None:
        m, r = self.m, self.rng
        tid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_TEXTURE, "desk_grid")
        if tid < 0:
            tid = 0
        h, w = int(m.tex_height[tid]), int(m.tex_width[tid])
        if h <= 0 or w <= 0 or h == 6 * w:
            return
        c1 = np.array(colorsys.hsv_to_rgb(r.uniform(), r.uniform(0.05, 0.65), r.uniform(0.18, 0.80)))
        c2 = np.clip(c1 + r.uniform(-0.14, 0.14, 3), 0.05, 0.90)
        yy, xx = np.mgrid[0:h, 0:w]
        n_cells = int(r.integers(2, 14))
        mix = (((yy * n_cells // h) + (xx * n_cells // w)) % 2).astype(np.float32)[..., None]
        img = c1 * (1.0 - mix) + c2 * mix
        adr = int(m.tex_adr[tid])
        nch = int(m.tex_nchannel[tid])
        if nch == 3:
            m.tex_data[adr : adr + h * w * 3] = (np.clip(img, 0.0, 1.0) * 255).astype(np.uint8).reshape(-1)
        if self._renderer is not None:
            try:
                if hasattr(self._renderer, "_gl_context") and self._renderer._gl_context is not None:
                    self._renderer._gl_context.make_current()
                mujoco.mjr_uploadTexture(m, self._renderer._mjr_context, tid)
            except Exception:
                pass

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if self.domain_rand:
            self._randomize()
        else:
            self._restore_nominal()
            self._action_delay = self.min_latency
            self._vis_delay = self.vis_delay_range[0]
            self._base_torque_cap_nm = self._torque_cap_nm
            self._deadband_rad = math.radians(self.backlash_deg_range[0]) if self.backlash_deg_range[1] > 0.0 else 0.0
            self._rail_sag_gain = 0.0

        if self.eval_bg_preset is not None and self.obs_mode == "image" and self.m.ntex > 0:
            from rl_v2.visual_backgrounds import apply_background_preset

            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.m, height=self.image_hw[0], width=self.image_hw[1])
            apply_background_preset(self.m, self.eval_bg_preset, renderers=(self._renderer,), rng=self.rng)

        if self.fixed_bounce_solref is not None:
            solimp_b = np.array([0.95, 0.99, 0.0005, 0.5, 2.0], dtype=np.float64)
            self.m.geom_solref[self.ball_geom] = list(self.fixed_bounce_solref)
            self.m.geom_solref[self.blade_geom] = list(self.fixed_bounce_solref)
            self.m.geom_solimp[self.ball_geom] = solimp_b
            self.m.geom_solimp[self.blade_geom] = solimp_b

        m, d, r = self.m, self.d, self.rng
        mujoco.mj_resetData(m, d)

        # Sample Ready-Pose variation around nominal Q_READY_V2 (matches teleop-to-ready workflow!)
        # When wide-grasp DR or mix_high_margin_ready is active, also level the episode home pose for the sampled grasp pitch!
        base_home = self.nominal_home_q.copy()
        if self.mix_high_margin_ready and self.domain_rand and self.dr_scale > 0.0 and float(r.uniform()) < 0.55:
            base_home = self._high_margin_home_q.copy()
        # Apply deterministic fixed_grasp_pitch_deg even when domain_rand=False (for clean wide-grasp eval)
        if (not self.domain_rand) and self.fixed_grasp_pitch_deg is not None:
            pitch_d = float(self.fixed_grasp_pitch_deg)
            q_delta = _rot_xyz_quat(pitch_d, 0.0, 0.0)
            R_delta = np.zeros(9, dtype=np.float64)
            mujoco.mju_quat2Mat(R_delta, q_delta)
            R_delta = R_delta.reshape(3, 3)
            m.body_pos[self.paddle_body] = CLAMP_PIVOT_M + R_delta @ (self._nominal["paddle_pos"] - CLAMP_PIVOT_M)
            m.body_quat[self.paddle_body] = _quat_mul(q_delta, self._nominal["paddle_quat"])
            self._grasp_pitch_d_deg = pitch_d
            self._grasp_roll_d_deg = 0.0
            self._grasp_tilt_deg = abs(pitch_d)
        elif not self.domain_rand:
            self._grasp_pitch_d_deg = 0.0
            self._grasp_roll_d_deg = 0.0

        # Whenever wide-grasp DR, mix_high_margin_ready, or fixed_grasp_pitch_deg is active,
        # level base_home in BOTH pitch AND roll (using 5-DoF load-sharing when wrist_flex nears +77 deg),
        # matching the operator's Level Trim & Save workflow before adding residual +-2.5 deg Prepare tilt!
        need_base_level = (
            self.mix_high_margin_ready
            or (self.grasp_pitch_range_deg is not None)
            or (self.grasp_roll_range_deg is not None)
            or (self.fixed_grasp_pitch_deg is not None)
        )
        if need_base_level:
            wf_max_safe = self.q_hi[3] - math.radians(8.0)
            wf_min_safe = self.q_lo[3] + math.radians(10.0)
            for _ in range(3):
                d.qpos[self.q_adr] = base_home
                d.qpos[self.grip_qadr] = GRIPPER_CLAMPED_RAD
                mujoco.mj_forward(m, d)
                _, n_b, u_b, w_b = self.blade_frame()
                cur_pitch_err = math.atan2(float(w_b[2]), float(n_b[2]))
                cur_roll_err = math.atan2(float(u_b[2]), float(n_b[2]))
                wf_try = base_home[3] + cur_pitch_err
                if wf_min_safe <= wf_try <= wf_max_safe:
                    base_home[3] = float(wf_try)
                elif wf_try > wf_max_safe:
                    overflow = wf_try - wf_max_safe
                    base_home[3] = float(wf_max_safe)
                    base_home[2] = float(np.clip(base_home[2] + overflow * 1.15, self.q_lo[2] + 0.12, self.q_hi[2] - 0.12))
                    base_home[1] = float(np.clip(base_home[1] - overflow * 0.15, self.q_lo[1] + 0.12, self.q_hi[1] - 0.12))
                else:
                    underflow = wf_min_safe - wf_try
                    base_home[3] = float(wf_min_safe)
                    base_home[2] = float(np.clip(base_home[2] - underflow * 1.15, self.q_lo[2] + 0.12, self.q_hi[2] - 0.12))
                    base_home[1] = float(np.clip(base_home[1] + underflow * 0.15, self.q_lo[1] + 0.12, self.q_hi[1] - 0.12))
                # Wrist roll sign: +wrist_roll rotates +u_b downward (-Z), so +cur_roll_err levels +u_b[2]
                base_home[4] = float(np.clip(base_home[4] + cur_roll_err, self.q_lo[4] + 0.12, self.q_hi[4] - 0.12))

        if self.domain_rand and (self.ready_pose_rand_deg > 0.0 or self.v3_edge_sim2real) and self.dr_scale > 0.0:
            s = self.dr_scale
            if self.v3_edge_sim2real:
                # Wider teleop ready-pose envelope matched to auto-leveled Prepare: pan +-18 deg, lift/elbow +-8 deg, tilt +-2.5 deg
                rp_pan = math.radians(18.0 * s)
                rp_arm = math.radians(min(max(self.ready_pose_rand_deg, 8.0), 10.0) * s)
                tilt_rad = math.radians(2.5 * s)
            else:
                rp_pan = math.radians(self.ready_pose_rand_deg * s)
                rp_arm = rp_pan
                tilt_rad = 0.055 * s
            d_sl = r.uniform(-rp_arm, rp_arm)
            wf_hi_room = float((self.q_hi[3] - math.radians(7.0)) - base_home[3])
            wf_lo_room = float((self.q_lo[3] + math.radians(10.0)) - base_home[3])
            d_ef = r.uniform(-rp_arm, rp_arm)
            d_wf_raw = -(d_sl + d_ef)
            d_wf = float(np.clip(d_wf_raw, wf_lo_room, wf_hi_room))
            # Adjust d_ef so shoulder_lift + elbow_flex + wrist_flex stays near-level even when d_wf is clamped
            d_ef = -(d_sl + d_wf)
            d_wf = float(np.clip(d_wf + r.uniform(-tilt_rad, tilt_rad), wf_lo_room, wf_hi_room))
            d_wr = float(r.uniform(-tilt_rad, tilt_rad)) if self.v3_edge_sim2real else float(r.uniform(-0.06, 0.06) * s)
            q_ready = base_home + np.array([r.uniform(-rp_pan, rp_pan), d_sl, d_ef, d_wf, d_wr])
            self.ep_home_q = np.clip(q_ready, self.q_lo + 0.08, self.q_hi - 0.08)
        else:
            self.ep_home_q = base_home.copy()

        q0 = np.clip(self.ep_home_q + r.uniform(-0.025, 0.025, 5), self.q_lo, self.q_hi)
        if self.uncalibrated_tilt_deg_range is not None:
            t_lo, t_hi = self.uncalibrated_tilt_deg_range
            t_scale = self.dr_scale if self.domain_rand else 1.0
            uncal_rad = np.deg2rad(r.uniform(t_lo, t_hi, size=2) * t_scale)
            self._q_believed_home = q0.copy()
            q0 = q0.copy()
            q0[3:5] = np.clip(q0[3:5] + uncal_rad, self.q_lo[3:5] + 0.04, self.q_hi[3:5] - 0.04)
        else:
            self._q_believed_home = q0.copy()
        self._q_true_home = q0.copy()
        d.qpos[self.q_adr] = q0
        d.qpos[self.grip_qadr] = GRIPPER_CLAMPED_RAD
        d.ctrl[self.grip_act] = GRIPPER_CLAMPED_RAD
        mujoco.mj_forward(m, d)

        # Add static gravity-sag feed-forward bias to initial target (mirrors real-arm sag calibration!)
        tau_bias = d.qfrc_bias[self.v_adr]
        kp_cur = np.maximum(m.actuator_gainprm[self.act_ids, 0], 1.0)
        q_sag_bias = np.clip(tau_bias / kp_cur, -0.18, 0.18)
        self._q_target = np.clip(q0 + q_sag_bias, self.q_lo, self.q_hi)
        self._q_home_target = self._q_target.copy()
        self._q_cmd_applied = self._q_target.copy()
        d.ctrl[self.act_ids] = self._q_target
        mujoco.mj_forward(m, d)

        # Precompute decoupled 2x2 wrist-tilt Jacobian pseudoinverse at episode home pose (for V5 residual PD base)
        if self.wrist_2dof_mode or self.residual_pd_scale > 0.0:
            _, _, u_j, w_j = self.blade_frame()
            jacp = np.zeros((3, m.nv), dtype=np.float64)
            jacr = np.zeros((3, m.nv), dtype=np.float64)
            mujoco.mj_jacSite(m, d, jacp, jacr, self.blade_site)
            Jr_w = jacr[:, self.v_adr[3:5]]
            ez = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            J_tilt = np.vstack([np.cross(u_j, ez) @ Jr_w, np.cross(w_j, ez) @ Jr_w])
            self._wrist_tilt_pinv = J_tilt.T @ np.linalg.solve(J_tilt @ J_tilt.T + (0.04 ** 2) * np.eye(2), np.eye(2))

        # Spawn white ball: V3 full-blade edge-recovery curriculum OR eval_edge_mode OR V2 gentle/drop spawns
        c, n, u, w = self.blade_frame()
        if self.eval_edge_mode:
            # Deterministic 360-deg full-perimeter edge-recovery benchmark (r=45..68 mm + outward roll 0.03..0.12 m/s)
            u_s_mm, w_s_mm = 55.0, 0.0
            for _ in range(40):
                w_cand = float(r.uniform(-65.0, 62.0))
                hu = cn2_blade_half_u_mm(w_cand, margin_mm=-5.5)
                if hu <= 4.0:
                    continue
                u_cand = float(r.uniform(-hu, hu))
                rad_mm = math.hypot(u_cand, w_cand)
                if 45.0 <= rad_mm <= 72.0:
                    u_s_mm, w_s_mm = u_cand, w_cand
                    break
            u_off_m, w_off_m = u_s_mm * 1e-3, w_s_mm * 1e-3
            h_above_m = float(self.fixed_drop_height_m) if self.fixed_drop_height_m is not None else float(r.uniform(0.002, 0.006))
            is_drop_ep = h_above_m >= 0.012
            rad_n = max(1e-6, math.hypot(u_off_m, w_off_m))
            out_u, out_w = u_off_m / rad_n, w_off_m / rad_n
            tan_u, tan_w = -out_w, out_u
            v_out = float(r.uniform(0.03, 0.12))
            v_tan = float(r.uniform(-0.06, 0.06))
            v_xy = np.array([v_out * out_u + v_tan * tan_u, v_out * out_w + v_tan * tan_w], dtype=np.float64)
        elif self.v3_edge_sim2real and self.fixed_drop_height_m is None:
            # Stratified V3 curriculum: 35% center (0-35 mm) + 40% edge/lower-shoulder (38-68 mm + outward roll) + 25% full-blade drops (12-100 mm)
            z_u = float(r.uniform())
            if z_u < 0.35:
                ang = r.uniform(0.0, 2.0 * math.pi)
                rad = 0.035 * math.sqrt(r.uniform())
                u_off_m, w_off_m = rad * math.cos(ang), rad * math.sin(ang)
                h_above_m = float(r.uniform(0.002, 0.006))
                is_drop_ep = False
                v_xy = r.uniform(-0.05, 0.05, 2)
            elif z_u < 0.75:
                # Edge & lower-shoulder danger zone (interpolates outward max radius smoothly with dr_scale)
                r_lo_mm = 38.0
                r_hi_mm = 56.0 + 14.0 * max(0.25, self.dr_scale)  # up to 70 mm including lower shoulders
                u_s_mm, w_s_mm = 50.0, 0.0
                for _ in range(40):
                    w_cand = float(r.uniform(-66.0, 63.0))
                    hu = cn2_blade_half_u_mm(w_cand, margin_mm=-5.0)
                    if hu <= 4.0:
                        continue
                    u_cand = float(r.uniform(-hu, hu))
                    rad_mm = math.hypot(u_cand, w_cand)
                    if r_lo_mm <= rad_mm <= r_hi_mm:
                        u_s_mm, w_s_mm = u_cand, w_cand
                        break
                u_off_m, w_off_m = u_s_mm * 1e-3, w_s_mm * 1e-3
                h_above_m = float(r.uniform(0.002, 0.008))
                is_drop_ep = False
                rad_n = max(1e-6, math.hypot(u_off_m, w_off_m))
                out_u, out_w = u_off_m / rad_n, w_off_m / rad_n
                tan_u, tan_w = -out_w, out_u
                v_out = float(r.uniform(0.02, 0.06 + 0.08 * self.dr_scale))
                v_tan = float(r.uniform(-0.07, 0.07))
                v_xy = np.array([v_out * out_u + v_tan * tan_u, v_out * out_w + v_tan * tan_w], dtype=np.float64)
            else:
                # Full-blade vertical drops (12..100 mm across r=0..62 mm)
                u_s_mm, w_s_mm = 0.0, 0.0
                for _ in range(30):
                    w_cand = float(r.uniform(-60.0, 58.0))
                    hu = cn2_blade_half_u_mm(w_cand, margin_mm=-7.0)
                    if hu <= 4.0:
                        continue
                    u_cand = float(r.uniform(-hu, hu))
                    if math.hypot(u_cand, w_cand) <= 62.0:
                        u_s_mm, w_s_mm = u_cand, w_cand
                        break
                u_off_m, w_off_m = u_s_mm * 1e-3, w_s_mm * 1e-3
                h_hi = max(self.drop_min_height_m, min(0.100, self.drop_max_height_m) * max(0.45, self.dr_scale))
                h_above_m = float(r.uniform(self.drop_min_height_m, h_hi))
                is_drop_ep = True
                v_xy = r.uniform(-0.06, 0.06, 2)
        else:
            ang = r.uniform(0.0, 2.0 * math.pi)
            max_rad = max(self.ball_start_radius, 0.038 * self.dr_scale) if self.domain_rand else self.ball_start_radius
            rad = max_rad * math.sqrt(r.uniform())
            u_off_m, w_off_m = rad * math.cos(ang), rad * math.sin(ang)
            if self.fixed_drop_height_m is not None:
                h_above_m = float(self.fixed_drop_height_m)
                is_drop_ep = h_above_m >= 0.012
            elif self.domain_rand and self.drop_max_height_m > 0.005 and r.uniform() < self.drop_prob:
                h_hi = max(self.drop_min_height_m, self.drop_max_height_m * max(0.35, self.dr_scale))
                h_above_m = float(r.uniform(self.drop_min_height_m, h_hi))
                is_drop_ep = True
            else:
                h_above_m = float(r.uniform(0.002, 0.008)) if self.domain_rand else 0.003
                is_drop_ep = False
            v_lim = 0.05 if is_drop_ep else self.ball_start_speed
            v_xy = r.uniform(-v_lim, v_lim, 2)
        self._init_drop_height_m = h_above_m

        ball_pos = c + n * (self.ball_radius + h_above_m) + u * u_off_m + w * w_off_m
        d.qpos[self.ball_qadr : self.ball_qadr + 3] = ball_pos
        d.qpos[self.ball_qadr + 3 : self.ball_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        d.qvel[self.ball_vadr : self.ball_vadr + 3] = u * v_xy[0] + w * v_xy[1]
        mujoco.mj_forward(m, d)

        self.t = 0
        self._elbow_sat_steps = 0
        self._wrist_clip_steps = 0
        self._settled_last_90 = 0
        self._last_90_ticks = 0
        self._settled_act_delta_sq = 0.0
        self._settled_act_norm_sq = 0.0
        self._settled_act_ticks = 0
        self._edge_occl_left = 0
        self._peak_bounce_gap_m = 0.0
        self._first_contact_seen = h_above_m <= 0.006
        self._prev_action = np.zeros(self.act_dim, dtype=np.float64)
        self._prev_raw_action = np.zeros(self.act_dim, dtype=np.float64)
        self._a_lpf = np.zeros(self.act_dim, dtype=np.float64)
        self._qd_ema = self.d.qvel[self.v_adr].copy()
        self._dq_pd_lpf = np.zeros(2, dtype=np.float64)
        self._hist = np.zeros((self.act_hist, 5), dtype=np.float64)
        self._delay_buf = [np.zeros(5, dtype=np.float64) for _ in range(self._action_delay)]
        self._q_cmd_delay_buf = [self._q_home_target.copy() for _ in range(self._action_delay)]
        self._fd.reset()
        self._vis_seq_counter = 1
        self._last_ingested_seq = None
        self._ticks_since_fresh_vis = 0
        if self.async_vis_hz_range is not None:
            hz_lo, hz_hi = self.async_vis_hz_range
            self._ep_vis_hz = float(r.uniform(min(hz_lo, hz_hi), max(hz_lo, hz_hi))) if self.domain_rand else float(hz_lo)
        else:
            self._ep_vis_hz = 30.0
        self._vis_phase_acc = 0.0
        if self.blade_scale_dr_range is not None and self.domain_rand and self.dr_scale > 0.0:
            sc_lo, sc_hi = self.blade_scale_dr_range
            self._ep_blade_scale_ratio = float(1.0 + (r.uniform(sc_lo, sc_hi) - 1.0) * self.dr_scale)
        else:
            self._ep_blade_scale_ratio = 1.0

        if self.ball_noise > 0.0:
            k = float(r.uniform(0.5, 1.5) * self.ball_noise * max(0.3, self.dr_scale))
            self._bn = {
                "k": k,
                "bias": r.normal(0.0, 1.0, 2) * BN_BIAS_V2 * k,
                "ou": r.normal(0.0, 1.0, 2) * BN_OU_V2 * k,
                "gain": 1.0 + r.uniform(-0.08, 0.08, 2) * k,
                "par_w": float(r.uniform(1.80, 2.90)),
                "par_u": float(r.uniform(-0.18, 0.18)),
                "h_occl": float(r.uniform(0.020, 0.028)),
            }
            p_init, vis_init = self._sample_noisy_ball_meas(allow_drop=False, allow_height_occl=True)
        else:
            u0, w0, _, _ = self.ball_in_blade()
            p_init = np.array([u0 / self.blade_radius, w0 / self.blade_radius], dtype=np.float64)
            vis_init = self._check_wrist_frustum_visible() if self.wrist_frustum_clip else True

        self._last_cam_sample = (p_init.copy(), bool(vis_init), self._vis_seq_counter)
        self._last_seen_packet = (p_init.copy(), bool(vis_init), self._vis_seq_counter)
        if self._is_v6_task_space or self.async_vis_hz_range is not None:
            self._vis_delay_buf = [(p_init.copy(), bool(vis_init), self._vis_seq_counter) for _ in range(self._vis_delay)]
        else:
            self._vis_delay_buf = [(p_init.copy(), bool(vis_init)) for _ in range(self._vis_delay)]
        self._last_ingested_seq = self._vis_seq_counter
        self._ball_obs = self._fd.update(p_init, visible=vis_init)

        # For vertical drops in training, optionally advance 0..3 pre-control free-fall ticks (matches RL_ARMED->RL_ACTIVE arrival)
        if is_drop_ep and self.domain_rand and self.fixed_drop_height_m is None:
            pre_ticks = int(r.integers(0, 4))
            for _ in range(pre_ticks):
                d.ctrl[self.act_ids] = self._q_target
                d.ctrl[self.grip_act] = GRIPPER_CLAMPED_RAD
                for _ in range(self.n_substeps):
                    mujoco.mj_step(m, d)
                self._step_vision_pipeline(allow_drop=True, allow_height_occl=True)

        if self._is_v6_task_space:
            from rl_v2.harness.smooth_balance import SmoothBalanceConfig, SmoothWristPDController

            if self._v6_smooth_ctrl is None:
                v6_scfg = SmoothBalanceConfig(
                    vis_lag_steps=max(0, int(self.vis_delay_range[0] if self.vis_delay_range[0] == self.vis_delay_range[1] else 2)),
                    act_lag_steps=max(1, int(round(0.5 * (self.min_latency + self.max_latency)))),
                    max_tilt_deg=max(float(math.degrees(self.wrist_tilt_max_rad)), 17.0),
                )
                self._v6_smooth_ctrl = SmoothWristPDController(v6_scfg)
            p_s0, vis_s0, seq_s0 = self._last_seen_packet
            q_anchor_believed = self._q_home_target.copy()
            q_anchor_believed[3:5] = self._q_home_target[3:5] - (d.qpos[self.q_adr][3:5] - self._q_believed_home[3:5])
            self._v6_smooth_ctrl.reset(
                q_home_deg=np.rad2deg(self._q_believed_home),
                q_anchor_target_deg=np.rad2deg(q_anchor_believed),
                init_ball_uv_norm=p_s0 if vis_s0 else None,
                vis_seq=seq_s0,
                blade_scale_ratio=self._ep_blade_scale_ratio,
            )

        return self._obs(), self._info(critic_obs=self.privileged_critic_obs())

    def project_ball_to_wrist_pixel(self) -> tuple[float, float, float]:
        """Project 3D ball center into MuJoCo `wrist` camera pixel coordinates `(x_px, y_px, z_forward_m)`."""
        cam_pos = self.d.cam_xpos[self.cam_id]
        cam_R = self.d.cam_xmat[self.cam_id].reshape(3, 3)
        p_cam = cam_R.T @ (self.d.xpos[self.ball_body] - cam_pos)
        z_fwd = float(-p_cam[2])
        if z_fwd <= 0.010:
            return -1.0, -1.0, z_fwd
        h_px, w_px = float(self.image_hw[0]), float(self.image_hw[1])
        fovy_rad = math.radians(float(self.m.cam_fovy[self.cam_id]))
        fy = 0.5 * h_px / math.tan(0.5 * fovy_rad)
        x_px = 0.5 * w_px + fy * (float(p_cam[0]) / z_fwd)
        y_px = 0.5 * h_px - fy * (float(p_cam[1]) / z_fwd)
        return x_px, y_px, z_fwd

    def _check_wrist_frustum_visible(self) -> bool:
        """True iff 3D ball center projects inside the wrist camera frustum with top-edge margin `y_px >= 4.0`."""
        x_px, y_px, z_fwd = self.project_ball_to_wrist_pixel()
        h_px, w_px = float(self.image_hw[0]), float(self.image_hw[1])
        return (z_fwd > 0.010) and (0.0 <= x_px < w_px) and (4.0 <= y_px < h_px)

    def _step_vision_pipeline(self, allow_drop: bool = True, allow_height_occl: bool = True) -> None:
        """Sample camera (with optional 12-30 Hz async frame hold & frustum clip) and push through `_vis_delay_buf`."""
        if self.async_vis_hz_range is not None:
            self._vis_phase_acc += self._ep_vis_hz / 30.0
            is_new_cam_capture = self._vis_phase_acc >= 1.0 - 1e-9
            if is_new_cam_capture:
                self._vis_phase_acc -= math.floor(self._vis_phase_acc + 1e-9)
        else:
            is_new_cam_capture = True

        if is_new_cam_capture:
            self._vis_seq_counter += 1
            if self.ball_noise > 0.0:
                p_new, vis_new = self._sample_noisy_ball_meas(allow_drop=allow_drop, allow_height_occl=allow_height_occl)
            else:
                u_c, w_c, _, _ = self.ball_in_blade()
                p_new = np.array([u_c / self.blade_radius, w_c / self.blade_radius], dtype=np.float64)
                vis_new = self._check_wrist_frustum_visible() if self.wrist_frustum_clip else True
            self._last_cam_sample = (p_new.copy(), bool(vis_new), self._vis_seq_counter)

        p_cap, vis_cap, seq_cap = self._last_cam_sample
        self._ingest_ball_measurement(p_cap, vis_cap, vis_seq=seq_cap)

    def _ingest_ball_measurement(self, p_norm: np.ndarray, visible: bool, *, vis_seq: int | None = None) -> None:
        use_seq = vis_seq is not None and (self._is_v6_task_space or self.async_vis_hz_range is not None)
        if self._vis_delay > 0:
            if use_seq:
                self._vis_delay_buf.append((np.asarray(p_norm, dtype=np.float64).copy(), bool(visible), int(vis_seq)))
            else:
                self._vis_delay_buf.append((np.asarray(p_norm, dtype=np.float64).copy(), bool(visible)))  # type: ignore[arg-type]
            item = self._vis_delay_buf.pop(0)
            if len(item) == 2:
                p_del, vis_del = item  # type: ignore[misc]
                seq_del = int(vis_seq) if vis_seq is not None else (self._vis_seq_counter + 1)
            else:
                p_del, vis_del, seq_del = item
        else:
            p_del = np.asarray(p_norm, dtype=np.float64).copy()
            vis_del = bool(visible)
            seq_del = int(vis_seq) if vis_seq is not None else (self._vis_seq_counter + 1)

        self._last_seen_packet = (p_del.copy(), bool(vis_del), int(seq_del))
        if use_seq:
            self._ticks_since_fresh_vis += 1
            if self._last_ingested_seq is None or int(seq_del) != self._last_ingested_seq:
                self._last_ingested_seq = int(seq_del)
                dt_vis = max(1.0 / 30.0, self._ticks_since_fresh_vis * (1.0 / 30.0))
                self._ticks_since_fresh_vis = 0
                self._ball_obs = self._fd.update(p_del, visible=vis_del, dt=dt_vis)
            elif not vis_del:
                self._ball_obs = self._fd.update(np.zeros(2), visible=False)
        else:
            self._ball_obs = self._fd.update(p_del, visible=vis_del)

    def _sample_noisy_ball_meas(self, allow_drop: bool = True, allow_height_occl: bool = True) -> tuple[np.ndarray, bool]:
        if self.wrist_frustum_clip and not self._check_wrist_frustum_visible():
            return np.zeros(2, dtype=np.float64), False
        if allow_drop and self._edge_occl_left > 0:
            self._edge_occl_left -= 1
            return np.zeros(2, dtype=np.float64), False
        if allow_drop and self.ball_drop_prob > 0.0 and self.rng.uniform() < self.ball_drop_prob * self.dr_scale:
            return np.zeros(2, dtype=np.float64), False
        u, w, h, _ = self.ball_in_blade()
        if allow_drop and self.v3_edge_sim2real and w > 0.048 and self.rng.uniform() < 0.06 * self.dr_scale:
            self._edge_occl_left = int(self.rng.integers(1, 4))
            return np.zeros(2, dtype=np.float64), False
        h_gap = max(0.0, h - self.ball_radius)
        b = self._bn
        if self.parallax_noise and self.drop_max_height_m > 0.005:
            if allow_height_occl and (not self.wrist_frustum_clip) and h_gap > b.get("h_occl", 0.028):
                return np.zeros(2, dtype=np.float64), False
            w = float(np.clip(w + b.get("par_w", 1.75) * h_gap, -1.25 * self.blade_radius, 1.25 * self.blade_radius))
            u = float(np.clip(u + b.get("par_u", 0.0) * h_gap, -1.25 * self.blade_radius, 1.25 * self.blade_radius))
        p = (
            np.array([u, w], dtype=np.float64) / self.blade_radius * b["gain"]
            + b["bias"]
            + b["ou"]
            + self.rng.normal(0.0, 1.0, 2) * BN_WHITE_V2 * b["k"]
        )
        return p, True

    def _update_noisy_ball(self, allow_drop: bool = True, allow_height_occl: bool = True) -> None:
        p, vis = self._sample_noisy_ball_meas(allow_drop=allow_drop, allow_height_occl=allow_height_occl)
        self._ingest_ball_measurement(p, vis)

    def _compute_2dof_wrist_pd_rad(self) -> np.ndarray:
        """Analytical smooth 2-DoF wrist-tilt PD base (uses delayed _ball_obs with latency lead + soft deadband)."""
        u_m = float(self._ball_obs[0]) * self.blade_radius
        w_m = float(self._ball_obs[1]) * self.blade_radius
        vu_mps = float(self._ball_obs[2]) * 0.5
        vw_mps = float(self._ball_obs[3]) * 0.5
        tau_pred = 0.08
        u_pred = u_m + tau_pred * vu_mps
        w_pred = w_m + tau_pred * vw_mps
        db_m = 0.004
        u_err = math.copysign(max(0.0, abs(u_pred) - db_m), u_pred)
        w_err = math.copysign(max(0.0, abs(w_pred) - db_m), w_pred)
        theta_u = float(np.clip(1.65 * u_err + 0.70 * vu_mps, -self.wrist_tilt_max_rad, self.wrist_tilt_max_rad))
        theta_w = float(np.clip(1.65 * w_err + 0.70 * vw_mps, -self.wrist_tilt_max_rad, self.wrist_tilt_max_rad))
        dq_raw = self._wrist_tilt_pinv @ np.array([theta_u, theta_w], dtype=np.float64)
        dq_raw = np.clip(dq_raw, -self.wrist_tilt_max_rad, self.wrist_tilt_max_rad)
        self._dq_pd_lpf = 0.65 * self._dq_pd_lpf + 0.35 * dq_raw
        return self._dq_pd_lpf.copy()

    def step(self, action):
        a_raw = np.clip(np.asarray(action, dtype=np.float64).ravel()[: self.act_dim], -1.0, 1.0)
        use_2dof = (not self._is_v6_task_space) and (self.wrist_2dof_mode or (self.residual_pd_scale > 0.0))
        if use_2dof:
            a_raw = a_raw.copy()
            a_raw[:3] = 0.0
        if self.action_lpf_alpha < 1.0:
            self._a_lpf = (1.0 - self.action_lpf_alpha) * self._a_lpf + self.action_lpf_alpha * a_raw
            a = self._a_lpf.copy()
        else:
            self._a_lpf = a_raw.copy()
            a = a_raw.copy()

        a_hist_5 = np.zeros(5, dtype=np.float64)
        if self._is_v6_task_space:
            from rl_v2.control_contract import BladeTaskCommand
            from rl_v2.harness.state_machine import clip_arm_joints_deg

            if len(self._q_cmd_delay_buf) != self._action_delay:
                self._q_cmd_delay_buf = [self._q_target.copy() for _ in range(self._action_delay)]
            p_seen, vis_seen, seq_seen = self._last_seen_packet
            q_meas_cur = self.d.qpos[self.q_adr].copy()
            q_uncal_err = self._q_true_home - self._q_believed_home
            q_meas_believed_deg = np.rad2deg(q_meas_cur - q_uncal_err)

            if self.control_space == "wrist_2dof_direct":
                t_direct = a * self.wrist_tilt_max_rad
                self._v6_smooth_ctrl.step(
                    q_meas_deg=q_meas_believed_deg,
                    ball_uv_norm=p_seen,
                    ball_visible=vis_seen,
                    dt_s=1.0 / 30.0,
                    vis_seq=seq_seen,
                    blade_scale_ratio=self._ep_blade_scale_ratio,
                )
                q_raw_believed = self._v6_smooth_ctrl.mapper.map_command(
                    BladeTaskCommand(theta_u_rad=float(t_direct[0]), theta_w_rad=float(t_direct[1]), freeze_arm=True),
                    np.deg2rad(q_meas_believed_deg),
                )
                self._v6_smooth_ctrl.last_task_cmd_uw_rad = t_direct.copy()
                self._v6_smooth_ctrl.ekf._cmd_tilt_queue[-1] = t_direct.copy()
                q_next_believed_deg = clip_arm_joints_deg(np.rad2deg(q_raw_believed))
                q_cmd_now = np.deg2rad(q_next_believed_deg) + q_uncal_err
                q_cmd_now[:3] = self._q_home_target[:3]
                a_hist_5[3:5] = np.array([a[1], a[0]], dtype=np.float64)
            else:
                res_tilt_uw = self.residual_gain * math.radians(self.residual_max_deg) * a
                q_smooth_deg, a_eq, _ = self._v6_smooth_ctrl.step(
                    q_meas_deg=q_meas_believed_deg,
                    ball_uv_norm=p_seen,
                    ball_visible=vis_seen,
                    dt_s=1.0 / 30.0,
                    vis_seq=seq_seen,
                    blade_scale_ratio=self._ep_blade_scale_ratio,
                    residual_tilt_uw_rad=res_tilt_uw,
                )
                q_next_believed_deg = clip_arm_joints_deg(q_smooth_deg)
                q_cmd_now = np.deg2rad(q_next_believed_deg) + q_uncal_err
                q_cmd_now[:3] = self._q_home_target[:3]
                a_hist_5 = a_eq
            # Combine base + RL command BEFORE actuator transport delay queue (zero 0-tick PD cheat!)
            self._q_cmd_delay_buf.append(q_cmd_now)
            q_unclipped = self._q_cmd_delay_buf.pop(0)
        elif use_2dof:
            # Combine dq_pd + dq_res BEFORE _delay_buf so analytical PD base experiences identical act_delay!
            if self.residual_pd_scale > 0.0:
                dq_pd = self._compute_2dof_wrist_pd_rad()
                dq_res = np.clip(a[3:5], -1.0, 1.0) * self.residual_pd_scale
                dq_w_now = np.clip(dq_pd + dq_res, -self.wrist_tilt_max_rad, self.wrist_tilt_max_rad)
            else:
                dq_w_now = np.clip(a[3:5], -1.0, 1.0) * self.wrist_tilt_max_rad
            dq_5_now = np.array([0.0, 0.0, 0.0, dq_w_now[0], dq_w_now[1]], dtype=np.float64)
            self._delay_buf.append(dq_5_now)
            dq_5_applied = self._delay_buf.pop(0)
            q_unclipped = self._q_home_target.copy()
            q_unclipped[3:5] = self._q_home_target[3:5] + dq_5_applied[3:5]
            a_hist_5 = a.copy()
        else:
            self._delay_buf.append(a)
            a_applied = self._delay_buf.pop(0)
            q_unclipped = self._q_target + a_applied * self.action_scale
            a_hist_5 = a.copy()
        self._q_target = np.clip(q_unclipped, self.q_lo, self.q_hi)
        if q_unclipped[3] >= self.q_hi[3] - 1e-3 or q_unclipped[3] <= self.q_lo[3] + 1e-3:
            self._wrist_clip_steps += 1

        # STS3215 gear backlash / hysteresis deadband DR: small reversals inside deadband hold previous motor target
        if self._deadband_rad > 1e-6:
            diff = self._q_target - self._q_cmd_applied
            if self.backlash_deg_range[1] > 0.0:
                half_db = 0.5 * self._deadband_rad
                moved = np.abs(diff) > half_db
                self._q_cmd_applied = np.where(moved, self._q_target - np.sign(diff) * half_db, self._q_cmd_applied)
            else:
                moved = np.abs(diff) >= self._deadband_rad
                self._q_cmd_applied = np.where(moved, self._q_target - np.sign(diff) * (0.5 * self._deadband_rad), self._q_cmd_applied)
            q_ctrl = self._q_cmd_applied
        else:
            q_ctrl = self._q_target

        # V3 coupled 5V rail dynamic torque sag DR: simultaneous high multi-joint torque dips cap (floored at 0.88 Nm > gravity)
        if self._rail_sag_gain > 1e-6:
            total_load = float(np.sum(np.abs(self.d.actuator_force[self.act_ids])))
            load_frac = min(1.0, total_load / max(1e-3, 3.0 * self._base_torque_cap_nm))
            dyn_cap = max(0.88, self._base_torque_cap_nm * (1.0 - self._rail_sag_gain * load_frac))
            self.m.actuator_forcerange[self.act_ids, 0] = -dyn_cap
            self.m.actuator_forcerange[self.act_ids, 1] = dyn_cap
            self._torque_cap_nm = dyn_cap

        self.d.ctrl[self.act_ids] = q_ctrl
        self.d.ctrl[self.grip_act] = GRIPPER_CLAMPED_RAD

        sat_hit = False
        peak_elbow_ratio = 0.0
        use_bemf = self.back_emf_omega_nl_rad_s is not None and self.back_emf_omega_nl_rad_s > 0.1
        omega_nl = float(self.back_emf_omega_nl_rad_s or 4.4)
        for _ in range(self.n_substeps):
            if use_bemf:
                qd_sub = self.d.qvel[self.v_adr]
                aid_scale = np.clip(1.0 - np.abs(qd_sub) / omega_nl, 0.08, 1.0)
                cap = self._torque_cap_nm
                self.m.actuator_forcerange[self.act_ids, 0] = np.where(qd_sub < -1e-4, -cap * aid_scale, -cap)
                self.m.actuator_forcerange[self.act_ids, 1] = np.where(qd_sub > 1e-4, cap * aid_scale, cap)
            mujoco.mj_step(self.m, self.d)
            e_ratio = abs(float(self.d.actuator_force[self.act_ids[2]])) / max(1e-3, self._torque_cap_nm)
            if e_ratio > peak_elbow_ratio:
                peak_elbow_ratio = e_ratio
            if e_ratio >= 0.98:
                sat_hit = True
        if use_bemf:
            self.m.actuator_forcerange[self.act_ids, 0] = -self._torque_cap_nm
            self.m.actuator_forcerange[self.act_ids, 1] = self._torque_cap_nm
        if sat_hit:
            self._elbow_sat_steps += 1
        self.t += 1
        qd_raw = self.d.qvel[self.v_adr]
        if self.qd_ema_alpha < 1.0:
            self._qd_ema = (1.0 - self.qd_ema_alpha) * self._qd_ema + self.qd_ema_alpha * qd_raw
        else:
            self._qd_ema = qd_raw.copy()

        u, w, h, speed = self.ball_in_blade()
        dist = float(math.hypot(u, w))
        h_gap = max(0.0, h - self.ball_radius)
        if h_gap < 0.0025:
            self._first_contact_seen = True
        elif self._first_contact_seen and h_gap > self._peak_bounce_gap_m:
            self._peak_bounce_gap_m = h_gap

        # True relative ball velocity in blade frame (separating horizontal roll vs vertical bounce speed!)
        _, n_ax, u_ax, w_ax = self.blade_frame()
        site_v6 = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_SITE, self.blade_site, site_v6, 0)
        rel_vel = self.d.qvel[self.ball_vadr : self.ball_vadr + 3] - site_v6[3:6]
        v_n = float(rel_vel @ n_ax)
        v_u = float(rel_vel @ u_ax)
        v_w = float(rel_vel @ w_ax)
        v_horiz = float(math.hypot(v_u, v_w))
        is_settled_tick = (h_gap < 0.006) and (abs(v_n) < 0.08)
        if self.t > max(0, self.max_steps - 90):
            self._last_90_ticks += 1
            if is_settled_tick:
                self._settled_last_90 += 1

        # Track steady-state 5V anti-chatter metrics (penalize pre-LPF raw action deltas too in V6!)
        act_delta_sq = float(np.mean((a_raw - self._prev_raw_action) ** 2)) if self._is_v6_task_space else float(np.mean((a - self._prev_action) ** 2))
        act_norm_sq = float(np.mean(a_raw ** 2)) if self._is_v6_task_space else float(np.mean(a ** 2))
        if dist < 0.025 and h_gap < 0.010:
            self._settled_act_delta_sq += act_delta_sq
            self._settled_act_norm_sq += act_norm_sq
            self._settled_act_ticks += 1

        # Dense anti-juggling reward (return-scale matched to V2 so warm-start critic stays rock-steady!)
        a_pen = a_raw if self._is_v6_task_space else a
        a_prev_pen = self._prev_raw_action if self._is_v6_task_space else self._prev_action
        if self.v3_edge_sim2real:
            if self.v3_quiet_5v:
                quiet_alpha = float(np.clip((0.036 - dist) / 0.016, 0.0, 1.0)) if (h_gap < 0.010 and abs(v_n) < 0.14) else 0.0
                w_smooth = 0.015 + 0.050 * quiet_alpha
                w_quiet = 0.025 * quiet_alpha
            else:
                dist_gate = float(np.clip((0.028 - dist) / 0.012, 0.0, 1.0))
                vel_gate = float(np.clip((0.10 - v_horiz) / 0.05, 0.0, 1.0))
                quiet_alpha = (dist_gate * vel_gate) if (h_gap < 0.008 and abs(v_n) < 0.10) else 0.0
                w_smooth = 0.010 + 0.026 * quiet_alpha
                w_quiet = 0.014 * quiet_alpha
            reward = (
                (1.0 - min(dist / (self.blade_radius * 1.12), 1.0))
                - 0.05 * v_horiz
                - 0.16 * min(abs(v_n), 2.0)
                - w_smooth * float(np.sum((a_pen - a_prev_pen) ** 2))
                - w_quiet * float(np.sum(a_pen ** 2))
            )
            if self.v3_quiet_5v:
                if peak_elbow_ratio > 0.78:
                    reward -= 0.20 * ((peak_elbow_ratio - 0.78) / 0.22) ** 2
                if sat_hit:
                    reward -= 0.12
            if dist > 0.038:
                v_radial = (u * v_u + w * v_w) / max(1e-6, dist)
                reward += 0.22 * float(np.clip(-v_radial / 0.25, -1.0, 1.0))
            if self.t >= 10:
                reward -= 0.30 * min(max(0.0, h_gap - 0.004) / 0.04, 1.5)
            if is_settled_tick and dist < 0.025 and float(np.linalg.norm(a_pen - a_prev_pen)) < (0.35 if self.v3_quiet_5v else 0.45):
                reward += 0.12 if self.v3_quiet_5v else 0.10
            elif is_settled_tick and dist < 0.035:
                reward += 0.06
        else:
            reward = (
                (1.0 - min(dist / self.blade_radius, 1.0))
                - 0.05 * v_horiz
                - 0.16 * min(abs(v_n), 2.0)
                - 0.01 * float(np.sum((a_pen - a_prev_pen) ** 2))
            )
            if self.t >= 10:
                reward -= 0.30 * min(max(0.0, h_gap - 0.004) / 0.04, 1.5)
            if is_settled_tick and dist < 0.035:
                reward += 0.08
        if self.home_penalty > 0.0:
            dq = np.abs(self.d.qpos[self.q_adr] - self.ep_home_q)
            excess = np.maximum(0.0, dq - self.home_deadzone_rad)
            reward -= self.home_penalty * float(np.sum((excess / math.radians(20.0)) ** 2))

        if self.ball_noise > 0.0:
            self._bn["ou"] = BN_A * self._bn["ou"] + math.sqrt(1.0 - BN_A * BN_A) * self.rng.normal(0.0, 1.0, 2) * BN_OU_V2 * self._bn["k"]
        if self._is_v6_task_space or self.async_vis_hz_range is not None:
            self._step_vision_pipeline(allow_drop=True, allow_height_occl=True)
        elif self.ball_noise > 0.0:
            self._update_noisy_ball(allow_drop=True)
        else:
            vis_det = self._check_wrist_frustum_visible() if self.wrist_frustum_clip else True
            self._ingest_ball_measurement(np.array([u / self.blade_radius, w / self.blade_radius]), vis_det)

        self._prev_action = a
        self._prev_raw_action = a_raw.copy()
        self._hist = np.roll(self._hist, 1, axis=0)
        self._hist[0] = a_hist_5

        # Strict physical termination vs external time truncation (allow initial vertical drop height <= 0.22 m)
        h_hi_limit = 0.22 if self.t < 20 else 0.145
        if self.v3_edge_sim2real or self.eval_edge_mode:
            # True CN-2 red-rubber polygon boundary (allows full-rim & lower-shoulder edge recovery!)
            off_blade = not point_on_cn2_blade_mm(u * 1000.0, w * 1000.0, margin_mm=2.0)
        else:
            off_blade = dist > (self.blade_radius - 0.35 * self.ball_radius)
        fell = off_blade or h < -0.010 or h > h_hi_limit
        bad = bool(self.d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number)
        terminated = bool(fell or bad)
        if terminated:
            reward -= 5.0
        truncated = bool(self.t >= self.max_steps)
        settled_ratio = self._settled_last_90 / max(1, self._last_90_ticks)
        success = bool(
            truncated
            and (not terminated)
            and (dist < self.success_radius)
            and (h_gap < 0.012)
            and (abs(v_n) < 0.14)
            and (settled_ratio >= 0.80)
        )
        settled_act_delta_rms = math.sqrt(self._settled_act_delta_sq / max(1, self._settled_act_ticks))
        settled_act_norm_rms = math.sqrt(self._settled_act_norm_sq / max(1, self._settled_act_ticks))

        return self._obs(), float(reward), terminated, truncated, self._info(
            dist=dist,
            h_gap_m=h_gap,
            v_normal_mps=v_n,
            settled_ratio=settled_ratio,
            init_drop_height_m=self._init_drop_height_m,
            peak_bounce_gap_m=self._peak_bounce_gap_m,
            fell=bool(fell),
            bad_qacc=bad,
            is_success=success,
            latency=self._action_delay,
            vis_delay=self._vis_delay,
            grasp_tilt_deg=self._grasp_tilt_deg,
            torque_cap_nm=self._torque_cap_nm,
            elbow_sat_ratio=self._elbow_sat_steps / max(1, self.t),
            wrist_clip_ratio=self._wrist_clip_steps / max(1, self.t),
            settled_action_delta_rms=round(settled_act_delta_rms, 4),
            settled_action_norm_rms=round(settled_act_norm_rms, 4),
            settled_action_ticks=int(self._settled_act_ticks),
            critic_obs=self.privileged_critic_obs(),
        )

    def render_wrist_rgb(self) -> np.ndarray:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.m, height=self.image_hw[0], width=self.image_hw[1])
        self._renderer.update_scene(self.d, camera=self.cam_id)
        img = self._renderer.render().astype(np.float32)
        if self.domain_rand and self.dr_scale > 0.0:
            c, b, sig = self._img_aug
            img = img * c + b
            if self._glare_blob is not None:
                h, w = img.shape[:2]
                gx, gy, gr, gamp = self._glare_blob
                yy, xx = np.mgrid[0:h, 0:w]
                g = np.exp(-(((xx / w - gx) ** 2 + (yy / h - gy) ** 2) / max(1e-4, 2.0 * gr * gr)))[..., None]
                img = img + g * gamp
            if sig > 0.0:
                img = img + self.rng.normal(0.0, sig, img.shape)
        return np.clip(img, 0.0, 255.0).astype(np.uint8)

    def privileged_critic_obs(self) -> np.ndarray:
        """Build 32-D zero-delay ground-truth privileged observation for asymmetric PPO critic."""
        u, w, h, _ = self.ball_in_blade()
        h_gap = max(0.0, h - self.ball_radius)
        _, n_ax, u_ax, w_ax = self.blade_frame()
        site_v6 = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_SITE, self.blade_site, site_v6, 0)
        rel_vel = self.d.qvel[self.ball_vadr : self.ball_vadr + 3] - site_v6[3:6]
        vu = float(rel_vel @ u_ax)
        vw = float(rel_vel @ w_ax)
        vn = float(rel_vel @ n_ax)
        spin = self.d.qvel[self.ball_vadr + 3 : self.ball_vadr + 6] * 0.05
        q_cur = self.d.qpos[self.q_adr]
        q_off = (q_cur - self.ep_home_q) / 0.25
        qd_gt = self.d.qvel[self.v_adr] * 0.10
        w_lag = (self._q_target[3:5] - q_cur[3:5]) / 0.20
        a2 = self._a_lpf[:2] if self._a_lpf.size >= 2 else np.zeros(2, dtype=np.float64)
        dr_vec = np.array(
            [
                float(self._action_delay) / 4.0,
                float(self._vis_delay) / 4.0,
                math.degrees(float(self._deadband_rad)),
                float(self._torque_cap_nm) - 1.0,
                float(self.m.geom_friction[self.blade_geom, 0]) - 0.6,
                float(self.m.geom_solref[self.blade_geom, 1]),
            ],
            dtype=np.float64,
        )
        return np.concatenate(
            [
                np.array([u / self.blade_radius, w / self.blade_radius, h_gap / 0.10], dtype=np.float64),
                np.array([vu / 0.5, vw / 0.5, vn / 1.0], dtype=np.float64),
                spin,
                np.array([float(u_ax[2]), float(w_ax[2]), float(n_ax[2]) - 1.0], dtype=np.float64),
                q_off,
                qd_gt,
                w_lag,
                a2,
                dr_vec,
            ]
        ).astype(np.float32)

    def controller_obs(self, ball_obs_override: np.ndarray | None = None) -> np.ndarray:
        """Build deployable controller observation (20-D task-space in V6, 34-D joint-space in legacy V2-V5)."""
        if self._is_v6_task_space and ball_obs_override is None:
            _, vis_seen, _ = self._last_seen_packet
            q_uncal_err = self._q_true_home - self._q_believed_home
            q_meas_believed_deg = np.rad2deg(self.d.qpos[self.q_adr] - q_uncal_err)
            qd_use = self._qd_ema if self.qd_ema_alpha < 1.0 else self.d.qvel[self.v_adr]
            return self._v6_smooth_ctrl.build_obs_20(
                q_meas_deg=q_meas_believed_deg,
                qd_ema_rad_s=qd_use,
                ball_visible=bool(vis_seen),
                blade_scale_ratio=self._ep_blade_scale_ratio,
            )
        q_off = (self.d.qpos[self.q_adr] - self.ep_home_q) / 0.2
        qd = (self._qd_ema if self.qd_ema_alpha < 1.0 else self.d.qvel[self.v_adr]) * 0.1
        if ball_obs_override is not None:
            ball = np.asarray(ball_obs_override, dtype=np.float64)
        else:
            ball = self._ball_obs
        return np.concatenate([ball, q_off, qd, self._hist.ravel()]).astype(np.float32)

    def _obs(self):
        if self.obs_mode == "controller":
            return self.controller_obs()
        return {"image": self.render_wrist_rgb()}

    def _info(self, **extra) -> dict:
        u, w, h, speed = self.ball_in_blade()
        return {"ball_u": u, "ball_w": w, "ball_h": h, "ball_speed": speed, **extra}

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
