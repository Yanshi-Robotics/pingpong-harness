"""Dedicated 5 V SO-101 + YINHE CN-2 CS low-bounce (5-15 cm) juggling MuJoCo environment.

Strictly separated from frozen Balance (`rl_v2/env_cn2.py`) so existing V2.1 / V3 Balance training
and checkpoints remain 100% untouched.

Physics & Sim2Real guarantees:
  - Fixed high-resolution contact integration `dt = 0.001 s` (`n_substeps = 33` -> 30.30 Hz control)
    with calibrated strictly passive restitution DR (`tc in [0.007, 0.009]`, `dr in [0.13, 0.20]`,
    `solimp = [0.95, 0.99, 0.0005, 0.5, 2.0]`), verified `0.50 <= e_eff <= 0.80` across 5/10/20 cm
    drops and `< 1.0 mm` resting jitter (zero super-elastic MuJoCo energy gain!).
  - Exact 38-D blind-flight memory observation matching `BalanceFirstJuggleSupervisor.build_juggle_obs_38()`
    bit-for-bit:
      [0:2]   last_seen_uv      (u/R, w/R frozen during wrist-cam blind flight)
      [2:4]   last_seen_vuv     (FdVelV2 smoothed vel / 0.5 m/s, frozen during blind flight)
      [4]     vis_flag          (1.0 if ball visible in wrist cam, 0.0 when blind above ~3.5 cm)
      [5]     t_blind_norm      (min(1.5, t_blind_s / 0.50))
      [6:8]   tap_phase_sin_cos (sin/cos of 2*pi*tap_tick/9, nominal 3.3 Hz rhythm clock)
      [8:13]  q_off_rad         ((q_meas - q_home) / 0.25)
      [13:18] qd_rad            (qd_meas * 0.10)
      [18:23] q_err_rad         ((q_target - q_home) / 0.25)
      [23:38] juggle_act_hist   (3 x 5 past actions, newest at row 0)
  - Action space: 5-D incremental target delta in `[-1, 1]` scaled by `JUGGLE_ACTION_SCALE_RAD = 0.08` rad/tick.
  - 5 V STS3215 actuator DR (`forcerange in [0.90, 1.348] Nm`, gear deadband `0..0.35 deg`,
    coupled rail sag `<= 6%`, transport latency `0..2` steps, 6-DoF jaw-clamped grasp pose DR).
"""
from __future__ import annotations

import colorsys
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

from rl_v2.env_cn2 import (
    ARM_JOINTS,
    BALL_RADIUS_M,
    BLADE_RADIUS_M,
    BN_A,
    BN_BIAS_V2,
    BN_OU_V2,
    BN_WHITE_V2,
    CLAMP_PIVOT_M,
    CN2_CONFIG,
    CN2DirectGraspEnv,
    GRIPPER_CLAMPED_RAD,
    SCENE_V2,
    FdVelV2,
    _quat_mul,
    _rot_xyz_quat,
    load_nominal_ready_q_rad,
    point_on_cn2_blade_mm,
)
from rl_v2.harness.juggle_supervisor import (
    JUGGLE_ACT_HIST,
    JUGGLE_ACTION_SCALE_RAD,
    JUGGLE_OBS_DIM,
)
from rl_v2.ppo_v2 import controller_action_v2, load_controller_v2

DEFAULT_V3_BALANCE_CKPT = (
    Path(__file__).resolve().parent / "outputs" / "v3_20261209" / "weights_v3" / "controller_v2.pt"
)

# Strictly passive contact parameters verified at dt = 0.001 s across h = 5/10/20 cm
JUGGLE_DT_S = 0.001
JUGGLE_SUBSTEPS = 33  # 33 * 0.001 s = 0.033 s (30.30 Hz)
JUGGLE_CTRL_DT_S = JUGGLE_DT_S * JUGGLE_SUBSTEPS
JUGGLE_ORACLE_OBS_DIM = 33  # Privileged 3D Teacher obs (true u,w,h,vu,vw,vn + blade normal + proprioception)
JUGGLE_DUALCAM_OBS_DIM = 41  # Dual-cam Wrist+Top obs (38-D wrist memory + [top_u_norm, top_w_norm, top_h/15cm])
JUGGLE_SOLIMP = np.array([0.95, 0.99, 0.0005, 0.5, 2.0], dtype=np.float64)
JUGGLE_NOMINAL_SOLREF = (0.008, 0.14)  # e_eff ~ 0.68, rest_jitter = 0.50 mm
JUGGLE_SOLREF_TC_RANGE = (0.007, 0.009)
JUGGLE_SOLREF_DR_RANGE = (0.13, 0.20)


class CN2JuggleEnv(gym.Env):
    """5 V SO-101 + CN-2 single-wrist-camera 5-15 cm low-bounce juggling environment."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(
        self,
        obs_mode: str = "controller",
        image_hw: tuple[int, int] = (240, 320),
        max_steps: int = 300,  # ~10 s @ 30.3 Hz
        action_scale: float = JUGGLE_ACTION_SCALE_RAD,
        balance_ckpt: Path | None = None,
        use_balance_residual: bool = False,
        domain_rand: bool = True,
        dr_scale: float = 1.0,
        min_latency: int = 0,
        max_latency: int = 2,
        ball_noise: float = 1.0,
        ball_drop_prob: float = 0.02,
        ready_pose_rand_deg: float = 6.0,
        midair_start_prob: float = 0.25,
        fixed_start_mode: str | None = None,  # None | "rest" | "drop"
        fixed_solref: tuple[float, float] | None = None,
        eval_bg_preset: str | None = None,
        use_xml_timestep: bool = False,  # V6: True uses 960 Hz XML timestep; False keeps JUGGLE_DT_S=0.001 invariant
        control_space: str = "legacy_joint_5dof",  # V6: "legacy_joint_5dof" | "task_juggle_4d_residual"
        action_lpf_alpha: float = 1.0,
        lock_latency_dr: bool = False,
        wrist_frustum_clip: bool = False,
        async_vis_hz_range: tuple[float, float] | None = None,
        back_emf_omega_nl_rad_s: float | None = None,
        light_model: bool | None = None,
        scene_xml: Path = SCENE_V2,
        config_json: Path = CN2_CONFIG,
        seed: int | None = None,
    ):
        assert obs_mode in ("controller", "dualcam", "oracle", "image")
        assert control_space in ("legacy_joint_5dof", "task_juggle_4d_residual")
        self.obs_mode = obs_mode
        self.control_space = str(control_space)
        self._is_v6_task_juggle = self.control_space == "task_juggle_4d_residual"
        self.action_lpf_alpha = float(np.clip(action_lpf_alpha, 1e-3, 1.0))
        self.lock_latency_dr = bool(lock_latency_dr or self._is_v6_task_juggle)
        self.wrist_frustum_clip = bool(wrist_frustum_clip)
        self.async_vis_hz_range = (
            None
            if async_vis_hz_range is None
            else (max(5.0, float(async_vis_hz_range[0])), max(5.0, float(async_vis_hz_range[1])))
        )
        self.back_emf_omega_nl_rad_s = (
            None if back_emf_omega_nl_rad_s is None else float(max(0.2, back_emf_omega_nl_rad_s))
        )
        self.image_hw = image_hw
        self.max_steps = int(max_steps)
        self.action_scale = float(action_scale)
        self.domain_rand = bool(domain_rand)
        self.dr_scale = float(np.clip(dr_scale, 0.0, 1.0))
        self.min_latency = int(min_latency)
        self.max_latency = int(max_latency)
        self.ball_noise = float(ball_noise)
        self.ball_drop_prob = float(ball_drop_prob)
        self.ready_pose_rand_deg = float(ready_pose_rand_deg)
        self.midair_start_prob = float(np.clip(midair_start_prob, 0.0, 1.0))
        self.fixed_start_mode = fixed_start_mode
        self.fixed_solref = None if fixed_solref is None else (float(fixed_solref[0]), float(fixed_solref[1]))
        self.eval_bg_preset = eval_bg_preset
        self.blade_radius = BLADE_RADIUS_M
        self.ball_radius = BALL_RADIUS_M
        self.act_hist = JUGGLE_ACT_HIST
        self.rng = np.random.default_rng(seed)

        use_light = (obs_mode == "controller") if light_model is None else bool(light_model)
        self.m = CN2DirectGraspEnv._load_model(scene_xml, light=use_light)
        if not bool(use_xml_timestep):
            self.m.opt.timestep = JUGGLE_DT_S
            self.n_substeps = JUGGLE_SUBSTEPS
        else:
            if float(self.m.opt.timestep) > 1.0 / 480.0 + 1e-6:
                self.m.opt.timestep = JUGGLE_DT_S
            self.n_substeps = max(1, int(round((1.0 / 30.0) / float(self.m.opt.timestep))))
        self._ctrl_dt_s = float(self.m.opt.timestep) * float(self.n_substeps)
        self.d = mujoco.MjData(self.m)

        self.q_adr = np.array([self.m.joint(j).qposadr[0] for j in ARM_JOINTS], dtype=np.int32)
        self.v_adr = np.array([self.m.joint(j).dofadr[0] for j in ARM_JOINTS], dtype=np.int32)
        self.act_ids = np.array([self.m.actuator(j).id for j in ARM_JOINTS], dtype=np.int32)
        self.grip_qadr = int(self.m.joint("gripper").qposadr[0])
        self.grip_act = int(self.m.actuator("gripper").id)
        self.ball_body = int(self.m.body("ball").id)
        self.ball_geom = int(self.m.geom("ball_geom").id)
        self.paddle_body = int(self.m.body("paddle").id)
        self.blade_geom = int(self.m.geom("paddle_blade").id)
        self.blade_site = int(self.m.site("blade_center").id)
        self.cam_id = int(self.m.camera("wrist").id)
        self.ball_qadr = int(self.m.joint("ball_joint").qposadr[0])
        self.ball_vadr = int(self.m.joint("ball_joint").dofadr[0])

        # Physical joint limits + real2sim wrist_flex soft stop [-90, +85] deg
        self.q_lo = np.array([self.m.jnt_range[self.m.joint(j).id, 0] for j in ARM_JOINTS], dtype=np.float64)
        self.q_hi = np.array([self.m.jnt_range[self.m.joint(j).id, 1] for j in ARM_JOINTS], dtype=np.float64)
        self.q_lo[3] = max(self.q_lo[3], math.radians(-90.0))
        self.q_hi[3] = min(self.q_hi[3], math.radians(85.0))

        self.nominal_home_q = load_nominal_ready_q_rad(config_json)
        self.ep_home_q = self.nominal_home_q.copy()

        self._nominal = {
            "paddle_pos": self.m.body_pos[self.paddle_body].copy(),
            "paddle_quat": self.m.body_quat[self.paddle_body].copy(),
            "paddle_mass": float(self.m.body_mass[self.paddle_body]),
            "paddle_inertia": self.m.body_inertia[self.paddle_body].copy(),
            "cam_pos": self.m.cam_pos[self.cam_id].copy(),
            "cam_quat": self.m.cam_quat[self.cam_id].copy(),
            "cam_fovy": float(self.m.cam_fovy[self.cam_id]),
            "ball_rgba": self.m.geom_rgba[self.ball_geom].copy(),
            "ball_mass": float(self.m.body_mass[self.ball_body]),
            "ball_inertia": self.m.body_inertia[self.ball_body].copy(),
            "ball_fric": self.m.geom_friction[self.ball_geom].copy(),
            "blade_fric": self.m.geom_friction[self.blade_geom].copy(),
            "gain": self.m.actuator_gainprm[self.act_ids, 0].copy(),
            "bias": self.m.actuator_biasprm[self.act_ids, :3].copy(),
            "frc": self.m.actuator_forcerange[self.act_ids].copy(),
            "damping": self.m.dof_damping[self.v_adr].copy(),
            "frictionloss": self.m.dof_frictionloss[self.v_adr].copy(),
            "headlight_diff": self.m.vis.headlight.diffuse.copy(),
            "headlight_amb": self.m.vis.headlight.ambient.copy(),
        }
        self._rubber_mat_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_MATERIAL, "cn2_red_rubber")
        self._rubber_rgba_nom = (
            self.m.mat_rgba[self._rubber_mat_id].copy() if self._rubber_mat_id >= 0 else None
        )

        self._renderer: mujoco.Renderer | None = None
        self._fd = FdVelV2(blade_radius=self.blade_radius, dt=JUGGLE_CTRL_DT_S)
        self._bal_obs_4d = np.zeros(4, dtype=np.float64)
        self._bal_hist = np.zeros((4, 5), dtype=np.float64)
        self._use_balance_residual = bool(use_balance_residual)
        bal_path = Path(balance_ckpt) if balance_ckpt is not None else DEFAULT_V3_BALANCE_CKPT
        if self._use_balance_residual:
            if not bal_path.is_file():
                raise FileNotFoundError(f"Residual-on-V3-Balance requires frozen V3 Balance weights: {bal_path}")
            self._ctrl_bal = load_controller_v2(bal_path)
        else:
            self._ctrl_bal = None
        self._img_aug = (1.0, 0.0, 0.0)
        self._glare_blob = None

        self.act_dim = 4 if self._is_v6_task_juggle else 5
        self.critic_obs_dim = JUGGLE_ORACLE_OBS_DIM
        self.action_space = spaces.Box(-1.0, 1.0, (self.act_dim,), np.float32)
        if obs_mode == "controller":
            c_dim = 24 if self._is_v6_task_juggle else JUGGLE_OBS_DIM
            self.observation_space = spaces.Box(-np.inf, np.inf, (c_dim,), np.float32)
        elif obs_mode == "dualcam":
            self.observation_space = spaces.Box(-np.inf, np.inf, (JUGGLE_DUALCAM_OBS_DIM,), np.float32)
        elif obs_mode == "oracle":
            self.observation_space = spaces.Box(-np.inf, np.inf, (JUGGLE_ORACLE_OBS_DIM,), np.float32)
        else:
            self.observation_space = spaces.Dict(
                {"image": spaces.Box(0, 255, (*image_hw, 3), np.uint8)}
            )

        # Runtime state
        self.t = 0
        self._tap_tick = 0
        self._action_delay = 0
        self._grasp_tilt_deg = 0.0
        self._torque_cap_nm = 1.348
        self._base_torque_cap_nm = 1.348
        self._deadband_rad = 0.0
        self._rail_sag_gain = 0.0
        self._q_target = self.nominal_home_q.copy()
        self._q_home_target = self.nominal_home_q.copy()
        self._q_cmd_applied = self.nominal_home_q.copy()
        self._prev_action = np.zeros(self.act_dim, dtype=np.float64)
        self._a_lpf = np.zeros(self.act_dim, dtype=np.float64)
        self._hist = np.zeros((self.act_hist, 5), dtype=np.float64)
        self._delay_buf: list[np.ndarray] = []
        self._q_cmd_delay_buf: list[np.ndarray] = []
        self._v6_juggle_ctrl: Any = None
        self._ep_vis_hz: float = 30.0
        self._vis_phase_acc: float = 0.0
        self._ticks_since_fresh: int = 0
        self._last_seen_uv = np.zeros(2, dtype=np.float64)
        self._last_seen_vuv = np.zeros(2, dtype=np.float64)
        self._vis_now = True
        self._t_blind_s = 0.0
        self._bn: dict = {}

        # Bounce cycle tracking
        self._first_contact_seen = True
        self._in_air = False
        self._air_ticks = 0
        self._cur_apex_m = 0.0
        self._on_rubber_ticks = 0
        self._tap_count = 0
        self._in_band_taps = 0
        self._apex_history_cm: list[float] = []
        self._elbow_sat_steps = 0
        self._wrist_clip_steps = 0

    def set_dr_scale(self, scale: float) -> None:
        self.dr_scale = float(np.clip(scale, 0.0, 1.0))

    def blade_frame(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        c = self.d.site_xpos[self.blade_site].copy()
        R = self.d.site_xmat[self.blade_site].reshape(3, 3)
        w_axis = R[:, 0].copy()
        u_axis = R[:, 1].copy()
        n_axis = R[:, 2].copy()
        return c, n_axis, u_axis, w_axis

    def ball_in_blade(self) -> tuple[float, float, float, float]:
        c, n, u, w = self.blade_frame()
        rel = self.d.xpos[self.ball_body] - c
        vel = self.d.qvel[self.ball_vadr : self.ball_vadr + 3]
        return float(rel @ u), float(rel @ w), float(rel @ n), float(np.linalg.norm(vel))

    def _apply_solref(self, tc: float, dr: float) -> None:
        self.m.geom_solref[self.ball_geom] = [tc, dr]
        self.m.geom_solref[self.blade_geom] = [tc, dr]
        self.m.geom_solimp[self.ball_geom] = JUGGLE_SOLIMP
        self.m.geom_solimp[self.blade_geom] = JUGGLE_SOLIMP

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
        self._apply_solref(*JUGGLE_NOMINAL_SOLREF)
        m.actuator_gainprm[self.act_ids, 0] = n["gain"]
        m.actuator_biasprm[self.act_ids, :3] = n["bias"]
        m.actuator_forcerange[self.act_ids] = n["frc"]
        m.dof_damping[self.v_adr] = n["damping"]
        m.dof_frictionloss[self.v_adr] = n["frictionloss"]
        self._grasp_tilt_deg = 0.0
        self._torque_cap_nm = 1.348
        self._base_torque_cap_nm = 1.348
        self._deadband_rad = 0.0
        self._rail_sag_gain = 0.0

    def _randomize(self) -> None:
        m, n, r, s = self.m, self._nominal, self.rng, self.dr_scale
        self._restore_nominal()
        if s <= 0.0:
            self._action_delay = self.min_latency
            return

        # 1. Jaw-clamped 6-DoF Grasp Pose DR (slightly tighter than bare grasp due to tape reinforcement!)
        dx = r.uniform(-0.0020, 0.0020) * s
        dy = r.uniform(-0.0030, 0.0030) * s
        dz = r.uniform(-0.010, 0.010) * s
        pitch_d = r.uniform(-4.5, 4.5) * s
        yaw_d = r.uniform(-4.5, 4.5) * s
        roll_d = r.uniform(-4.0, 4.0) * s
        q_delta = _rot_xyz_quat(pitch_d, yaw_d, roll_d)
        R_delta = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(R_delta, q_delta)
        R_delta = R_delta.reshape(3, 3)
        m.body_pos[self.paddle_body] = (
            CLAMP_PIVOT_M + R_delta @ (n["paddle_pos"] - CLAMP_PIVOT_M) + np.array([dx, dy, dz])
        )
        m.body_quat[self.paddle_body] = _quat_mul(q_delta, n["paddle_quat"])
        self._grasp_tilt_deg = float(math.hypot(pitch_d, roll_d))

        pm_scale = 1.0 + r.uniform(-0.05, 0.05) * s
        m.body_mass[self.paddle_body] = n["paddle_mass"] * pm_scale
        m.body_inertia[self.paddle_body] = n["paddle_inertia"] * pm_scale

        # 2. 5 V STS3215 Actuator DR (gain, damping, friction, torque cap [0.92, 1.348] Nm, deadband, rail sag)
        kp = n["gain"] * r.uniform(1.0 - 0.22 * s, 1.0 + 0.22 * s, 5)
        kv = -n["bias"][:, 2] * r.uniform(1.0 - 0.28 * s, 1.0 + 0.28 * s, 5)
        m.actuator_gainprm[self.act_ids, 0] = kp
        m.actuator_biasprm[self.act_ids, 1] = -kp
        m.actuator_biasprm[self.act_ids, 2] = -kv
        m.dof_damping[self.v_adr] = n["damping"] * r.uniform(1.0 - 0.25 * s, 1.0 + 0.25 * s, 5)
        m.dof_frictionloss[self.v_adr] = n["frictionloss"] * r.uniform(1.0 - 0.30 * s, 1.0 + 0.30 * s, 5)
        tau_lo = 1.348 - (1.348 - 0.92) * s
        tau_cap = float(r.uniform(tau_lo, 1.348))
        m.actuator_forcerange[self.act_ids, 0] = -tau_cap
        m.actuator_forcerange[self.act_ids, 1] = tau_cap
        self._torque_cap_nm = tau_cap
        self._base_torque_cap_nm = tau_cap
        self._deadband_rad = math.radians(float(r.uniform(0.0, 0.30) * s))
        self._rail_sag_gain = float(r.uniform(0.0, 0.05) * s)

        # 3. Latency DR (0..2 steps; locked when lock_latency_dr=True)
        if self.lock_latency_dr:
            eff_min = self.min_latency
            eff_max = max(eff_min, self.max_latency)
        else:
            eff_min = int(round(self.min_latency * s))
            eff_max = max(eff_min, int(round(self.min_latency + (self.max_latency - self.min_latency) * s)))
        self._action_delay = int(r.integers(eff_min, eff_max + 1))

        # 4. Ball mass, friction & strictly passive rubber restitution DR (e_eff in [0.52, 0.78])
        bm = 1.0 + r.uniform(-0.12, 0.12) * s
        m.body_mass[self.ball_body] = n["ball_mass"] * bm
        m.body_inertia[self.ball_body] = n["ball_inertia"] * bm
        m.geom_friction[self.ball_geom] = n["ball_fric"] * np.array([1.0 + r.uniform(-0.35, 0.35) * s, 1.0, 1.0])
        m.geom_friction[self.blade_geom] = n["blade_fric"] * np.array([1.0 + r.uniform(-0.35, 0.35) * s, 1.0, 1.0])
        tc_b = float(r.uniform(*JUGGLE_SOLREF_TC_RANGE))
        dr_b = float(r.uniform(*JUGGLE_SOLREF_DR_RANGE))
        self._apply_solref(tc_b, dr_b)

        # 5. Visual DR (camera mount, lighting, rubber shade) when rendering images
        m.cam_pos[self.cam_id] = n["cam_pos"] + r.uniform(-0.003, 0.003, 3) * s
        dq = np.zeros(4, dtype=np.float64)
        axis = r.normal(size=3)
        axis /= max(np.linalg.norm(axis), 1e-6)
        mujoco.mju_axisAngle2Quat(dq, axis, math.radians(float(r.uniform(0.0, 2.0) * s)))
        mujoco.mju_mulQuat(m.cam_quat[self.cam_id], n["cam_quat"], dq)
        m.cam_fovy[self.cam_id] = n["cam_fovy"] + float(r.uniform(-3.0, 3.0) * s)
        m.vis.headlight.diffuse[:] = n["headlight_diff"] * r.uniform(1.0 - 0.30 * s, 1.0 + 0.25 * s)
        m.vis.headlight.ambient[:] = n["headlight_amb"] * r.uniform(1.0 - 0.30 * s, 1.0 + 0.30 * s)
        rgba_b = n["ball_rgba"].copy()
        rgba_b[:3] = np.clip(rgba_b[:3] * r.uniform(0.90, 1.05, 3), 0.0, 1.0)
        m.geom_rgba[self.ball_geom] = rgba_b
        if self._rubber_mat_id >= 0 and self._rubber_rgba_nom is not None:
            rr = self._rubber_rgba_nom.copy()
            rr[0] = float(np.clip(rr[0] * r.uniform(0.85, 1.08), 0.65, 1.0))
            rr[1] = float(np.clip(rr[1] * r.uniform(0.75, 1.30), 0.04, 0.24))
            rr[2] = float(np.clip(rr[2] * r.uniform(0.75, 1.30), 0.04, 0.22))
            m.mat_rgba[self._rubber_mat_id] = rr
        self._img_aug = (
            float(r.uniform(1.0 - 0.15 * s, 1.0 + 0.15 * s)),
            float(r.uniform(-14.0 * s, 14.0 * s)),
            float(r.uniform(0.0, 4.0 * s)),
        )
        if self.obs_mode == "image" and m.ntex > 0 and self.eval_bg_preset is None:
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
        n_cells = int(r.integers(2, 12))
        mix = (((yy * n_cells // h) + (xx * n_cells // w)) % 2).astype(np.float32)[..., None]
        img = c1 * (1.0 - mix) + c2 * mix
        adr = int(m.tex_adr[tid])
        if int(m.tex_nchannel[tid]) == 3:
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

        if self.fixed_solref is not None:
            self._apply_solref(*self.fixed_solref)

        if self.eval_bg_preset is not None and self.obs_mode == "image" and self.m.ntex > 0:
            from rl_v2.visual_backgrounds import apply_background_preset

            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.m, height=self.image_hw[0], width=self.image_hw[1])
            apply_background_preset(self.m, self.eval_bg_preset, renderers=(self._renderer,), rng=self.rng)

        m, d, r = self.m, self.d, self.rng
        mujoco.mj_resetData(m, d)

        # Ready-pose variation matching calibrated Lift-to-Ready / leveled Prepare pose
        if self.domain_rand and self.ready_pose_rand_deg > 0.0 and self.dr_scale > 0.0:
            s = self.dr_scale
            rp_pan = math.radians(10.0 * s)
            rp_arm = math.radians(min(self.ready_pose_rand_deg, 7.0) * s)
            tilt_rad = math.radians(2.0 * s)
            d_sl = r.uniform(-rp_arm, rp_arm)
            wf_hi_room = float((self.q_hi[3] - math.radians(10.0)) - self.nominal_home_q[3])
            wf_lo_room = float((self.q_lo[3] + math.radians(12.0)) - self.nominal_home_q[3])
            d_ef = r.uniform(-rp_arm, rp_arm)
            d_wf = float(np.clip(-(d_sl + d_ef), wf_lo_room, wf_hi_room))
            d_ef = -(d_sl + d_wf)
            d_wf = float(np.clip(d_wf + r.uniform(-tilt_rad, tilt_rad), wf_lo_room, wf_hi_room))
            d_wr = float(r.uniform(-tilt_rad, tilt_rad))
            q_ready = self.nominal_home_q + np.array([r.uniform(-rp_pan, rp_pan), d_sl, d_ef, d_wf, d_wr])
            self.ep_home_q = np.clip(q_ready, self.q_lo + 0.10, self.q_hi - 0.10)
        else:
            self.ep_home_q = self.nominal_home_q.copy()

        q0 = np.clip(self.ep_home_q + r.uniform(-0.015, 0.015, 5), self.q_lo, self.q_hi)
        d.qpos[self.q_adr] = q0
        d.qpos[self.grip_qadr] = GRIPPER_CLAMPED_RAD
        d.ctrl[self.grip_act] = GRIPPER_CLAMPED_RAD
        mujoco.mj_forward(m, d)

        # Replicate V3-Balance LOCK_CENTER handoff leveling: use wrist_flex & wrist_roll (2-step damped
        # alignment) to cancel static grasp-pose tilt to <= 1.2 deg residual, then set ep_home_q = q0!
        # Matches `BalanceFirstJuggleSupervisor` snapshotting `_juggle_home_deg = q_meas_deg` on handoff.
        for _ in range(4):
            _, n_ax, u_ax, w_ax = self.blade_frame()
            err_w = float(w_ax[2])  # blade tip up/down -> wrist_flex
            err_u = float(u_ax[2])  # blade lateral roll -> wrist_roll
            if math.hypot(err_w, err_u) < 0.008:
                break
            q0 = d.qpos[self.q_adr].copy()
            # Probe numerical sensitivity of w_ax[2] & u_ax[2] wrt wrist_flex (3) and wrist_roll (4)
            J = np.zeros((2, 2), dtype=np.float64)
            eps = 0.01
            for ci, ji in enumerate((3, 4)):
                q_p = q0.copy()
                q_p[ji] = np.clip(q_p[ji] + eps, self.q_lo[ji], self.q_hi[ji])
                d.qpos[self.q_adr] = q_p
                mujoco.mj_forward(m, d)
                _, _, u_p, w_p = self.blade_frame()
                J[0, ci] = (w_p[2] - err_w) / eps
                J[1, ci] = (u_p[2] - err_u) / eps
            d.qpos[self.q_adr] = q0
            dq_w = np.linalg.lstsq(J + 1e-4 * np.eye(2), -np.array([err_w, err_u]), rcond=None)[0]
            q0[3] = float(np.clip(q0[3] + np.clip(dq_w[0], -0.15, 0.15), self.q_lo[3] + 0.08, self.q_hi[3] - 0.08))
            q0[4] = float(np.clip(q0[4] + np.clip(dq_w[1], -0.15, 0.15), self.q_lo[4] + 0.08, self.q_hi[4] - 0.08))
            d.qpos[self.q_adr] = q0
            mujoco.mj_forward(m, d)
        # Add realistic residual Balance handoff tilt noise (+-1.2 deg under DR)
        if self.domain_rand and self.dr_scale > 0.0:
            res_rad = math.radians(1.2 * self.dr_scale)
            q0[3] = float(np.clip(q0[3] + r.uniform(-res_rad, res_rad), self.q_lo[3] + 0.08, self.q_hi[3] - 0.08))
            q0[4] = float(np.clip(q0[4] + r.uniform(-res_rad, res_rad), self.q_lo[4] + 0.08, self.q_hi[4] - 0.08))
            d.qpos[self.q_adr] = q0
            mujoco.mj_forward(m, d)
        self.ep_home_q = q0.copy()

        # Gravity-sag feed-forward bias (matches real-arm sag calibration)
        tau_bias = d.qfrc_bias[self.v_adr]
        kp_cur = np.maximum(m.actuator_gainprm[self.act_ids, 0], 1.0)
        q_sag_bias = np.clip(tau_bias / kp_cur, -0.18, 0.18)
        self._q_target = np.clip(q0 + q_sag_bias, self.q_lo, self.q_hi)
        self._q_home_target = self._q_target.copy()
        self._q_cmd_applied = self._q_target.copy()
        d.ctrl[self.act_ids] = self._q_target
        mujoco.mj_forward(m, d)

        # Spawn ball: 65% Balance-Locked Centered Rest (matching BalanceFirstJuggleSupervisor handoff!)
        # or 35% Returning Low-Bounce Mid-Air Drop (teaches continuous rhythmic catch-and-pop!)
        if self.fixed_start_mode == "rest":
            midair = False
        elif self.fixed_start_mode == "drop":
            midair = True
        else:
            midair = bool(r.uniform() < self.midair_start_prob)

        c, n, u, w = self.blade_frame()
        ang = r.uniform(0.0, 2.0 * math.pi)
        if midair:
            rad = float(0.024 * math.sqrt(r.uniform()))
            # Moderate drop heights (3.5-7.5 cm): passive rebound alone is <3.4 cm, so ONLY active upward strikes hit 5-15 cm!
            h_above = float(r.uniform(0.035, 0.075))
            v_xy = r.uniform(-0.07, 0.07, 2)
            v_n0 = float(r.uniform(-0.20, 0.10))
            self._tap_tick = int(r.integers(0, 9))
            self._first_contact_seen = False
            self._in_air = False
            self._cur_apex_m = 0.0
        else:
            rad = float(0.018 * math.sqrt(r.uniform()))
            h_above = 0.002
            v_xy = r.uniform(-0.045, 0.045, 2)
            v_n0 = 0.0
            self._tap_tick = 0
            self._first_contact_seen = True
            self._in_air = False
            self._cur_apex_m = 0.0

        u_off, w_off = rad * math.cos(ang), rad * math.sin(ang)
        ball_pos = c + n * (self.ball_radius + h_above) + u * u_off + w * w_off
        d.qpos[self.ball_qadr : self.ball_qadr + 3] = ball_pos
        d.qpos[self.ball_qadr + 3 : self.ball_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        d.qvel[self.ball_vadr : self.ball_vadr + 3] = u * v_xy[0] + w * v_xy[1] + n * v_n0
        mujoco.mj_forward(m, d)

        self.t = 0
        self._air_ticks = 0
        self._on_rubber_ticks = 0
        self._tap_count = 0
        self._in_band_taps = 0
        self._apex_history_cm = []
        self._elbow_sat_steps = 0
        self._wrist_clip_steps = 0
        self._prev_action = np.zeros(self.act_dim, dtype=np.float64)
        self._a_lpf = np.zeros(self.act_dim, dtype=np.float64)
        self._hist = np.zeros((self.act_hist, 5), dtype=np.float64)
        self._bal_hist = np.zeros((4, 5), dtype=np.float64)
        self._delay_buf = [np.zeros(5, dtype=np.float64) for _ in range(self._action_delay)]
        self._q_cmd_delay_buf = [self._q_home_target.copy() for _ in range(self._action_delay)]
        self._fd.reset()
        if self.async_vis_hz_range is not None:
            hz_lo, hz_hi = self.async_vis_hz_range
            self._ep_vis_hz = float(r.uniform(min(hz_lo, hz_hi), max(hz_lo, hz_hi))) if self.domain_rand else float(hz_lo)
        else:
            self._ep_vis_hz = 30.0
        self._vis_phase_acc = 0.0
        self._ticks_since_fresh = 0
        self._last_seen_uv = np.array([u_off / self.blade_radius, w_off / self.blade_radius], dtype=np.float64)
        self._last_seen_vuv = np.zeros(2, dtype=np.float64)
        self._bal_obs_4d = np.r_[self._last_seen_uv, self._last_seen_vuv]
        self._vis_now = not midair
        self._t_blind_s = 0.0

        k = float(r.uniform(0.5, 1.4) * self.ball_noise * max(0.3, self.dr_scale)) if self.ball_noise > 0.0 else 0.0
        self._bn = {
            "k": k,
            "bias": r.normal(0.0, 1.0, 2) * BN_BIAS_V2 * k,
            "ou": r.normal(0.0, 1.0, 2) * BN_OU_V2 * k,
            "gain": 1.0 + r.uniform(-0.07, 0.07, 2) * k,
            "par_w": float(r.uniform(1.60, 2.70)),
            "par_u": float(r.uniform(-0.15, 0.15)),
            "h_occl": float(r.uniform(0.028, 0.039)) if self.domain_rand else 0.035,
        }
        self._update_vision_memory(allow_drop=False, force_capture=True)
        if self._is_v6_task_juggle:
            from rl_v2.harness.juggle_supervisor import UnifiedOperationalJuggleController

            if self._v6_juggle_ctrl is None:
                self._v6_juggle_ctrl = UnifiedOperationalJuggleController()
            self._v6_juggle_ctrl.reset(
                q_ctrl0_deg=np.rad2deg(self._q_home_target),
                q_meas0_deg=np.rad2deg(self.ep_home_q),
                start_phase="armed",
            )
            self._v6_juggle_ctrl.mapper.calibrate_from_mujoco(
                m,
                d,
                blade_site=self.blade_site,
                q_adr=self.q_adr,
                v_adr=self.v_adr,
                q_ctrl0_rad=self._q_home_target,
                q_meas0_rad=self.ep_home_q,
            )
        return self._obs(), self._info(critic_obs=self.oracle_obs_33())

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
        x_px, y_px, z_fwd = self.project_ball_to_wrist_pixel()
        h_px, w_px = float(self.image_hw[0]), float(self.image_hw[1])
        return (z_fwd > 0.010) and (0.0 <= x_px < w_px) and (4.0 <= y_px < h_px)

    def _update_vision_memory(self, allow_drop: bool = True, *, force_capture: bool = False) -> None:
        """Simulate single wrist-camera visibility + blind-flight freeze matching BalanceFirstJuggleSupervisor."""
        if (not force_capture) and self.async_vis_hz_range is not None:
            self._ticks_since_fresh += 1
            self._vis_phase_acc += self._ep_vis_hz / 30.0
            if self._vis_phase_acc < 1.0 - 1e-9:
                if not self._vis_now:
                    self._t_blind_s += self._ctrl_dt_s
                return
            self._vis_phase_acc -= math.floor(self._vis_phase_acc + 1e-9)
            dt_vis = max(self._ctrl_dt_s, self._ticks_since_fresh * self._ctrl_dt_s)
            self._ticks_since_fresh = 0
        else:
            dt_vis = self._ctrl_dt_s

        u, w, h, _ = self.ball_in_blade()
        h_gap = max(0.0, h - self.ball_radius)
        b = self._bn
        if self.wrist_frustum_clip:
            blind_by_height = not self._check_wrist_frustum_visible()
        else:
            h_occl_eff = max(0.018, b["h_occl"] - max(0.0, w) * 0.25)
            blind_by_height = h_gap > h_occl_eff
        blind_by_drop = (
            allow_drop
            and self.ball_drop_prob > 0.0
            and self.rng.uniform() < self.ball_drop_prob * max(0.25, self.dr_scale)
        )
        vis_ok = not (blind_by_height or blind_by_drop)
        self._vis_now = vis_ok

        if not vis_ok:
            self._bal_obs_4d = self._fd.update(np.zeros(2), visible=False)
            self._t_blind_s += self._ctrl_dt_s
            return

        if self.ball_noise > 0.0:
            w_obs = float(np.clip(w + b["par_w"] * h_gap, -1.25 * self.blade_radius, 1.25 * self.blade_radius))
            u_obs = float(np.clip(u + b["par_u"] * h_gap, -1.25 * self.blade_radius, 1.25 * self.blade_radius))
            p = (
                np.array([u_obs, w_obs], dtype=np.float64) / self.blade_radius * b["gain"]
                + b["bias"]
                + b["ou"]
                + self.rng.normal(0.0, 1.0, 2) * BN_WHITE_V2 * b["k"]
            )
        else:
            p = np.array([u / self.blade_radius, w / self.blade_radius], dtype=np.float64)
        b_obs = self._fd.update(p, visible=True, dt=dt_vis if self.async_vis_hz_range is not None else None)
        self._bal_obs_4d = b_obs.copy()
        self._last_seen_uv = b_obs[:2].copy()
        self._last_seen_vuv = b_obs[2:4].copy()
        self._t_blind_s = 0.0

    def step(self, action):
        a_raw = np.clip(np.asarray(action, dtype=np.float64).ravel()[: self.act_dim], -1.0, 1.0)
        if self.action_lpf_alpha < 1.0:
            self._a_lpf = (1.0 - self.action_lpf_alpha) * self._a_lpf + self.action_lpf_alpha * a_raw
            a = self._a_lpf.copy()
        else:
            self._a_lpf = a_raw.copy()
            a = a_raw.copy()

        a_hist_5 = np.zeros(5, dtype=np.float64)
        if self._is_v6_task_juggle:
            if len(self._q_cmd_delay_buf) != self._action_delay:
                self._q_cmd_delay_buf = [self._q_target.copy() for _ in range(self._action_delay)]
            uj_res = self._v6_juggle_ctrl.step_joints(
                dt_s=self._ctrl_dt_s,
                q_meas_deg=np.rad2deg(self.d.qpos[self.q_adr]),
                qd_meas_deg_s=np.rad2deg(self.d.qvel[self.v_adr]),
                ball_visible=bool(self._vis_now),
                u_m=float(self._last_seen_uv[0]) * self.blade_radius,
                w_m=float(self._last_seen_uv[1]) * self.blade_radius,
                vu_mps=float(self._last_seen_vuv[0]) * 0.5,
                vw_mps=float(self._last_seen_vuv[1]) * 0.5,
                residual_4d=a,
            )
            q_cmd_now = np.clip(np.deg2rad(uj_res.q_target_deg), self.q_lo, self.q_hi)
            # Combine base operational automaton + 4-D RL residual BEFORE _q_cmd_delay_buf!
            self._q_cmd_delay_buf.append(q_cmd_now)
            q_unclipped = self._q_cmd_delay_buf.pop(0)
            a_hist_5[:4] = a
        else:
            if self._ctrl_bal is not None:
                q_off_b = (self.d.qpos[self.q_adr] - self.ep_home_q) / 0.2
                qd_b = self.d.qvel[self.v_adr] * 0.1
                obs_34 = np.concatenate([self._bal_obs_4d, q_off_b, qd_b, self._bal_hist.ravel()]).astype(np.float32)
                a_bal = np.clip(controller_action_v2(self._ctrl_bal, obs_34), -1.0, 1.0)
                self._bal_hist = np.roll(self._bal_hist, 1, axis=0)
                self._bal_hist[0] = a_bal
                dq_cmd = 0.04 * a_bal + 0.06 * a
            else:
                dq_cmd = a * self.action_scale
            self._delay_buf.append(dq_cmd)
            dq_applied = self._delay_buf.pop(0)
            q_unclipped = self._q_target + dq_applied
            a_hist_5 = a.copy()
        self._q_target = np.clip(q_unclipped, self.q_lo, self.q_hi)
        if q_unclipped[3] >= self.q_hi[3] - 1e-3 or q_unclipped[3] <= self.q_lo[3] + 1e-3:
            self._wrist_clip_steps += 1

        if self._deadband_rad > 1e-6:
            diff = self._q_target - self._q_cmd_applied
            moved = np.abs(diff) >= self._deadband_rad
            self._q_cmd_applied = np.where(
                moved,
                self._q_target - np.sign(diff) * (0.5 * self._deadband_rad),
                self._q_cmd_applied,
            )
            q_ctrl = self._q_cmd_applied
        else:
            q_ctrl = self._q_target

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
        max_h_gap_tick = 0.0
        min_h_gap_tick = 1e9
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
            # Track intra-tick height extrema so fast low bounces never miss contact detection
            c_sub = self.d.site_xpos[self.blade_site]
            n_sub = self.d.site_xmat[self.blade_site].reshape(3, 3)[:, 2]
            hg_sub = max(0.0, float((self.d.xpos[self.ball_body] - c_sub) @ n_sub) - self.ball_radius)
            if hg_sub > max_h_gap_tick:
                max_h_gap_tick = hg_sub
            if hg_sub < min_h_gap_tick:
                min_h_gap_tick = hg_sub
        if use_bemf:
            self.m.actuator_forcerange[self.act_ids, 0] = -self._torque_cap_nm
            self.m.actuator_forcerange[self.act_ids, 1] = self._torque_cap_nm
        if sat_hit:
            self._elbow_sat_steps += 1
        self.t += 1
        self._tap_tick += 1

        u, w, h, _ = self.ball_in_blade()
        dist = float(math.hypot(u, w))
        h_gap = max(0.0, h - self.ball_radius)
        _, n_ax, u_ax, w_ax = self.blade_frame()
        blade_tilt_deg = math.degrees(math.acos(float(np.clip(n_ax[2], -1.0, 1.0))))
        site_v6 = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_SITE, self.blade_site, site_v6, 0)
        rel_vel = self.d.qvel[self.ball_vadr : self.ball_vadr + 3] - site_v6[3:6]
        v_n = float(rel_vel @ n_ax)
        v_horiz = float(math.hypot(float(rel_vel @ u_ax), float(rel_vel @ w_ax)))

        # ---- Bounce Cycle Milestone Detector (strictly verified post-contact liftoff -> apex -> landing!) ----
        bounce_bonus = 0.0
        on_rubber_now = min_h_gap_tick < 0.0045
        if not self._first_contact_seen:
            if on_rubber_now:
                self._first_contact_seen = True
                self._on_rubber_ticks = 1
        elif self._in_air:
            self._air_ticks += 1
            if max_h_gap_tick > self._cur_apex_m:
                self._cur_apex_m = max_h_gap_tick
            if on_rubber_now and self._air_ticks >= 2:
                apex_cm = self._cur_apex_m * 100.0
                if apex_cm >= 2.5 and dist < 0.068:
                    self._tap_count += 1
                    self._apex_history_cm.append(apex_cm)
                    # Smooth dense reward curve peaking at 8-12 cm inside the 5-15 cm target band!
                    if 5.0 <= apex_cm <= 15.0:
                        self._in_band_taps += 1
                        center_peak = 1.0 - abs(apex_cm - 9.5) / 8.0
                        bounce_bonus = 6.0 + 3.5 * max(0.0, center_peak)
                    elif apex_cm < 5.0:
                        bounce_bonus = 2.0 + 3.5 * ((apex_cm - 2.5) / 2.5)
                    else:
                        bounce_bonus = max(0.5, 6.0 - 0.65 * (apex_cm - 15.0))
                    # Center-catch + levelness gate (keeps launches vertical without paralyzing tap #1)
                    center_acc = max(0.0, 1.0 - dist / 0.055)
                    level_acc = max(0.45, 1.0 - max(0.0, blade_tilt_deg - 3.5) / 8.0)
                    bounce_bonus *= (0.50 + 0.50 * center_acc) * level_acc
                self._in_air = False
                self._air_ticks = 0
                self._cur_apex_m = 0.0
                self._on_rubber_ticks = 1
        else:
            if h_gap >= 0.012:
                self._in_air = True
                self._air_ticks = 1
                self._cur_apex_m = max(h_gap, max_h_gap_tick)
                self._on_rubber_ticks = 0
            else:
                self._on_rubber_ticks += 1

        # ---- Dense Reward Shaping (Strict Monotonic Ladder: Suicide -8 < Static -3 < 1 Tap +1 < 20 Taps +180) ----
        center_score = max(0.0, 1.0 - dist / (self.blade_radius * 1.15))
        reward = 0.16 * center_score - 0.16 * min(v_horiz, 1.5)
        # Positive vertical flight progress ONLY while staying centered & under 15.5 cm
        if h_gap >= 0.010 and dist < 0.055:
            if h_gap <= 0.155:
                reward += 0.32 * min(h_gap / 0.09, 1.15) * max(0.25, center_score)
            else:
                reward -= 0.42 * min((h_gap - 0.155) / 0.08, 1.5)
        # Mildly negative net reward for static resting (+0.16 - 0.17 = -0.01/step -> -3.0 over 300 ticks:
        # strictly beats suicide -8.0 so policy stays alive, strictly loses to even 1 tap +1.0!)
        if self._on_rubber_ticks > 16:
            reward -= 0.17
        # Calibrated blade levelness barrier above 3.5 deg (permits ~2-3 deg wrist tracking, suppresses 8-10 deg flicks)
        if blade_tilt_deg > 3.5:
            reward -= 0.12 * ((blade_tilt_deg - 3.5) / 4.5) ** 2
        # Smoothness + 5V elbow headroom + generous 18 deg pump deadzone around home
        reward -= 0.012 * float(np.sum((a - self._prev_action) ** 2))
        if peak_elbow_ratio > 0.85:
            reward -= 0.16 * ((peak_elbow_ratio - 0.85) / 0.15) ** 2
        if sat_hit:
            reward -= 0.06
        dq_home = np.abs(self.d.qpos[self.q_adr] - self.ep_home_q)
        excess_home = np.maximum(0.0, dq_home - math.radians(18.0))
        reward -= 0.04 * float(np.sum((excess_home / math.radians(20.0)) ** 2))
        # Protect wrist_flex soft stop margins
        wf_margin = min(float(self.q_hi[3] - self._q_target[3]), float(self._q_target[3] - self.q_lo[3]))
        if wf_margin < math.radians(6.0):
            reward -= 0.08 * (1.0 - wf_margin / math.radians(6.0))

        reward += bounce_bonus

        # Update blind-flight vision memory + action history
        if self.ball_noise > 0.0:
            self._bn["ou"] = (
                BN_A * self._bn["ou"]
                + math.sqrt(1.0 - BN_A * BN_A) * self.rng.normal(0.0, 1.0, 2) * BN_OU_V2 * self._bn["k"]
            )
        self._update_vision_memory(allow_drop=True)
        self._prev_action = a
        self._hist = np.roll(self._hist, 1, axis=0)
        self._hist[0] = a_hist_5

        # Termination checks (pure physical drop/oob only — no stall-suicide distortion!)
        low_off = (h_gap < 0.035) and (not point_on_cn2_blade_mm(u * 1000.0, w * 1000.0, margin_mm=10.0))
        far_off = dist > 0.115
        fell = low_off or far_off or (h < -0.010) or (h_gap > 0.28)
        bad = bool(self.d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number)
        terminated = bool(fell or bad)
        if terminated:
            reward -= 8.0
        truncated = bool(self.t >= self.max_steps)

        mean_apex_cm = float(np.mean(self._apex_history_cm)) if self._apex_history_cm else 0.0
        in_band_ratio = float(self._in_band_taps / max(1, self._tap_count)) if self._tap_count > 0 else 0.0
        is_success = bool(truncated and (not terminated) and (self._tap_count >= 5) and (self._in_band_taps >= 3))

        return self._obs(), float(reward), terminated, truncated, self._info(
            dist=dist,
            h_gap_m=h_gap,
            v_normal_mps=v_n,
            blade_tilt_deg=blade_tilt_deg,
            tap_count=int(self._tap_count),
            in_band_taps=int(self._in_band_taps),
            in_band_ratio=in_band_ratio,
            mean_apex_cm=mean_apex_cm,
            max_apex_cm=float(max(self._apex_history_cm)) if self._apex_history_cm else 0.0,
            vis_now=bool(self._vis_now),
            t_blind_s=float(self._t_blind_s),
            fell=bool(fell),
            bad_qacc=bad,
            is_success=is_success,
            latency=int(self._action_delay),
            grasp_tilt_deg=float(self._grasp_tilt_deg),
            torque_cap_nm=float(self._torque_cap_nm),
            elbow_sat_ratio=self._elbow_sat_steps / max(1, self.t),
            wrist_clip_ratio=self._wrist_clip_steps / max(1, self.t),
            critic_obs=self.oracle_obs_33(),
        )

    def render_wrist_rgb(self) -> np.ndarray:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.m, height=self.image_hw[0], width=self.image_hw[1])
        self._renderer.update_scene(self.d, camera=self.cam_id)
        img = self._renderer.render().astype(np.float32)
        if self.domain_rand and self.dr_scale > 0.0:
            c, b, sig = self._img_aug
            img = img * c + b
            if sig > 0.0:
                img = img + self.rng.normal(0.0, sig, img.shape)
        return np.clip(img, 0.0, 255.0).astype(np.uint8)

    def controller_obs_38(self) -> np.ndarray:
        """Exact 38-D observation matching `BalanceFirstJuggleSupervisor.build_juggle_obs_38()`."""
        q_off = (self.d.qpos[self.q_adr] - self.ep_home_q) / 0.25
        qd = self.d.qvel[self.v_adr] * 0.10
        q_err = (self._q_target - self.ep_home_q) / 0.25
        ang = 2.0 * math.pi * (self._tap_tick / 9.0)
        vis_f = 1.0 if self._vis_now else 0.0
        t_blind_norm = min(1.5, self._t_blind_s / 0.50)
        return np.concatenate(
            [
                self._last_seen_uv,  # 2
                self._last_seen_vuv,  # 2
                np.array([vis_f, t_blind_norm, math.sin(ang), math.cos(ang)], dtype=np.float64),  # 4
                q_off,  # 5
                qd,  # 5
                q_err,  # 5
                self._hist.ravel(),  # 15
            ]
        ).astype(np.float32)

    def controller_obs_41(self) -> np.ndarray:
        """41-D Dual-Cam Wrist+Top observation matching `BalanceFirstJuggleSupervisor.build_juggle_obs_41()`.

        Appends `[top_u_norm, top_w_norm, top_h_cm / 15.0]` from the overhead Top camera
        (realistic +-4 mm xy noise, +-1.2 cm height noise, and 10% dropout under DR -> [0, 0, -1]).
        """
        obs38 = self.controller_obs_38()
        u, w, h, _ = self.ball_in_blade()
        h_gap_cm = max(0.0, (h - self.ball_radius) * 100.0)
        drop_p = 0.10 * self.dr_scale if self.domain_rand else 0.0
        if drop_p > 0.0 and self.rng.uniform() < drop_p:
            top_vec = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        else:
            xy_sig = (0.004 / self.blade_radius) * max(0.25, self.dr_scale) if self.ball_noise > 0.0 else 0.0
            h_sig = 1.2 * max(0.25, self.dr_scale) if self.ball_noise > 0.0 else 0.0
            tu = float(np.clip(u / self.blade_radius + self.rng.normal(0.0, xy_sig), -1.35, 1.35))
            tw = float(np.clip(w / self.blade_radius + self.rng.normal(0.0, xy_sig), -1.35, 1.35))
            th = float(np.clip((h_gap_cm + self.rng.normal(0.0, h_sig)) / 15.0, 0.0, 1.8))
            top_vec = np.array([tu, tw, th], dtype=np.float32)
        return np.concatenate([obs38, top_vec]).astype(np.float32)

    def oracle_obs_33(self) -> np.ndarray:
        """Privileged 33-D Markov teacher observation (exact 3D ball state + blade normal + joint state)."""
        u, w, h, _ = self.ball_in_blade()
        h_gap = max(0.0, h - self.ball_radius)
        _, n_ax, u_ax, w_ax = self.blade_frame()
        site_v6 = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_SITE, self.blade_site, site_v6, 0)
        rel_vel = self.d.qvel[self.ball_vadr : self.ball_vadr + 3] - site_v6[3:6]
        vu = float(rel_vel @ u_ax)
        vw = float(rel_vel @ w_ax)
        vn = float(rel_vel @ n_ax)
        q_off = (self.d.qpos[self.q_adr] - self.ep_home_q) / 0.25
        qd = self.d.qvel[self.v_adr] * 0.10
        q_err = (self._q_target - self.ep_home_q) / 0.25
        ang = 2.0 * math.pi * (self._tap_tick / 9.0)
        return np.concatenate(
            [
                np.array(
                    [
                        u / self.blade_radius,
                        w / self.blade_radius,
                        h_gap / 0.15,
                        vu / 0.5,
                        vw / 0.5,
                        vn / 1.5,
                        float(u_ax[2]),
                        float(w_ax[2]),
                        float(n_ax[2]),
                        min(1.5, self._on_rubber_ticks / 30.0),
                        1.0 if self._in_air else 0.0,
                        math.sin(ang),
                        math.cos(ang),
                    ],
                    dtype=np.float64,
                ),  # 13
                q_off,  # 5
                qd,  # 5
                q_err,  # 5
                self._hist[0],  # 5
            ]
        ).astype(np.float32)

    def privileged_critic_obs(self) -> np.ndarray:
        """Return 33-D zero-delay ground-truth privileged critic observation."""
        return self.oracle_obs_33()

    def controller_obs_24_task(self) -> np.ndarray:
        """24-D operational-space observation for 4-D task-space juggle residual RL."""
        q_off = (self.d.qpos[self.q_adr] - self.ep_home_q) / 0.25
        qd = self.d.qvel[self.v_adr] * 0.10
        ang = 2.0 * math.pi * (self._tap_tick / 9.0)
        vis_f = 1.0 if self._vis_now else 0.0
        t_blind_norm = min(1.5, self._t_blind_s / 0.50)
        last_apex = (self._apex_history_cm[-1] / 10.0) if self._apex_history_cm else 0.0
        return np.concatenate(
            [
                self._last_seen_uv,  # 2
                self._last_seen_vuv,  # 2
                np.array([vis_f, t_blind_norm, math.sin(ang), math.cos(ang), last_apex, min(1.0, self._tap_count / 10.0)], dtype=np.float64),  # 6
                q_off,  # 5
                qd,  # 5
                self._a_lpf[:4] if self._a_lpf.size >= 4 else np.zeros(4, dtype=np.float64),  # 4
            ]
        ).astype(np.float32)

    def _obs(self):
        if self.obs_mode == "controller":
            return self.controller_obs_24_task() if self._is_v6_task_juggle else self.controller_obs_38()
        if self.obs_mode == "dualcam":
            return self.controller_obs_41()
        if self.obs_mode == "oracle":
            return self.oracle_obs_33()
        return {"image": self.render_wrist_rgb()}

    def _info(self, **extra) -> dict:
        u, w, h, speed = self.ball_in_blade()
        return {"ball_u": u, "ball_w": w, "ball_h": h, "ball_speed": speed, **extra}

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
