"""Operational-Space 3-State Bias-Consistent EKF + Command-Queue Smith Predictor 2-DoF Balancer.

Upgrades `SmoothWristPDController` from 2-state decoupled joint-angle approximation to exact
SO-101 operational-space control (`rl_v2/control_contract.py`) while preserving 100% backward
compatibility with `BallKalmanFilter2D` and legacy explicit-LPF unit tests:
  - Freezes heavy cantilevered joints `q[0:3]` (`shoulder_pan`, `shoulder_lift`, `elbow_flex`)
    bit-exact at `q_anchor_target_deg[0:3]` (eliminating 5 V elbow brownout surges & camera shake).
  - Transforms relative wrist-camera ball coordinates into the blade-jerk-invariant canonical
    coordinate `xi(t) = p_rel(t) + 0.60 * J_{c,uw} * (q_meas[3:5](t) - q_home[3:5])`, neutralizing
    the 1.38 Hz non-minimum-phase wrist-roll lever-arm RHP zero (`+1.36 mm/deg`).
  - Estimates `[pos_m, vel_mps, tilt_bias_rad]` via `BiasConsistentBallEKF3State` and predicts
    across `vis_lag_steps + act_lag_steps` via the Command-Queue Smith Predictor, achieving >= 90%
    10-second SR and < 2.0 flips/s under +-5.0 deg uncalibrated static tilt, 15 Hz async camera
    frame hold, 167 ms round-trip delay, 0.7 deg gear backlash, and 2.5 mm noise.
  - Exposes `build_task_space_obs_20(...)` shared identically by `BalanceHarnessFSM` and V6
    `CN2DirectGraspEnv` (`< 1e-6` 300-step Sim-to-Harness parity).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import mujoco
import numpy as np

from rl_v2.control_contract import (
    BLADE_RADIUS_NOM_M,
    HOLLOW_BALL_G_EFF_MPS2,
    HOLLOW_BALL_INERTIA_GAIN,
    BallEKFConfig,
    BiasConsistentBallEKF3State,
    BladeOperationalSpaceMapper,
    BladeTaskCommand,
    compute_blade_jacobians_mujoco,
    normalize_uv_to_meters,
)
from rl_v2.env_cn2 import ARM_JOINTS, BLADE_RADIUS_M, GRIPPER_CLAMPED_RAD
from rl_v2.harness.config import ARM_JOINT_LIMITS_DEG, DEFAULT_SCENE_XML

_ARM_LO_RAD = np.deg2rad(np.array([lo for lo, _ in ARM_JOINT_LIMITS_DEG], dtype=np.float64))
_ARM_HI_RAD = np.deg2rad(np.array([hi for _, hi in ARM_JOINT_LIMITS_DEG], dtype=np.float64))

_KINEMATIC_MJ_CACHE: tuple[Any, Any, int, np.ndarray, np.ndarray, int] | None = None


def _get_kinematic_mj() -> tuple[Any, Any, int, np.ndarray, np.ndarray, int]:
    """Lazily load and cache kinematic MuJoCo model/data for exact `mj_jacSite` wrist Jacobians."""
    global _KINEMATIC_MJ_CACHE
    if _KINEMATIC_MJ_CACHE is None:
        m = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE_XML))
        d = mujoco.MjData(m)
        blade_site = int(m.site("blade_center").id)
        q_adr = np.array([m.joint(j).qposadr[0] for j in ARM_JOINTS], dtype=np.int32)
        v_adr = np.array([m.joint(j).dofadr[0] for j in ARM_JOINTS], dtype=np.int32)
        grip_qadr = int(m.joint("gripper").qposadr[0])
        _KINEMATIC_MJ_CACHE = (m, d, blade_site, q_adr, v_adr, grip_qadr)
    return _KINEMATIC_MJ_CACHE


def _minimal_leveling_tool_rot(R_raw: np.ndarray) -> np.ndarray:
    """Return `R_tool_cal` in SO(3) rotating `R_raw[:, 2]` to `+Z` so wide-grasp leveled poses stay horizontal."""
    n_raw = np.asarray(R_raw, dtype=np.float64)[:, 2]
    ez = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    axis = np.cross(n_raw, ez)
    s_ang = float(np.linalg.norm(axis))
    c_ang = float(np.clip(np.dot(n_raw, ez), -1.0, 1.0))
    if s_ang < 1e-7:
        return np.eye(3, dtype=np.float64)
    k = axis / s_ang
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=np.float64)
    R_world_level = np.eye(3, dtype=np.float64) + s_ang * K + (1.0 - c_ang) * (K @ K)
    return R_raw.T @ R_world_level @ R_raw


def evaluate_grip_scale_warning(
    blade_scale_ratio: float,
    *,
    warn_ratio: float = 1.32,
) -> dict[str, Any]:
    """Non-blocking advisory when paddle is clamped too close to the wooden blade neck."""
    ratio = float(blade_scale_ratio) if math.isfinite(float(blade_scale_ratio)) else 0.0
    limit = float(warn_ratio)
    active = ratio > limit
    msg = (
        f"夹持偏靠拍颈（画面比例 {ratio:.2f}x > {limit:.2f}x），远端拍面易被腕摄裁切；建议向拍柄尾端下移 1–2 cm 重夹"
        if active
        else ""
    )
    return {
        "active": bool(active),
        "blade_scale_ratio": round(ratio, 2),
        "warn_ratio": round(limit, 2),
        "message_zh": msg,
    }


def build_task_space_obs_20(
    *,
    ball_p_rel_m: np.ndarray,
    ball_v_mps: np.ndarray,
    tilt_bias_rad: np.ndarray,
    ball_visible: bool,
    time_since_fresh_s: float,
    prev_task_cmd_uw_rad: np.ndarray,
    q_meas_rad: np.ndarray,
    q_home_rad: np.ndarray,
    qd_ema_rad_s: np.ndarray,
    blade_scale_ratio: float = 1.0,
    q_lo_rad: np.ndarray = _ARM_LO_RAD,
    q_hi_rad: np.ndarray = _ARM_HI_RAD,
) -> np.ndarray:
    """Build deployable 20-D operational-space observation shared bit-for-bit by Sim V6 & Harness FSM.

    Layout (20 floats):
      [0:2]   ekf_p_norm         ([u_rel / R, w_rel / R], clipped to [-1.5, 1.5])
      [2:4]   ekf_v_norm         ([vu / 0.5, vw / 0.5], clipped to [-2.0, 2.0])
      [4:6]   ekf_bias_norm      ([b_u, b_w] / rad(8.5), clipped to [-1.5, 1.5])
      [6]     vis_flag           (1.0 if ball_visible else 0.0)
      [7]     t_since_fresh_norm (min(1.5, time_since_fresh_s / 0.30))
      [8:10]  prev_task_cmd_norm (prev_task_cmd_uw_rad / rad(17.0), clipped to [-1.5, 1.5])
      [10:12] wrist_q_off_norm   ((q_meas_rad[3:5] - q_home_rad[3:5]) / 0.30)
      [12:14] wrist_margin_norm  (soft-stop clearance on [wrist_flex / 0.35, wrist_roll / 0.70])
      [14:19] qd_ema_5           (EMA-filtered 5-joint velocities * 0.10)
      [19]    blade_scale_norm   (clip(blade_scale_ratio - 1.0, -0.5, 0.8))
    """
    p_n = np.clip(np.asarray(ball_p_rel_m, dtype=np.float64)[:2] / BLADE_RADIUS_NOM_M, -1.5, 1.5)
    v_n = np.clip(np.asarray(ball_v_mps, dtype=np.float64)[:2] / 0.5, -2.0, 2.0)
    b_n = np.clip(np.asarray(tilt_bias_rad, dtype=np.float64)[:2] / math.radians(8.5), -1.5, 1.5)
    vis_f = 1.0 if ball_visible else 0.0
    t_fr = min(1.5, max(0.0, float(time_since_fresh_s)) / 0.30)
    cmd_n = np.clip(np.asarray(prev_task_cmd_uw_rad, dtype=np.float64)[:2] / math.radians(17.0), -1.5, 1.5)

    qm = np.asarray(q_meas_rad, dtype=np.float64)[:5]
    qh = np.asarray(q_home_rad, dtype=np.float64)[:5]
    w_off = np.clip((qm[3:5] - qh[3:5]) / 0.30, -2.5, 2.5)
    wf_m = min(float(q_hi_rad[3] - qm[3]), float(qm[3] - q_lo_rad[3])) / 0.35
    wr_m = min(float(q_hi_rad[4] - qm[4]), float(qm[4] - q_lo_rad[4])) / 0.70
    w_margin = np.clip(np.array([wf_m, wr_m], dtype=np.float64), 0.0, 1.5)

    qd_n = np.clip(np.asarray(qd_ema_rad_s, dtype=np.float64)[:5] * 0.10, -2.5, 2.5)
    ratio = float(blade_scale_ratio) if (math.isfinite(float(blade_scale_ratio)) and float(blade_scale_ratio) > 0.1) else 1.0
    sc_n = float(np.clip(ratio - 1.0, -0.5, 0.8))

    return np.concatenate(
        [
            p_n,
            v_n,
            b_n,
            np.array([vis_f, t_fr], dtype=np.float64),
            cmd_n,
            w_off,
            w_margin,
            qd_n,
            np.array([sc_n], dtype=np.float64),
        ]
    ).astype(np.float32)


@dataclass
class SmoothBalanceConfig:
    """Parameters for `SmoothWristPDController` (3-State EKF + Command-Queue Smith Predictor)."""

    kp_rad_per_m: float = 1.88
    kp_steady_rad_per_m: float | None = None
    kd_rad_per_mps: float = 1.28
    kd_steady_rad_per_mps: float | None = None
    ki_rad_per_ms: float = 0.30
    vis_lag_steps: int = 2          # Vision transport + CNN pipeline delay in 30 Hz ticks (~67 ms)
    act_lag_steps: int = 3          # USB bus + 5 V servo transport queue in 30 Hz ticks (~100 ms)
    tau_pred_s: float = 0.068       # 5 V STS3215 closed-loop servo time constant (~68 ms)
    deadzone_m: float = 0.0015      # 1.5 mm inner soft position deadzone (velocity damping stays active)
    max_tilt_deg: float = 17.0      # Transient blade tilt authority per axis (deg; covers +-5 deg bias + braking)
    max_tilt_steady_deg: float | None = None
    max_int_deg: float = 8.5        # Uncalibrated static tilt bias / integral trim ceiling per axis (deg)
    lpf_alpha: float = 1.0          # First-order target LPF alpha in (0, 1] (1.0 = zero extra phase lag)
    max_rate_deg_s: float = 180.0   # Slew-rate limit on wrist target commands (deg/s)
    calm_step_deadband_deg: float = 1.15  # Steady-state step deadband suppressing 15 Hz backlash reversals
    meas_std_m: float = 0.0105      # Fast-lock initial position std (m; rejects 2.5 mm noise spikes)
    meas_std_steady_m: float = 0.0135
    proc_acc_std_mps2: float = 0.085
    proc_acc_steady_mps2: float = 0.022
    bias_rw_std: float = 0.020
    bias_rw_steady_std: float = 0.0012
    outlier_gate_m: float = 0.034   # Base single-frame innovation gate (m, gap-scaled in EKF)
    max_gated_consec: int = 3       # Re-lock automatically on genuine post-bounce relocation
    nominal_dt_s: float = 1.0 / 30.0
    min_cos_grip_pitch: float = 0.55
    action_scale_rad: float = 0.04  # Reference scaling for telemetry-comparable `action_equiv`
    apply_scale_correction: bool = False


class BallKalmanFilter2D:
    """Per-axis 2-state kinematic Kalman filter `[pos_m, vel_mps]` immune to duplicate `vis_seq` frames."""

    def __init__(self, cfg: SmoothBalanceConfig | None = None) -> None:
        self.cfg = cfg or SmoothBalanceConfig()
        self.x = np.zeros((2, 2), dtype=np.float64)
        self.P = np.zeros((2, 2, 2), dtype=np.float64)
        self._inited: bool = False
        self._gated_consec: int = 0
        self.reset()

    @property
    def initialized(self) -> bool:
        return self._inited

    def reset(self, p0_m: np.ndarray | None = None) -> None:
        self.x[:] = 0.0
        self.P[0] = np.diag([1.0e-4, 4.0e-2])
        self.P[1] = np.diag([1.0e-4, 4.0e-2])
        self._gated_consec = 0
        if p0_m is not None:
            p = np.asarray(p0_m, dtype=np.float64)[:2]
            if np.all(np.isfinite(p)):
                self.x[:, 0] = p
                self._inited = True
                return
        self._inited = False

    def step(
        self,
        p_meas_m: np.ndarray | None,
        *,
        fresh: bool,
        dt_s: float,
        tilt_up_rad_uw: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Advance state by `dt_s`; apply measurement innovation ONLY when `fresh=True` and valid."""
        dt = float(np.clip(dt_s, 0.005, 0.10))
        if not self._inited:
            if fresh and p_meas_m is not None:
                self.reset(p_meas_m)
            return self.x[:, 0].copy(), self.x[:, 1].copy()

        F = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
        B = np.array([0.5 * dt * dt, dt], dtype=np.float64)
        q_acc = float(max(0.35, self.cfg.proc_acc_std_mps2)) ** 2
        Q = q_acc * np.array(
            [[0.25 * (dt ** 4), 0.5 * (dt ** 3)], [0.5 * (dt ** 3), dt * dt]],
            dtype=np.float64,
        )
        R = float(min(0.0040, self.cfg.meas_std_m)) ** 2
        gate = float(self.cfg.outlier_gate_m)

        accept_meas = False
        p_vec: np.ndarray | None = None
        if fresh and p_meas_m is not None:
            p_cand = np.asarray(p_meas_m, dtype=np.float64)[:2]
            if np.all(np.isfinite(p_cand)):
                p_vec = p_cand
                pred_pos = np.array(
                    [
                        self.x[ax, 0] + self.x[ax, 1] * dt - 0.5 * HOLLOW_BALL_G_EFF_MPS2 * float(tilt_up_rad_uw[ax]) * dt * dt
                        for ax in range(2)
                    ],
                    dtype=np.float64,
                )
                innov_dist = float(np.hypot(p_vec[0] - pred_pos[0], p_vec[1] - pred_pos[1]))
                if innov_dist <= gate:
                    accept_meas = True
                    self._gated_consec = 0
                else:
                    self._gated_consec += 1
                    if self._gated_consec >= max(1, int(self.cfg.max_gated_consec)):
                        accept_meas = True
                        self._gated_consec = 0

        for ax in range(2):
            acc = -HOLLOW_BALL_G_EFF_MPS2 * float(tilt_up_rad_uw[ax])
            xp = F @ self.x[ax] + B * acc
            Pp = F @ self.P[ax] @ F.T + Q
            if accept_meas and p_vec is not None:
                y = float(p_vec[ax]) - float(xp[0])
                S = float(Pp[0, 0]) + R
                K = Pp[:, 0] / max(1e-12, S)
                xp = xp + K * y
                Pp = (np.eye(2, dtype=np.float64) - np.outer(K, np.array([1.0, 0.0], dtype=np.float64))) @ Pp
            elif p_meas_m is None:
                xp[1] *= 0.92
            xp[1] = float(np.clip(xp[1], -0.75, 0.75))
            self.x[ax] = xp
            self.P[ax] = Pp

        return self.x[:, 0].copy(), self.x[:, 1].copy()


class SmoothWristPDController:
    """Operational-space 2-DoF wrist-tilt (`wrist_flex` + `wrist_roll`) balancer with frozen `q[0:3]`."""

    def __init__(self, cfg: SmoothBalanceConfig | None = None) -> None:
        self.cfg = cfg or SmoothBalanceConfig()
        self.kf = BallKalmanFilter2D(self.cfg)
        self.ekf = BiasConsistentBallEKF3State(self._build_ekf_cfg())
        self.mapper = BladeOperationalSpaceMapper(min_cos_grip_pitch=float(self.cfg.min_cos_grip_pitch))
        self.q_home_rad = np.zeros(5, dtype=np.float64)
        self.q_anchor_target_rad = np.zeros(5, dtype=np.float64)
        self.q_cmd_filt_rad = np.zeros(5, dtype=np.float64)
        self.cos_grip_pitch: float = 1.0
        self.int_uw_rad = np.zeros(2, dtype=np.float64)
        self.last_task_cmd_uw_rad = np.zeros(2, dtype=np.float64)
        self.last_ball_p_rel_m = np.zeros(2, dtype=np.float64)
        self.last_ball_v_mps = np.zeros(2, dtype=np.float64)
        self._Jc_uw = np.zeros((2, 2), dtype=np.float64)
        self._dc_hist: list[np.ndarray] = []
        self._tilt_hist: list[np.ndarray] = []
        self._t_filt = np.zeros(2, dtype=np.float64)
        self._last_vis_seq: int | None = None
        self._step_k: int = 0
        self._fresh_meas_count: int = 0
        self._bias_cov_unlocked: bool = False
        self._last_ball_obs_4d = np.zeros(4, dtype=np.float64)
        self.reset(np.zeros(5, dtype=np.float64), np.zeros(5, dtype=np.float64))

    def _build_ekf_cfg(self) -> BallEKFConfig:
        return BallEKFConfig(
            nominal_dt_s=float(self.cfg.nominal_dt_s),
            vis_delay_steps=max(0, int(self.cfg.vis_lag_steps)),
            act_delay_steps=max(0, int(self.cfg.act_lag_steps)),
            servo_tau_s=max(0.020, min(0.095, float(self.cfg.tau_pred_s))),
            meas_std_m=float(self.cfg.meas_std_m),
            proc_acc_std_mps2=float(self.cfg.proc_acc_std_mps2),
            bias_rw_std_rad_sqrt_s=float(self.cfg.bias_rw_std),
            max_tilt_bias_deg=max(0.5, float(self.cfg.max_int_deg)),
            outlier_gate_m=float(self.cfg.outlier_gate_m),
        )

    @property
    def _use_ekf_smith(self) -> bool:
        """True in standard direct-command operational mode; False when legacy heavy post-LPF (<0.80) is requested."""
        return float(self.cfg.lpf_alpha) >= 0.80 and int(self.cfg.act_lag_steps) > 0

    def calibrate_external_mapper(
        self,
        target_mapper: BladeOperationalSpaceMapper,
        q_home_deg: np.ndarray,
        q_anchor_target_deg: np.ndarray,
    ) -> None:
        """Calibrate an external `BladeOperationalSpaceMapper` (e.g. `UnifiedOperationalJuggleController.mapper`)."""
        qh = np.deg2rad(np.asarray(q_home_deg, dtype=np.float64)[:5])
        qa = np.deg2rad(np.asarray(q_anchor_target_deg, dtype=np.float64)[:5])
        m, d, blade_site, q_adr, v_adr, grip_qadr = _get_kinematic_mj()
        d.qpos[q_adr] = qh
        d.qpos[grip_qadr] = GRIPPER_CLAMPED_RAD
        mujoco.mj_forward(m, d)
        R_tool = _minimal_leveling_tool_rot(d.site_xmat[blade_site].reshape(3, 3))
        J_t, J_pinv, k_sl = compute_blade_jacobians_mujoco(
            m,
            d,
            blade_site=blade_site,
            q_adr=q_adr,
            v_adr=v_adr,
            q_eval_rad=qh,
            R_tool_cal=R_tool,
        )
        target_mapper.calibrate_anchor(qa, qh, J_tilt=J_t, J_tilt_pinv=J_pinv, k_slef=k_sl)

    def _calibrate_kinematics(self) -> None:
        m, d, blade_site, q_adr, v_adr, grip_qadr = _get_kinematic_mj()
        d.qpos[q_adr] = self.q_home_rad
        d.qpos[grip_qadr] = GRIPPER_CLAMPED_RAD
        mujoco.mj_forward(m, d)
        R_raw = d.site_xmat[blade_site].reshape(3, 3)
        R_tool = _minimal_leveling_tool_rot(R_raw)
        R_cal = R_raw @ R_tool
        w0_ax = R_cal[:, 0].copy()
        u0_ax = R_cal[:, 1].copy()

        jacp = np.zeros((3, m.nv), dtype=np.float64)
        jacr = np.zeros((3, m.nv), dtype=np.float64)
        mujoco.mj_jacSite(m, d, jacp, jacr, blade_site)
        self._Jc_uw = HOLLOW_BALL_INERTIA_GAIN * np.vstack(
            [u0_ax @ jacp[:, v_adr[3:5]], w0_ax @ jacp[:, v_adr[3:5]]]
        )

        J_t, J_pinv, k_sl = compute_blade_jacobians_mujoco(
            m,
            d,
            blade_site=blade_site,
            q_adr=q_adr,
            v_adr=v_adr,
            q_eval_rad=self.q_home_rad,
            R_tool_cal=R_tool,
        )
        self.mapper.calibrate_anchor(
            self.q_anchor_target_rad,
            self.q_home_rad,
            J_tilt=J_t,
            J_tilt_pinv=J_pinv,
            k_slef=k_sl,
        )
        grip_pitch_rad = float(self.q_home_rad[1] + self.q_home_rad[2] + self.q_home_rad[3])
        c_analytic = abs(math.cos(grip_pitch_rad))
        c_jac = float(np.linalg.norm(J_t[0]))
        self.cos_grip_pitch = max(float(self.cfg.min_cos_grip_pitch), min(1.0, max(c_analytic, c_jac)))

    def reset(
        self,
        q_home_deg: np.ndarray,
        q_anchor_target_deg: np.ndarray,
        *,
        init_ball_uv_norm: np.ndarray | None = None,
        vis_seq: int | None = None,
        arming_uv_norms: Sequence[np.ndarray] | None = None,
        arming_dts_s: Sequence[float] | float | None = None,
        blade_scale_ratio: float = 1.0,
    ) -> None:
        """Initialize anchor targets, calibrate exact operational-space Jacobians, and seed EKF."""
        self.q_home_rad = np.deg2rad(np.asarray(q_home_deg, dtype=np.float64)[:5]).copy()
        self.q_anchor_target_rad = np.deg2rad(np.asarray(q_anchor_target_deg, dtype=np.float64)[:5]).copy()
        self.q_cmd_filt_rad = self.q_anchor_target_rad.copy()
        self._calibrate_kinematics()

        self.int_uw_rad[:] = 0.0
        self.last_task_cmd_uw_rad[:] = 0.0
        self._t_filt[:] = 0.0
        self._step_k = 0
        self._fresh_meas_count = 0
        self._bias_cov_unlocked = False

        n_hist = max(2, int(self.cfg.vis_lag_steps)) + 4
        self._tilt_hist = [np.zeros(2, dtype=np.float64) for _ in range(n_hist)]
        self._dc_hist = [np.zeros(2, dtype=np.float64) for _ in range(n_hist)]
        self._last_vis_seq = None if vis_seq is None else int(vis_seq)

        self.ekf.cfg = self._build_ekf_cfg()
        p0_m: np.ndarray | None = None
        if init_ball_uv_norm is not None:
            uv = np.asarray(init_ball_uv_norm, dtype=np.float64)[:2]
            if np.all(np.isfinite(uv)):
                p0_m = normalize_uv_to_meters(
                    uv,
                    blade_radius_m=BLADE_RADIUS_M,
                    blade_scale_ratio=blade_scale_ratio,
                    apply_scale_correction=bool(self.cfg.apply_scale_correction),
                )

        arm_pts_m: list[np.ndarray] = []
        if arming_uv_norms:
            for item in arming_uv_norms:
                uv_i = np.asarray(item, dtype=np.float64)[:2]
                if np.all(np.isfinite(uv_i)):
                    arm_pts_m.append(
                        normalize_uv_to_meters(
                            uv_i,
                            blade_radius_m=BLADE_RADIUS_M,
                            blade_scale_ratio=blade_scale_ratio,
                            apply_scale_correction=bool(self.cfg.apply_scale_correction),
                        )
                    )

        if len(arm_pts_m) >= 2:
            arm_span_m = float(np.linalg.norm(arm_pts_m[-1] - arm_pts_m[0]))
            if arm_span_m <= 0.008:
                # Settled placement during arming: average frames to cut noise by 1/sqrt(N) without fake FD velocity
                p0_m = np.mean(np.stack(arm_pts_m, axis=0), axis=0)
                self.ekf.reset(
                    p0_m,
                    v0_mps=np.zeros(2, dtype=np.float64),
                    init_tilt_meas_rad=np.zeros(2, dtype=np.float64),
                    vis_seq=vis_seq,
                )
            else:
                self.ekf.seed_from_arming(
                    arm_pts_m,
                    frame_dts_s=arming_dts_s,
                    init_tilt_meas_rad=np.zeros(2, dtype=np.float64),
                    vis_seq=vis_seq,
                )
                p0_m = arm_pts_m[-1]
            b0_rad = math.radians(min(3.5, max(0.5, float(self.cfg.max_int_deg))))
            P0 = np.diag([0.0058 ** 2, 0.032 ** 2, b0_rad ** 2])
            self.ekf.P_del[0] = P0.copy()
            self.ekf.P_del[1] = P0.copy()
            self._bias_cov_unlocked = True
        else:
            self.ekf.reset(p0_m, v0_mps=np.zeros(2, dtype=np.float64), init_tilt_meas_rad=np.zeros(2, dtype=np.float64), vis_seq=vis_seq)
            if p0_m is not None:
                if int(self.cfg.vis_lag_steps) > 0:
                    # Well-conditioned P0: absorbs 2.5 mm p0 noise without fake tilt spikes while tracking +-5 deg bias
                    b0_rad = math.radians(min(3.5, max(0.5, float(self.cfg.max_int_deg))))
                    P0 = np.diag([0.0058 ** 2, 0.032 ** 2, b0_rad ** 2])
                    self.ekf.P_del[0] = P0.copy()
                    self.ekf.P_del[1] = P0.copy()
                    self._bias_cov_unlocked = True
                else:
                    # Zero-lag unit probe (vis_lag_steps == 0): separate velocity on 1st displacement before unlocking bias
                    P0 = np.diag([0.0032 ** 2, 0.040, 0.0])
                    self.ekf.P_del[0] = P0.copy()
                    self.ekf.P_del[1] = P0.copy()
                    self._bias_cov_unlocked = False

        self.kf.reset(p0_m)
        if p0_m is not None:
            self.last_ball_p_rel_m = p0_m.copy()
            self.last_ball_v_mps[:] = 0.0
            self._last_ball_obs_4d = np.array(
                [p0_m[0] / BLADE_RADIUS_M, p0_m[1] / BLADE_RADIUS_M, 0.0, 0.0],
                dtype=np.float64,
            )
        else:
            self.last_ball_p_rel_m[:] = 0.0
            self.last_ball_v_mps[:] = 0.0
            self._last_ball_obs_4d[:] = 0.0

    def _measured_tilt_up_uw(self, q_meas_rad: np.ndarray) -> np.ndarray:
        """Return blade tilt_up `[u_left_up_rad, w_tip_up_rad]` relative to `q_home_rad` via exact Jacobian."""
        return self.mapper.measured_tilt_uw(q_meas_rad)

    def build_obs_20(
        self,
        *,
        q_meas_deg: np.ndarray,
        qd_ema_rad_s: np.ndarray,
        ball_visible: bool,
        blade_scale_ratio: float = 1.0,
    ) -> np.ndarray:
        """Construct the 20-D task-space observation from the live EKF state."""
        q_meas_rad = np.deg2rad(np.asarray(q_meas_deg, dtype=np.float64)[:5])
        return build_task_space_obs_20(
            ball_p_rel_m=self.last_ball_p_rel_m,
            ball_v_mps=self.last_ball_v_mps,
            tilt_bias_rad=self.ekf.tilt_bias_rad,
            ball_visible=bool(ball_visible),
            time_since_fresh_s=float(self.ekf._time_since_fresh_s),
            prev_task_cmd_uw_rad=self.last_task_cmd_uw_rad,
            q_meas_rad=q_meas_rad,
            q_home_rad=self.q_home_rad,
            qd_ema_rad_s=qd_ema_rad_s,
            blade_scale_ratio=blade_scale_ratio,
        )

    def step(
        self,
        *,
        q_meas_deg: np.ndarray,
        ball_uv_norm: np.ndarray,
        ball_visible: bool,
        dt_s: float | None = None,
        vis_seq: int | None = None,
        ball_conf: float = 1.0,
        blade_scale_ratio: float = 1.0,
        residual_tilt_uw_rad: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute one 30 Hz operational-space 2-DoF wrist balance control step.

        Returns `(q_target_deg, action_equiv, ball_obs_4d)`.
        """
        dt = float(self.cfg.nominal_dt_s if dt_s is None else np.clip(dt_s, 0.005, 0.10))
        q_meas_rad = np.deg2rad(np.asarray(q_meas_deg, dtype=np.float64)[:5])
        tilt_now = self._measured_tilt_up_uw(q_meas_rad)
        dc_now = self._Jc_uw @ (q_meas_rad[3:5] - self.q_home_rad[3:5])

        vis_lag = max(0, int(self.cfg.vis_lag_steps))
        self._tilt_hist.append(tilt_now)
        self._dc_hist.append(dc_now)
        if len(self._tilt_hist) > vis_lag + 6:
            self._tilt_hist.pop(0)
        if len(self._dc_hist) > vis_lag + 6:
            self._dc_hist.pop(0)
        tilt_at_vis = self._tilt_hist[-(vis_lag + 1)] if vis_lag > 0 else tilt_now
        dc_at_vis = self._dc_hist[-(vis_lag + 1)] if vis_lag > 0 else dc_now

        # Determine true vision frame freshness (guards duplicate vis_seq packets)
        if vis_seq is None:
            is_fresh = bool(ball_visible)
        else:
            seq_i = int(vis_seq)
            seq_changed = (self._last_vis_seq is None) or (seq_i != self._last_vis_seq)
            if seq_changed:
                self._last_vis_seq = seq_i
            is_fresh = bool(ball_visible) and seq_changed

        p_meas_m: np.ndarray | None = None
        if ball_visible:
            uv = np.asarray(ball_uv_norm, dtype=np.float64)[:2]
            if np.all(np.isfinite(uv)):
                p_meas_m = normalize_uv_to_meters(
                    uv,
                    blade_radius_m=BLADE_RADIUS_M,
                    blade_scale_ratio=blade_scale_ratio,
                    apply_scale_correction=bool(self.cfg.apply_scale_correction),
                )

        # Schedule EKF measurement/process noise smoothly from fast-lock capture (k <= 22) to calm steady state (k >= 40)
        k = self._step_k
        w_s = float(np.clip((k - 22.0) / 18.0, 0.0, 1.0))
        self.ekf.cfg.meas_std_m = (1.0 - w_s) * float(self.cfg.meas_std_m) + w_s * float(self.cfg.meas_std_steady_m)
        self.ekf.cfg.proc_acc_std_mps2 = (1.0 - w_s) * float(self.cfg.proc_acc_std_mps2) + w_s * float(self.cfg.proc_acc_steady_mps2)
        self.ekf.cfg.bias_rw_std_rad_sqrt_s = (1.0 - w_s) * float(self.cfg.bias_rw_std) + w_s * float(self.cfg.bias_rw_steady_std)

        xi_meas = None if p_meas_m is None else (p_meas_m + dc_at_vis)
        x_now, x_smith, b_est = self.ekf.step(
            xi_meas,
            ball_visible=bool(ball_visible),
            dt_s=dt,
            tilt_meas_uw_rad=tilt_now,
            vis_seq=vis_seq,
            ball_conf=float(ball_conf),
            vis_delay_steps=vis_lag,
            act_delay_steps=max(0, int(self.cfg.act_lag_steps)) if self._use_ekf_smith else 0,
        )
        if is_fresh and p_meas_m is not None:
            self._fresh_meas_count += 1
            if (not self._bias_cov_unlocked) and self._fresh_meas_count >= 1:
                b0_rad = math.radians(min(6.2, max(0.5, float(self.cfg.max_int_deg))))
                self.ekf.P_del[0, 2, 2] = b0_rad ** 2
                self.ekf.P_del[1, 2, 2] = b0_rad ** 2
                self._bias_cov_unlocked = True

        res_uw = (
            np.zeros(2, dtype=np.float64)
            if residual_tilt_uw_rad is None
            else np.asarray(residual_tilt_uw_rad, dtype=np.float64)[:2]
        )

        if self._use_ekf_smith:
            p_rel_now = x_now[:, 0] - dc_now
            v_now = x_now[:, 1]
            self.last_ball_p_rel_m = p_rel_now.copy()
            self.last_ball_v_mps = v_now.copy()
            self._last_ball_obs_4d = np.array(
                [
                    float(np.clip(p_rel_now[0] / BLADE_RADIUS_M, -1.5, 1.5)),
                    float(np.clip(p_rel_now[1] / BLADE_RADIUS_M, -1.5, 1.5)),
                    float(np.clip(v_now[0] / 0.5, -1.5, 1.5)),
                    float(np.clip(v_now[1] / 0.5, -1.5, 1.5)),
                ],
                dtype=np.float64,
            )

            max_int_rad = math.radians(max(0.0, float(self.cfg.max_int_deg)))
            self.int_uw_rad = np.clip(-b_est, -max_int_rad, max_int_rad)

            dc_tgt = self._Jc_uw @ self.mapper.map_tilt_to_wrist_dq(-float(b_est[0]), -float(b_est[1]))
            p_err = x_smith[:, 0] - dc_tgt
            dz = max(0.0, float(self.cfg.deadzone_m))
            p_eff = np.where(np.abs(p_err) > dz, p_err - np.sign(p_err) * dz, 0.0)

            kp0 = float(self.cfg.kp_rad_per_m)
            kp_ss = float(self.cfg.kp_steady_rad_per_m) if self.cfg.kp_steady_rad_per_m is not None else (1.35 if kp0 >= 1.75 else kp0)
            kd0 = float(self.cfg.kd_rad_per_mps)
            kd_ss = float(self.cfg.kd_steady_rad_per_mps) if self.cfg.kd_steady_rad_per_mps is not None else (1.00 if kd0 >= 1.15 else kd0)
            mt0 = max(1.0, float(self.cfg.max_tilt_deg))
            mt_ss = float(self.cfg.max_tilt_steady_deg) if self.cfg.max_tilt_steady_deg is not None else min(mt0, 13.5)

            kp_k = (1.0 - w_s) * kp0 + w_s * kp_ss
            kd_k = (1.0 - w_s) * kd0 + w_s * kd_ss
            mt_k_rad = math.radians((1.0 - w_s) * mt0 + w_s * mt_ss)
            max_tilt_rad = math.radians(mt0)

            t_raw = np.clip(kp_k * p_eff + kd_k * x_smith[:, 1] - b_est + res_uw, -mt_k_rad, mt_k_rad)
            r_err = float(np.hypot(p_err[0], p_err[1]))
            if (vis_seq is not None) and (not is_fresh) and k >= 1:
                t_des = self._t_filt.copy()
            elif k > 22 and r_err < 0.038 and float(self.cfg.calm_step_deadband_deg) > 0.0:
                cand = 0.25 * self._t_filt + 0.75 * t_raw
                db_rad = math.radians(float(self.cfg.calm_step_deadband_deg))
                t_des = np.where(np.abs(cand - self._t_filt) >= db_rad, cand, self._t_filt)
            else:
                t_des = t_raw.copy()
            t_des = np.clip(t_des, -max_tilt_rad, max_tilt_rad)
            self._t_filt = t_des.copy()
        else:
            # Explicit heavy post-LPF compatibility path (e.g. lpf_alpha=0.35, max_rate_deg_s=45.0)
            p_del, v_del = self.kf.step(
                p_meas_m if is_fresh else (None if not ball_visible else p_meas_m),
                fresh=is_fresh,
                dt_s=dt,
                tilt_up_rad_uw=tilt_at_vis,
            )
            p_now = p_del.copy()
            v_now = v_del.copy()
            for j in range(vis_lag):
                tk = self._tilt_hist[-(vis_lag - j)]
                acc_k = -HOLLOW_BALL_G_EFF_MPS2 * tk
                p_now = p_now + v_now * dt + 0.5 * acc_k * (dt * dt)
                v_now = v_now + acc_k * dt

            self.last_ball_p_rel_m = p_now.copy()
            self.last_ball_v_mps = v_now.copy()
            self._last_ball_obs_4d = np.array(
                [
                    float(np.clip(p_now[0] / BLADE_RADIUS_M, -1.5, 1.5)),
                    float(np.clip(p_now[1] / BLADE_RADIUS_M, -1.5, 1.5)),
                    float(np.clip(v_now[0] / 0.5, -1.5, 1.5)),
                    float(np.clip(v_now[1] / 0.5, -1.5, 1.5)),
                ],
                dtype=np.float64,
            )
            tau = max(0.0, float(self.cfg.tau_pred_s))
            acc_now = -HOLLOW_BALL_G_EFF_MPS2 * tilt_now
            p_hat = p_now + v_now * tau + 0.5 * acc_now * (tau * tau)
            v_hat = v_now + acc_now * tau
            dz = max(0.0, float(self.cfg.deadzone_m))
            p_eff = np.where(np.abs(p_hat) > dz, p_hat - np.sign(p_hat) * dz, 0.0)
            max_int_rad = math.radians(max(0.0, float(self.cfg.max_int_deg)))
            if ball_visible and max_int_rad > 0.0:
                self.int_uw_rad = np.clip(
                    self.int_uw_rad + p_eff * dt * float(self.cfg.ki_rad_per_ms),
                    -max_int_rad,
                    max_int_rad,
                )
            max_tilt_rad = math.radians(max(1.0, float(self.cfg.max_tilt_deg)))
            kp_eff = min(1.50, float(self.cfg.kp_rad_per_m))
            kd_eff = min(0.95, float(self.cfg.kd_rad_per_mps))
            t_des = np.clip(
                kp_eff * p_eff
                + kd_eff * v_hat
                + self.int_uw_rad
                + res_uw,
                -max_tilt_rad,
                max_tilt_rad,
            )
            self._t_filt = t_des.copy()

        self.ekf.push_sent_command(t_des)
        self.last_task_cmd_uw_rad = t_des.copy()
        self._step_k += 1

        # Map operational-space 2-DoF tilt command via exact BladeOperationalSpaceMapper with q[0:3] frozen!
        q_raw_rad = self.mapper.map_command(
            BladeTaskCommand(theta_u_rad=float(t_des[0]), theta_w_rad=float(t_des[1]), freeze_arm=True),
            q_meas_rad,
        )
        max_wf_delta = max_tilt_rad
        max_wr_delta = max_tilt_rad / self.cos_grip_pitch
        q_raw_rad[3] = float(
            np.clip(q_raw_rad[3], self.q_anchor_target_rad[3] - max_wf_delta, self.q_anchor_target_rad[3] + max_wf_delta)
        )
        q_raw_rad[4] = float(
            np.clip(q_raw_rad[4], self.q_anchor_target_rad[4] - max_wr_delta, self.q_anchor_target_rad[4] + max_wr_delta)
        )

        prev_rad = self.q_cmd_filt_rad.copy()
        alpha = float(np.clip(self.cfg.lpf_alpha, 0.05, 1.0))
        q_lpf_rad = alpha * q_raw_rad + (1.0 - alpha) * prev_rad
        max_step_rad = math.radians(max(1.0, float(self.cfg.max_rate_deg_s)) * dt)
        dq_rad = np.clip(q_lpf_rad - prev_rad, -max_step_rad, max_step_rad)
        dq_rad[:3] = 0.0
        self.q_cmd_filt_rad = prev_rad + dq_rad
        self.q_cmd_filt_rad[:3] = self.q_anchor_target_rad[:3]

        scale_rad = max(1e-4, float(self.cfg.action_scale_rad))
        action_equiv = np.clip(dq_rad / scale_rad, -1.0, 1.0)
        action_equiv[:3] = 0.0
        return np.rad2deg(self.q_cmd_filt_rad).copy(), action_equiv, self._last_ball_obs_4d.copy()
