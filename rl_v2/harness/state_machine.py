"""Pure deterministic finite-state machine for interactive Teleop -> HOLD -> RL -> HOLD testing.

Zero hardware or GUI imports: 100% unit-testable.
Guarantees:
  - RL NEVER auto-restarts after a ball drop or stop; operator must explicitly invoke `start_rl()`.
  - Any ball drop, over-deviation, thermal stop, or E-Stop transitions immediately to `HOLD`
    freezing at the current safe joint positions (never dropping torque mid-air).
  - Disabling torque (`IDLE`) from an elevated pose requires explicit `hand_supported=True`.
  - Stage 2 Hardened Arming & Tracking:
      * Active 0.45 s closed-loop Pre-RL `SAG_CAL` inside `RL_ARMED` (actively nulls gravity droop).
      * Dual-threshold ball confidence hysteresis (`cnn_ball_thresh_arm=0.82` -> `cnn_ball_thresh_track=0.58`).
      * Clear human-readable `arm_block_reason` diagnostics in `RL_ARMED`.
      * Variable-`dt` `FdVelV2` updates and gap-scaled `prev_lost_ticks >= 2` re-acquisition jump unlock.
  - Stage 3/5/6 Operational-Space Dispatch:
      * Self-describing `DeployContractV2` routing (`smooth_2dof_kf`, `wrist_2dof_residual`, `wrist_2dof_direct`,
        `task_juggle_4d_residual`, `smooth_task_juggle`, and `legacy_joint_5dof`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable

import numpy as np

from rl_v2.control_contract import DeployContractV2, ema_joint_vel, extract_deploy_contract_v2
from rl_v2.env_cn2 import BLADE_RADIUS_M, FdVelV2, point_on_cn2_blade_mm
from rl_v2.harness.config import ARM_JOINT_LIMITS_DEG, HarnessConfig, effective_rail_min_voltage
from rl_v2.harness.juggle_supervisor import UnifiedOperationalJuggleController
from rl_v2.harness.smooth_balance import (
    SmoothBalanceConfig,
    SmoothWristPDController,
    evaluate_grip_scale_warning,
)

ARM_JOINT_LABELS_ZH: tuple[str, ...] = (
    "肩转 (shoulder_pan)",
    "肩抬 (shoulder_lift)",
    "肘屈 (elbow_flex)",
    "腕俯 (wrist_flex)",
    "腕转 (wrist_roll)",
)
_ARM_LO_DEG = np.array([lo for lo, _ in ARM_JOINT_LIMITS_DEG], dtype=np.float64)
_ARM_HI_DEG = np.array([hi for _, hi in ARM_JOINT_LIMITS_DEG], dtype=np.float64)
_SUPPORTED_BALANCE_MODES = ("ppo", "smooth_2dof_kf", "wrist_2dof_residual")


def clip_arm_joints_deg(q_deg: np.ndarray) -> np.ndarray:
    """Clamp all 5 arm joints strictly inside calibrated physical/software stops (prevents integrator windup)."""
    return np.clip(np.asarray(q_deg, dtype=np.float64), _ARM_LO_DEG, _ARM_HI_DEG)


def compute_leader_alignment(
    q_cur_deg: np.ndarray,
    leader_deg: np.ndarray | None,
    max_align_deg: float = 15.0,
) -> tuple[bool, float | None, str | None, list[float]]:
    """Compute linear per-joint Leader-Follower mismatch (Position Mode, zero +-180 wrap).

    Returns `(aligned, max_diff, worst_joint_zh, diffs)`.
    """
    if leader_deg is None:
        return False, None, None, []
    q_f = np.asarray(q_cur_deg, dtype=np.float64)
    q_l = np.asarray(leader_deg, dtype=np.float64)
    diffs = np.abs(q_l - q_f)
    worst_idx = int(np.argmax(diffs))
    max_diff = float(diffs[worst_idx])
    return max_diff <= float(max_align_deg), round(max_diff, 1), ARM_JOINT_LABELS_ZH[worst_idx], [round(float(x), 1) for x in diffs]


class HarnessMode(str, Enum):
    IDLE = "IDLE"
    TELEOP = "TELEOP"
    HOLD = "HOLD"
    RL_ARMED = "RL_ARMED"
    RL_ACTIVE = "RL_ACTIVE"


@dataclass
class RunSummary:
    run_id: int
    started_at_wall: float
    ended_at_wall: float
    mode: str
    mapper_type: str
    armed_wait_s: float
    balance_s: float
    passed_10s: bool
    outcome: str  # PASS_10S | DROP | DEV_LIMIT | MANUAL_STOP | SAFETY_STOP
    reason: str
    final_dist_mm: float
    min_voltage_v: float
    peak_current_ma: float
    peak_elbow_load_pct: float
    max_temp_c: float
    frames: int
    note: str = ""


@dataclass
class StepInput:
    now_s: float
    dt_s: float
    q_meas_deg: np.ndarray  # (5,) arm joints deg
    qd_meas_deg_s: np.ndarray  # (5,) arm joint velocities deg/s
    grip_meas_pct: float
    q_cmd_prev_deg: np.ndarray  # (5,) last applied target deg (for sag bias calibration)
    ball_uv_norm: np.ndarray  # (2,) [u/R, w/R]
    ball_visible: bool
    blade_visible: bool
    voltage_v: np.ndarray  # (6,)
    current_ma: np.ndarray  # (6,)
    load_pct: np.ndarray  # (6,)
    temp_c: np.ndarray  # (6,)
    leader_deg: np.ndarray | None = None  # (5,) when in TELEOP
    leader_grip_pct: float | None = None
    grip_cmd_prev_pct: float | None = None  # Last applied gripper command (preserves bite on HOLD transitions)
    top_uv_norm: np.ndarray | None = None  # (2,) optional overhead Top-camera normalized ball position
    top_h_cm: float = 0.0  # optional overhead Top-camera height estimate (cm)
    top_visible: bool = False  # True when overhead Top camera tracks ball inside blade ROI
    vis_seq: int | None = None  # Optional monotonic vision packet sequence (guards duplicate frames)
    p_ball: float | None = None  # Optional raw CNN ball confidence [0, 1] for 0.82 / 0.58 hysteresis
    blade_scale_ratio: float = 1.0  # Detected / nominal blade scale ratio
    ball_3d_pos_m: np.ndarray | None = None  # Optional triangulated 3D ball pos in blade frame [u_m, w_m, h_gap_m]
    ball_3d_vel_mps: np.ndarray | None = None  # Optional triangulated 3D ball vel in blade frame [vu, vw, vz]


@dataclass
class StepOutput:
    mode: HarnessMode
    torque_enabled: bool
    q_target_deg: np.ndarray  # (5,)
    grip_target_pct: float
    action_rl: np.ndarray  # (5,) zeros when not RL_ACTIVE
    ball_obs_4d: np.ndarray  # (4,)
    dist_est_mm: float
    balance_s: float
    armed_wait_s: float
    sag_cal_progress: float  # 0..1
    arm_consec_count: int
    lost_consec_count: int
    passed_10s_live: bool
    run_started: int | None = None
    run_ended: RunSummary | None = None
    event_msg: str = ""
    arm_block_reason: str = ""


class BalanceHarnessFSM:
    """Deterministic supervisor implementing Teleop -> Hold -> RL Armed -> RL Active -> Hold."""

    def __init__(
        self,
        cfg: HarnessConfig,
        policy_fn: Callable[[np.ndarray], np.ndarray],
        act_hist: int = 4,
        juggle_supervisor: Any | None = None,
        balance_controller_mode: str | None = None,
        smooth_cfg: SmoothBalanceConfig | None = None,
        deploy_contract: DeployContractV2 | dict[str, Any] | None = None,
        unified_juggle_controller: UnifiedOperationalJuggleController | None = None,
    ) -> None:
        self.cfg = cfg
        self.policy_fn = policy_fn
        self.act_hist = int(act_hist)
        self.juggle_supervisor = juggle_supervisor
        self.unified_juggle_controller = unified_juggle_controller
        self.deploy_contract: DeployContractV2 = self._coerce_contract(deploy_contract, policy_fn)

        raw_mode = str(balance_controller_mode or cfg.balance_controller_mode or "ppo").strip().lower()
        self.balance_controller_mode: str = raw_mode if raw_mode in _SUPPORTED_BALANCE_MODES else "ppo"
        self._smooth_cfg = smooth_cfg or SmoothBalanceConfig(
            vis_lag_steps=int(cfg.smooth_vis_lag_steps),
            act_lag_steps=int(cfg.smooth_act_lag_steps),
            tau_pred_s=float(cfg.smooth_tau_pred_s),
            max_tilt_deg=float(cfg.smooth_max_tilt_deg),
            max_int_deg=float(cfg.smooth_max_int_deg),
            lpf_alpha=float(cfg.smooth_lpf_alpha),
            max_rate_deg_s=float(cfg.smooth_max_rate_deg_s),
            action_scale_rad=float(cfg.action_scale_rad),
        )
        self.smooth_controller = SmoothWristPDController(self._smooth_cfg)

        self.mode: HarnessMode = HarnessMode.IDLE
        self.torque_enabled: bool = False
        self.arm_block_reason: str = ""
        self.q_hold_deg = np.zeros(5, dtype=np.float64)
        self.grip_hold_pct: float = 15.0
        self._teleop_catchup_deg = np.zeros(5, dtype=np.float64)
        self._teleop_offset_deg = np.zeros(5, dtype=np.float64)
        self._teleop_catchup_active: bool = False
        self._teleop_grip_catchup_pct: float = 15.0
        self._teleop_grip_offset_pct: float = 0.0
        self._teleop_grip_offset_pending: bool = False
        self._teleop_grip_catchup_active: bool = False

        # RL runtime buffers
        self.q_home_deg = np.zeros(5, dtype=np.float64)
        self.q_sag_bias_deg = np.zeros(5, dtype=np.float64)
        self._sag_cal_seeded: bool = False
        self._q_rl_anchor_deg = np.zeros(5, dtype=np.float64)
        self.q_rl_target_rad = np.zeros(5, dtype=np.float64)
        self._sag_samples: list[np.ndarray] = []
        self._armed_t0: float = 0.0
        self._active_t0: float = 0.0
        self._active_wall0: float = 0.0
        self._arm_consec: int = 0
        self._arm_recent_w: list[float] = []
        self._arm_recent_uv: list[np.ndarray] = []
        self._arm_recent_ts: list[float] = []
        self._arm_prev_uv_mm: tuple[float, float] | None = None
        self._last_arm_vis_seq: int | None = None
        self._last_vis_seq: int | None = None
        self._last_fresh_vis_s: float | None = None
        self._lost_consec: int = 0
        self._out_of_bounds_consec: int = 0
        self._brownout_consec: int = 0
        self._last_vis_p_norm: np.ndarray | None = None
        self._fd = FdVelV2(blade_radius=BLADE_RADIUS_M)
        self._hist = np.zeros((self.act_hist, 5), dtype=np.float64)
        self._qd_ema_rad_s: np.ndarray | None = None
        self._a_task_lpf = np.zeros(4, dtype=np.float64)
        self._last_ball_obs = np.zeros(4, dtype=np.float64)
        self._last_dist_mm: float = 0.0

        # Per-run live stats
        self._run_counter: int = 0
        self._cur_run_id: int | None = None
        self._run_frames: int = 0
        self._run_min_v: float = 99.0
        self._run_peak_ma: float = 0.0
        self._run_peak_elbow_load: float = 0.0
        self._run_max_temp: float = 0.0
        self._last_event: str = "Ready (Torque OFF)."

        # Pending run-end summary if stopped asynchronously via button
        self._pending_run_end: RunSummary | None = None

    @staticmethod
    def _coerce_contract(
        deploy_contract: DeployContractV2 | dict[str, Any] | None,
        policy_fn: Any,
    ) -> DeployContractV2:
        if isinstance(deploy_contract, DeployContractV2):
            return deploy_contract.validate()
        if isinstance(deploy_contract, dict):
            return extract_deploy_contract_v2(deploy_contract)
        fn_contract = getattr(policy_fn, "deploy_contract", None)
        if isinstance(fn_contract, DeployContractV2):
            return fn_contract.validate()
        if isinstance(fn_contract, dict):
            return extract_deploy_contract_v2(fn_contract)
        return DeployContractV2.from_dict(None)

    def set_policy(
        self,
        policy_fn: Callable[[np.ndarray], np.ndarray],
        *,
        deploy_contract: DeployContractV2 | dict[str, Any] | None = None,
    ) -> None:
        """Update active RL policy callable and its self-describing `DeployContractV2`."""
        self.policy_fn = policy_fn
        self.deploy_contract = self._coerce_contract(deploy_contract, policy_fn)

    def set_balance_controller_mode(
        self,
        mode: str,
        *,
        smooth_cfg: SmoothBalanceConfig | None = None,
    ) -> tuple[bool, str]:
        """Switch balance controller between `"ppo"`, `"smooth_2dof_kf"`, and `"wrist_2dof_residual"`."""
        norm = str(mode or "").strip().lower()
        if norm not in _SUPPORTED_BALANCE_MODES:
            return False, f"不支持的平衡控制器模式：{mode}（仅支持 ppo / smooth_2dof_kf / wrist_2dof_residual）"
        if self.mode == HarnessMode.RL_ACTIVE:
            return False, "当前正在平衡运行中，请先切回原地定住 (HOLD) 再切换平衡控制器。"
        self.balance_controller_mode = norm
        self.cfg.balance_controller_mode = norm
        if smooth_cfg is not None:
            self._smooth_cfg = smooth_cfg
            self.smooth_controller = SmoothWristPDController(smooth_cfg)
        if norm == "smooth_2dof_kf":
            label = "Smooth 2-DoF EKF+Smith 丝滑控制"
        elif norm == "wrist_2dof_residual":
            label = "2-DoF EKF+Smith + Residual RL 混合控制"
        else:
            label = "PPO RL 策略"
        self._last_event = f"平衡控制器已切换为：{label}。"
        return True, self._last_event

    def _hand_clearance_guard_state(self) -> tuple[bool, int]:
        """Return `(hand_clearance_enabled, effective_arm_consec_target)`."""
        hc_on = (
            str(self.cfg.mode).lower() == "real"
            if self.cfg.arm_hand_clearance_enabled is None
            else bool(self.cfg.arm_hand_clearance_enabled)
        )
        base_n = max(1, int(self.cfg.arm_consec_frames))
        if hc_on:
            return True, max(base_n, int(self.cfg.real_arm_consec_frames))
        return False, base_n

    def effective_arm_consec_target(self) -> int:
        """Public helper exposing active arming frame threshold (e.g. for UI progress bar)."""
        return self._hand_clearance_guard_state()[1]

    # ---- Explicit Operator Commands ----

    def enter_teleop(
        self,
        q_cur_deg: np.ndarray,
        grip_cur_pct: float,
        leader_deg: np.ndarray | None = None,
        allow_align_bypass: bool = False,
    ) -> tuple[bool, str]:
        if self.mode == HarnessMode.RL_ACTIVE:
            return False, "当前正在 RL 平衡运行中，请先切回原地定住 (HOLD) 再切换遥操。"
        if not allow_align_bypass:
            if leader_deg is None:
                return False, "无法切换到遥操 (TELEOP)：未检测到主臂 (Leader Arm)，请先接入主臂并点击重新检测。"
            aligned, max_diff, worst_zh, _ = compute_leader_alignment(
                q_cur_deg, leader_deg, max_align_deg=self.cfg.teleop_max_align_deg
            )
            if not aligned and max_diff is not None:
                return (
                    False,
                    f"无法切换到遥操 (TELEOP)：主从臂距离过远（最大偏差 {worst_zh} {max_diff:.1f}° > {self.cfg.teleop_max_align_deg:.0f}°），请先对齐主臂后再切换！",
                )
        self.mode = HarnessMode.TELEOP
        self.torque_enabled = True
        self.arm_block_reason = ""
        self.q_hold_deg = np.asarray(q_cur_deg, dtype=np.float64).copy()
        self.grip_hold_pct = float(grip_cur_pct)
        self._teleop_catchup_deg = self.q_hold_deg.copy()
        self._teleop_offset_deg = np.zeros(5, dtype=np.float64)
        self._teleop_grip_catchup_pct = float(grip_cur_pct)
        self._teleop_grip_offset_pct = 0.0
        self._teleop_grip_offset_pending = True
        self._teleop_grip_catchup_active = False
        if leader_deg is not None:
            l0 = np.asarray(leader_deg, dtype=np.float64).copy()
            l0[4] = float(np.clip(l0[4], -175.0, 175.0))
            off0 = self.q_hold_deg - l0
            if float(np.max(np.abs(off0))) > 5.0:
                self._teleop_offset_deg = off0
                self._teleop_catchup_active = True
            else:
                self._teleop_catchup_active = False
        else:
            self._teleop_catchup_active = False
        if self._teleop_catchup_active:
            self._last_event = "已启动 TELEOP（正在平滑软追随主臂到位，完成后请点击 Prepare Complete）。"
        else:
            self._last_event = "已启动 TELEOP 遥操：请抓起球拍并摆好姿态，完成后点击「Prepare Complete」。"
        return True, self._last_event

    def enter_hold(
        self,
        q_cur_deg: np.ndarray,
        grip_cur_pct: float,
        now_s: float = 0.0,
        wall_s: float = 0.0,
        reason: str = "Operator HOLD",
        outcome_if_rl: str = "MANUAL_STOP",
    ) -> tuple[bool, str]:
        if self.mode == HarnessMode.RL_ACTIVE:
            self._finish_rl_run(now_s=now_s, wall_s=wall_s, outcome=outcome_if_rl, reason=reason)
        self.mode = HarnessMode.HOLD
        self.torque_enabled = True
        self.arm_block_reason = ""
        self.q_hold_deg = np.asarray(q_cur_deg, dtype=np.float64).copy()
        self.grip_hold_pct = float(grip_cur_pct)
        self._arm_consec = 0
        self._arm_recent_uv.clear()
        self._arm_recent_ts.clear()
        self._arm_prev_uv_mm = None
        self._last_arm_vis_seq = None
        self._last_vis_seq = None
        self._last_fresh_vis_s = None
        self._lost_consec = 0
        self._brownout_consec = 0
        self._last_event = f"HOLD locked ({reason})."
        return True, self._last_event

    def set_hold_target(self, q_new_hold_deg: np.ndarray) -> tuple[bool, str]:
        """Used by Cartesian micro-nudge while strictly in HOLD mode."""
        if self.mode != HarnessMode.HOLD:
            return False, f"Cartesian micro-nudge requires HOLD mode (currently {self.mode.value})."
        self.q_hold_deg = np.asarray(q_new_hold_deg, dtype=np.float64).copy()
        return True, "HOLD target updated."

    def start_rl(
        self,
        q_cur_deg: np.ndarray,
        now_s: float,
        gate_blockers: list[str] | None = None,
    ) -> tuple[bool, str]:
        if self.mode != HarnessMode.HOLD:
            return False, f"Must lock in HOLD mode first before clicking RUN RL (currently {self.mode.value})."
        if gate_blockers:
            return False, "无法开启 RL 平衡：" + "；".join(gate_blockers)
        self.mode = HarnessMode.RL_ARMED
        self.torque_enabled = True
        self.q_hold_deg = np.asarray(q_cur_deg, dtype=np.float64).copy()
        self.q_home_deg = self.q_hold_deg.copy()
        self.q_sag_bias_deg = np.zeros(5, dtype=np.float64)
        self._sag_cal_seeded = False
        self._sag_samples = []
        self._armed_t0 = float(now_s)
        self._arm_consec = 0
        self._arm_recent_w.clear()
        self._arm_recent_uv.clear()
        self._arm_recent_ts.clear()
        self._arm_prev_uv_mm = None
        self._last_arm_vis_seq = None
        self._last_vis_seq = None
        self._last_fresh_vis_s = None
        self._lost_consec = 0
        self._brownout_consec = 0
        self._fd.reset()
        self._hist[:] = 0.0
        self._qd_ema_rad_s = None
        self._a_task_lpf[:] = 0.0
        self._last_ball_obs[:] = 0.0
        self.arm_block_reason = "正在自动校准重力下垂..."
        if self.juggle_supervisor is not None and hasattr(self.juggle_supervisor, "reset"):
            self.juggle_supervisor.reset()
        if self.unified_juggle_controller is not None:
            self.unified_juggle_controller.reset()
        self._last_event = f"RL ARMED: calibrating static sag ({self.cfg.sag_cal_s:.2f}s), then place white ball..."
        return True, self._last_event

    def rearm_rl_fast(self, q_cur_deg: np.ndarray, now_s: float) -> tuple[bool, str]:
        """Re-enter RL_ARMED after a clean empty-blade cooldown, reusing calibrated gravity-sag feed-forward."""
        if self.mode != HarnessMode.HOLD:
            return False, f"Re-arm requires HOLD mode (currently {self.mode.value})."
        self.mode = HarnessMode.RL_ARMED
        self.torque_enabled = True
        self.q_hold_deg = np.asarray(q_cur_deg, dtype=np.float64).copy()
        self.q_home_deg = self.q_hold_deg.copy()
        self._sag_cal_seeded = True
        # Back-date _armed_t0 past sag_cal_s so sag_cal_progress == 1.0 immediately (sag bias already calibrated!)
        self._armed_t0 = float(now_s) - max(0.0, float(self.cfg.sag_cal_s)) - 0.05
        self._arm_consec = 0
        self._arm_recent_w.clear()
        self._arm_recent_uv.clear()
        self._arm_recent_ts.clear()
        self._arm_prev_uv_mm = None
        self._last_arm_vis_seq = None
        self._last_vis_seq = None
        self._last_fresh_vis_s = None
        self._lost_consec = 0
        self._brownout_consec = 0
        self._fd.reset()
        self._hist[:] = 0.0
        self._qd_ema_rad_s = None
        self._a_task_lpf[:] = 0.0
        self._last_ball_obs[:] = 0.0
        self.arm_block_reason = "等待拍面放置白球..."
        if self.juggle_supervisor is not None and hasattr(self.juggle_supervisor, "reset"):
            self.juggle_supervisor.reset()
        if self.unified_juggle_controller is not None:
            self.unified_juggle_controller.reset()
        self._last_event = "RL 已自动恢复待球：在拍面放上白球即刻开始平衡！"
        return True, self._last_event

    def request_torque_off(self, hand_supported: bool = False) -> tuple[bool, str]:
        if self.torque_enabled and not hand_supported:
            return False, "Safety block: hold paddle firmly with your hand and confirm hand_supported=True first!"
        self.mode = HarnessMode.IDLE
        self.torque_enabled = False
        self.arm_block_reason = ""
        self._arm_consec = 0
        self._arm_recent_uv.clear()
        self._arm_recent_ts.clear()
        self._arm_prev_uv_mm = None
        self._last_arm_vis_seq = None
        self._last_vis_seq = None
        self._last_fresh_vis_s = None
        self._lost_consec = 0
        self._last_event = "Torque OFF (IDLE)."
        return True, self._last_event

    # ---- Internal Run Lifecycle ----

    def _begin_rl_active(self, s: StepInput, wall_s: float, *, vis_seq: int | None = None) -> int:
        self._run_counter += 1
        self._cur_run_id = self._run_counter
        self.mode = HarnessMode.RL_ACTIVE
        self.arm_block_reason = ""
        self._active_t0 = s.now_s
        self._active_wall0 = wall_s
        self._lost_consec = 0
        self._out_of_bounds_consec = 0
        self._arm_prev_uv_mm = None
        self._last_arm_vis_seq = None
        self._last_vis_seq = None if vis_seq is None else int(vis_seq)
        self._last_fresh_vis_s = float(s.now_s)

        # Seed FdVelV2 at the lower-envelope w seen during arming so a vertical bounce apex
        # (+20..+35 mm monocular parallax spike) never injects a fake downward velocity burst!
        p_seed = np.asarray(s.ball_uv_norm, dtype=np.float64).copy()
        if self._arm_recent_w:
            p_seed[1] = min(float(p_seed[1]), min(self._arm_recent_w))
        arm_uv_snapshot = [u.copy() for u in self._arm_recent_uv[-3:]]
        arm_dts: list[float] = []
        if len(self._arm_recent_ts) >= 2:
            ts_sub = self._arm_recent_ts[-len(arm_uv_snapshot) :]
            arm_dts = [max(0.010, float(ts_sub[i + 1] - ts_sub[i])) for i in range(len(ts_sub) - 1)]
        self._arm_recent_w.clear()
        self._arm_recent_uv.clear()
        self._arm_recent_ts.clear()

        self._last_vis_p_norm = p_seed.copy()
        self._hist[:] = 0.0
        self._a_task_lpf[:] = 0.0
        self._qd_ema_rad_s = np.deg2rad(np.asarray(s.qd_meas_deg_s, dtype=np.float64)[:5]).copy()
        self._fd.reset()
        if self.juggle_supervisor is not None and hasattr(self.juggle_supervisor, "reset"):
            self.juggle_supervisor.reset()
        if hasattr(self.policy_fn, "reset_hidden"):
            try:
                self.policy_fn.reset_hidden()
            except Exception:
                pass
        self._last_ball_obs = self._fd.update(p_seed, visible=True)
        self._last_dist_mm = float(np.hypot(p_seed[0], p_seed[1]) * BLADE_RADIUS_M * 1000.0)

        # Apply passive zero-jump SAG_CAL feed-forward (+/-13.5 deg range so q_home + q_sag_bias == q_hold_deg)
        if self._sag_samples:
            self.q_sag_bias_deg = np.clip(np.mean(self._sag_samples, axis=0), -13.5, 13.5)
        self.q_home_deg = s.q_meas_deg.copy()
        q_init_deg = clip_arm_joints_deg(self.q_home_deg + self.q_sag_bias_deg)
        self._q_rl_anchor_deg = q_init_deg.copy()
        self.q_rl_target_rad = np.deg2rad(q_init_deg)
        self.smooth_controller.reset(
            q_home_deg=self.q_home_deg,
            q_anchor_target_deg=q_init_deg,
            init_ball_uv_norm=p_seed,
            vis_seq=vis_seq,
            arming_uv_norms=arm_uv_snapshot if len(arm_uv_snapshot) >= 2 else None,
            arming_dts_s=arm_dts if arm_dts else None,
            blade_scale_ratio=float(s.blade_scale_ratio),
        )
        if self.unified_juggle_controller is not None:
            self.unified_juggle_controller.reset(q_ctrl0_deg=q_init_deg, q_meas0_deg=self.q_home_deg, start_phase="armed")
            self.smooth_controller.calibrate_external_mapper(
                self.unified_juggle_controller.mapper,
                self.q_home_deg,
                q_init_deg,
            )
        if isinstance(self.juggle_supervisor, UnifiedOperationalJuggleController):
            self.juggle_supervisor.reset(q_ctrl0_deg=q_init_deg, q_meas0_deg=self.q_home_deg, start_phase="armed")
            self.smooth_controller.calibrate_external_mapper(
                self.juggle_supervisor.mapper,
                self.q_home_deg,
                q_init_deg,
            )

        self._run_frames = 0
        self._run_min_v = float(np.min(s.voltage_v))
        self._run_peak_ma = float(np.max(np.abs(s.current_ma)))
        self._run_peak_elbow_load = float(abs(s.load_pct[2]))
        self._run_max_temp = float(np.max(s.temp_c))
        if self.balance_controller_mode == "smooth_2dof_kf":
            ctrl_tag = "Smooth-2DoF-EKF"
        elif self.balance_controller_mode == "wrist_2dof_residual":
            ctrl_tag = "Wrist-2DoF-Residual"
        else:
            ctrl_tag = "RL_ACTIVE"
        self._last_event = f"Run #{self._cur_run_id} {ctrl_tag} (sag bias max {np.max(np.abs(self.q_sag_bias_deg)):.1f} deg)."
        return self._cur_run_id

    def _finish_rl_run(self, now_s: float, wall_s: float, outcome: str, reason: str) -> RunSummary:
        bal_s = max(0.0, float(now_s) - self._active_t0) if self._active_t0 > 0 else 0.0
        armed_s = max(0.0, self._active_t0 - self._armed_t0) if self._active_t0 >= self._armed_t0 else 0.0
        passed_10s = bal_s >= 10.0
        final_outcome = "PASS_10S" if (passed_10s and outcome in ("DROP", "PASS_10S", "MANUAL_STOP")) else outcome
        summary = RunSummary(
            run_id=self._cur_run_id or self._run_counter,
            started_at_wall=self._active_wall0,
            ended_at_wall=wall_s,
            mode=self.cfg.mode,
            mapper_type=self.cfg.mapper_type,
            armed_wait_s=round(armed_s, 2),
            balance_s=round(bal_s, 2),
            passed_10s=passed_10s,
            outcome=final_outcome,
            reason=reason,
            final_dist_mm=round(self._last_dist_mm, 1),
            min_voltage_v=round(self._run_min_v if self._run_min_v < 50.0 else 0.0, 2),
            peak_current_ma=round(self._run_peak_ma, 1),
            peak_elbow_load_pct=round(self._run_peak_elbow_load, 1),
            max_temp_c=round(self._run_max_temp, 1),
            frames=self._run_frames,
        )
        self._pending_run_end = summary
        self._cur_run_id = None
        return summary

    def _ball_in_blade_bounds(self, u_mm: float, w_mm: float, dist_mm: float, *, margin_mm: float = 6.0) -> bool:
        """True iff (u_mm, w_mm) lies inside the true CN-2 red-rubber contour (plus lower shoulders)."""
        if self.cfg.max_ball_dist_mm < 80.0 and dist_mm > self.cfg.max_ball_dist_mm:
            return False
        return point_on_cn2_blade_mm(u_mm, w_mm, margin_mm=margin_mm) or dist_mm <= min(self.cfg.max_ball_dist_mm, 74.0)

    # ---- 30 Hz Deterministic Tick ----

    def step(self, s: StepInput, wall_s: float, *, vis_seq: int | None = None) -> StepOutput:
        eff_vis_seq = int(vis_seq) if vis_seq is not None else (int(s.vis_seq) if s.vis_seq is not None else None)
        run_started: int | None = None
        run_ended: RunSummary | None = self._pending_run_end
        self._pending_run_end = None
        action_rl = np.zeros(5, dtype=np.float64)

        q_hold_ref = np.asarray(s.q_cmd_prev_deg, dtype=np.float64)
        grip_prev = float(s.grip_cmd_prev_pct) if s.grip_cmd_prev_pct is not None else float(self.grip_hold_pct)
        grip_hold_ref = min(float(s.grip_meas_pct), grip_prev)

        # Global thermal / Option A debounced brownout watchdog while torque is enabled
        max_temp = float(np.max(s.temp_c))
        min_volt = effective_rail_min_voltage(s.voltage_v, self.cfg)
        if self.mode in (HarnessMode.RL_ARMED, HarnessMode.RL_ACTIVE):
            if max_temp >= self.cfg.temp_stop_c:
                reason = f"Thermal stop: {max_temp:.1f} C >= {self.cfg.temp_stop_c:.1f} C"
                self.enter_hold(q_hold_ref, grip_hold_ref, s.now_s, wall_s, reason=reason, outcome_if_rl="SAFETY_STOP")
                run_ended = self._pending_run_end
                self._pending_run_end = None
            elif min_volt > 0.5 and min_volt < self.cfg.volt_hard_stop_v:
                reason = f"5V hard brownout stop: {min_volt:.2f} V < {self.cfg.volt_hard_stop_v:.2f} V"
                self.enter_hold(q_hold_ref, grip_hold_ref, s.now_s, wall_s, reason=reason, outcome_if_rl="SAFETY_STOP")
                run_ended = self._pending_run_end
                self._pending_run_end = None
            elif min_volt > 0.5 and min_volt < self.cfg.volt_stop_v:
                self._brownout_consec += 1
                if self._brownout_consec >= max(1, int(self.cfg.volt_stop_consec_ticks)):
                    reason = f"5V brownout stop: {min_volt:.2f} V < {self.cfg.volt_stop_v:.2f} V (sustained)"
                    self.enter_hold(q_hold_ref, grip_hold_ref, s.now_s, wall_s, reason=reason, outcome_if_rl="SAFETY_STOP")
                    run_ended = self._pending_run_end
                    self._pending_run_end = None
            else:
                self._brownout_consec = 0
        else:
            self._brownout_consec = 0

        if self.mode == HarnessMode.IDLE:
            self.arm_block_reason = ""
            q_tgt = s.q_meas_deg.copy()
            g_tgt = s.grip_meas_pct
            return StepOutput(
                mode=self.mode,
                torque_enabled=False,
                q_target_deg=q_tgt,
                grip_target_pct=g_tgt,
                action_rl=action_rl,
                ball_obs_4d=np.zeros(4),
                dist_est_mm=0.0,
                balance_s=0.0,
                armed_wait_s=0.0,
                sag_cal_progress=0.0,
                arm_consec_count=0,
                lost_consec_count=0,
                passed_10s_live=False,
                run_ended=run_ended,
                event_msg=self._last_event,
                arm_block_reason="",
            )

        if self.mode == HarnessMode.TELEOP:
            self.arm_block_reason = ""
            dt_scale = min(3.0, max(0.1, float(s.dt_s) * 30.0))
            if s.leader_deg is not None:
                l_tgt = np.asarray(s.leader_deg, dtype=np.float64).copy()
                l_tgt[4] = float(np.clip(l_tgt[4], -175.0, 175.0))
                if self._teleop_catchup_active:
                    peak = float(np.max(np.abs(self._teleop_offset_deg)))
                    max_step = max(0.2, float(self.cfg.teleop_soft_catchup_deg_per_tick) * dt_scale)
                    if peak <= max(1.5, max_step):
                        self._teleop_offset_deg[:] = 0.0
                        self._teleop_catchup_active = False
                        q_tgt = l_tgt.copy()
                    else:
                        self._teleop_offset_deg = self._teleop_offset_deg * ((peak - max_step) / peak)
                        q_tgt = clip_arm_joints_deg(l_tgt + self._teleop_offset_deg)
                    self._teleop_catchup_deg = q_tgt.copy()
                else:
                    q_tgt = l_tgt.copy()
            else:
                q_tgt = self.q_hold_deg.copy()
            if s.leader_grip_pct is not None:
                l_grip = float(np.clip(float(s.leader_grip_pct), 0.0, 100.0))
                if self._teleop_grip_offset_pending:
                    self._teleop_grip_offset_pending = False
                    g_off0 = float(self._teleop_grip_catchup_pct) - l_grip
                    if abs(g_off0) > 6.0:
                        self._teleop_grip_offset_pct = g_off0
                        self._teleop_grip_catchup_active = True
                    else:
                        self._teleop_grip_offset_pct = 0.0
                        self._teleop_grip_catchup_active = False
                if self._teleop_grip_catchup_active:
                    g_step = max(1.0, 6.0 * dt_scale)
                    if abs(self._teleop_grip_offset_pct) <= max(2.0, g_step):
                        self._teleop_grip_offset_pct = 0.0
                        self._teleop_grip_catchup_active = False
                        g_tgt = l_grip
                    else:
                        self._teleop_grip_offset_pct += -g_step if self._teleop_grip_offset_pct > 0.0 else g_step
                        g_tgt = float(np.clip(l_grip + self._teleop_grip_offset_pct, 0.0, 100.0))
                    self._teleop_grip_catchup_pct = g_tgt
                else:
                    g_tgt = l_grip
            else:
                g_tgt = self.grip_hold_pct
            self.q_hold_deg = q_hold_ref.copy()
            self.grip_hold_pct = grip_hold_ref
            return StepOutput(
                mode=self.mode,
                torque_enabled=True,
                q_target_deg=q_tgt,
                grip_target_pct=g_tgt,
                action_rl=action_rl,
                ball_obs_4d=np.zeros(4),
                dist_est_mm=0.0,
                balance_s=0.0,
                armed_wait_s=0.0,
                sag_cal_progress=0.0,
                arm_consec_count=0,
                lost_consec_count=0,
                passed_10s_live=False,
                run_ended=run_ended,
                event_msg=self._last_event,
                arm_block_reason="",
            )

        if self.mode == HarnessMode.HOLD:
            self.arm_block_reason = ""
            dist_mm = (
                float(np.hypot(s.ball_uv_norm[0], s.ball_uv_norm[1]) * BLADE_RADIUS_M * 1000.0)
                if s.ball_visible
                else 0.0
            )
            return StepOutput(
                mode=self.mode,
                torque_enabled=True,
                q_target_deg=self.q_hold_deg.copy(),
                grip_target_pct=self.grip_hold_pct,
                action_rl=action_rl,
                ball_obs_4d=np.r_[s.ball_uv_norm, 0.0, 0.0] if s.ball_visible else np.zeros(4),
                dist_est_mm=dist_mm,
                balance_s=0.0,
                armed_wait_s=0.0,
                sag_cal_progress=0.0,
                arm_consec_count=0,
                lost_consec_count=0,
                passed_10s_live=False,
                run_ended=run_ended,
                event_msg=self._last_event,
                arm_block_reason="",
            )

        if self.mode == HarnessMode.RL_ARMED:
            armed_elapsed = max(0.0, s.now_s - self._armed_t0)
            sag_prog = min(1.0, armed_elapsed / max(1e-3, self.cfg.sag_cal_s))
            if sag_prog < 1.0:
                # Passive zero-jump Pre-RL SAG_CAL: hold motor command motionless at q_hold_deg
                # (preserving already-leveled HOLD paddle attitude) while measuring 5V gravity sag (+/-13.5 deg).
                cur_sag = np.asarray(s.q_cmd_prev_deg, dtype=np.float64) - np.asarray(s.q_meas_deg, dtype=np.float64)
                self._sag_samples.append(cur_sag)
                self.q_sag_bias_deg = np.clip(np.mean(self._sag_samples, axis=0), -13.5, 13.5)
                self._sag_cal_seeded = True
                self._arm_consec = 0
                self._arm_recent_w.clear()
                self._arm_recent_uv.clear()
                self._arm_recent_ts.clear()
                self._arm_prev_uv_mm = None
                self._last_arm_vis_seq = None
                dist_mm = 0.0
                self.arm_block_reason = f"正在自动校准重力下垂 ({int(round(sag_prog * 100.0))}%)..."
            else:
                if not self._sag_cal_seeded:
                    cur_sag = np.asarray(s.q_cmd_prev_deg, dtype=np.float64) - np.asarray(s.q_meas_deg, dtype=np.float64)
                    self._sag_samples.append(cur_sag)
                    self.q_sag_bias_deg = np.clip(np.mean(self._sag_samples, axis=0), -13.5, 13.5)
                    self._sag_cal_seeded = True

                # Stage 2 dual-threshold hysteresis: require p_ball >= cnn_ball_thresh_arm (0.82) when p_ball is provided
                arm_conf_ok = (s.p_ball is None) or (float(s.p_ball) >= float(self.cfg.cnn_ball_thresh_arm))
                eff_arm_vis = bool(s.ball_visible) and arm_conf_ok
                u_mm = float(s.ball_uv_norm[0]) * BLADE_RADIUS_M * 1000.0 if eff_arm_vis else 999.0
                w_mm = float(s.ball_uv_norm[1]) * BLADE_RADIUS_M * 1000.0 if eff_arm_vis else 999.0
                dist_mm = float(np.hypot(u_mm, w_mm)) if eff_arm_vis else 999.0
                arm_fresh = (
                    eff_vis_seq is None
                    or self._last_arm_vis_seq is None
                    or eff_vis_seq != self._last_arm_vis_seq
                )
                if eff_vis_seq is not None:
                    self._last_arm_vis_seq = eff_vis_seq
                hc_on, arm_target = self._hand_clearance_guard_state()

                if arm_fresh:
                    on_blade = eff_arm_vis and s.blade_visible and self._ball_in_blade_bounds(u_mm, w_mm, dist_mm, margin_mm=6.0)
                    in_hc_radius = (not hc_on) or (dist_mm <= float(self.cfg.arm_max_radius_mm))
                    in_bounds = on_blade and in_hc_radius

                    if in_bounds:
                        step_too_large = False
                        if hc_on and self._arm_prev_uv_mm is not None and float(self.cfg.arm_settle_max_step_mm) > 0.0:
                            step_mm = math.hypot(u_mm - self._arm_prev_uv_mm[0], w_mm - self._arm_prev_uv_mm[1])
                            if step_mm > float(self.cfg.arm_settle_max_step_mm):
                                step_too_large = True
                                self._arm_consec = 1
                                self._arm_recent_w = [float(s.ball_uv_norm[1])]
                                self._arm_recent_uv = [np.asarray(s.ball_uv_norm, dtype=np.float64)[:2].copy()]
                                self._arm_recent_ts = [float(s.now_s)]
                                self.arm_block_reason = f"检测到手指/球面位移过大 ({step_mm:.0f} mm > {self.cfg.arm_settle_max_step_mm:.0f} mm)，请撤手稳放..."
                            else:
                                self._arm_consec += 1
                                self._arm_recent_w.append(float(s.ball_uv_norm[1]))
                                self._arm_recent_uv.append(np.asarray(s.ball_uv_norm, dtype=np.float64)[:2].copy())
                                self._arm_recent_ts.append(float(s.now_s))
                        else:
                            self._arm_consec += 1
                            self._arm_recent_w.append(float(s.ball_uv_norm[1]))
                            self._arm_recent_uv.append(np.asarray(s.ball_uv_norm, dtype=np.float64)[:2].copy())
                            self._arm_recent_ts.append(float(s.now_s))
                        self._arm_prev_uv_mm = (u_mm, w_mm)
                        if len(self._arm_recent_w) > 4:
                            self._arm_recent_w = self._arm_recent_w[-4:]
                        if len(self._arm_recent_uv) > 4:
                            self._arm_recent_uv = self._arm_recent_uv[-4:]
                            self._arm_recent_ts = self._arm_recent_ts[-4:]
                        if not step_too_large and self._arm_consec < arm_target:
                            self.arm_block_reason = f"检测到白球，正在稳定确认 ({self._arm_consec}/{arm_target})..."
                    else:
                        self._arm_consec = max(0, self._arm_consec - 1)
                        if self._arm_consec == 0:
                            self._arm_recent_w.clear()
                            self._arm_recent_uv.clear()
                            self._arm_recent_ts.clear()
                            self._arm_prev_uv_mm = None
                        if not s.blade_visible:
                            self.arm_block_reason = "未检测到红色拍面，请保持球拍在腕摄画面内..."
                        elif bool(s.ball_visible) and not arm_conf_ok:
                            self.arm_block_reason = (
                                f"球置信度偏低 ({float(s.p_ball or 0.0):.2f} < {self.cfg.cnn_ball_thresh_arm:.2f})，等待清晰放球..."
                            )
                        elif eff_arm_vis and hc_on and not in_hc_radius:
                            self.arm_block_reason = f"白球偏近边缘 ({dist_mm:.0f} mm > {self.cfg.arm_max_radius_mm:.0f} mm)，请放近拍面中心..."
                        else:
                            self.arm_block_reason = "等待拍面放置白球..."

                if self._arm_consec >= arm_target:
                    run_started = self._begin_rl_active(s, wall_s, vis_seq=eff_vis_seq)
                    self._run_frames = 1
                    return self._compute_rl_policy_step(
                        s=s,
                        b_obs=self._last_ball_obs.copy(),
                        bal_s=0.0,
                        armed_wait_s=armed_elapsed,
                        q_hold_ref=q_hold_ref,
                        grip_hold_ref=grip_hold_ref,
                        wall_s=wall_s,
                        run_started=run_started,
                        arm_consec_count=self._arm_consec,
                        vis_seq=eff_vis_seq,
                    )

            return StepOutput(
                mode=self.mode,
                torque_enabled=True,
                q_target_deg=self.q_hold_deg.copy(),
                grip_target_pct=self.grip_hold_pct,
                action_rl=action_rl,
                ball_obs_4d=np.r_[s.ball_uv_norm, 0.0, 0.0] if s.ball_visible else np.zeros(4),
                dist_est_mm=dist_mm if (s.ball_visible and dist_mm < 900.0) else 0.0,
                balance_s=0.0,
                armed_wait_s=armed_elapsed,
                sag_cal_progress=sag_prog,
                arm_consec_count=self._arm_consec,
                lost_consec_count=0,
                passed_10s_live=False,
                event_msg=self._last_event,
                arm_block_reason=self.arm_block_reason,
            )

        # ---- RL_ACTIVE (30 Hz Closed-Loop Balancing) ----
        self.arm_block_reason = ""
        self._run_frames += 1
        bal_s = max(0.0, s.now_s - self._active_t0)
        if min_volt > 0.5:
            self._run_min_v = min(self._run_min_v, min_volt)
        self._run_peak_ma = max(self._run_peak_ma, float(np.max(np.abs(s.current_ma))))
        self._run_peak_elbow_load = max(self._run_peak_elbow_load, float(abs(s.load_pct[2])))
        self._run_max_temp = max(self._run_max_temp, max_temp)

        in_catch_window = bal_s < float(self.cfg.catch_window_s)
        vis_is_fresh = (
            eff_vis_seq is None
            or self._last_vis_seq is None
            or eff_vis_seq != self._last_vis_seq
        )
        if eff_vis_seq is not None and vis_is_fresh:
            self._last_vis_seq = eff_vis_seq

        # Stage 2 hysteresis retention threshold: retain ball down to cnn_ball_thresh_track (0.58)
        track_conf_ok = (s.p_ball is None) or (float(s.p_ball) >= float(self.cfg.cnn_ball_thresh_track))
        eff_track_vis = bool(s.ball_visible) and track_conf_ok

        if eff_track_vis and s.blade_visible:
            prev_lost_ticks = self._lost_consec
            self._lost_consec = 0
            if vis_is_fresh:
                dt_vis = (
                    None
                    if self._last_fresh_vis_s is None
                    else max(0.004, float(s.now_s) - float(self._last_fresh_vis_s))
                )
                self._last_fresh_vis_s = float(s.now_s)
                p_use = np.asarray(s.ball_uv_norm, dtype=np.float64).copy()

                if prev_lost_ticks >= 2:
                    # Gap-scaled re-acquisition jump unlock (fixes 175722/run_005 4-tick clamp deadlock!):
                    # Immediately snap to true re-acquired ball position and zero stale velocity memory.
                    self._last_vis_p_norm = p_use.copy()
                    self._fd.reset()
                    b_obs = self._fd.update(p_use, visible=True)
                else:
                    if in_catch_window and self._last_vis_p_norm is not None:
                        dp = p_use - self._last_vis_p_norm
                        dn = float(np.linalg.norm(dp))
                        gap_ticks = 1.0 if dt_vis is None else max(1.0, dt_vis / (1.0 / 30.0))
                        max_jump = max(0.05, float(self.cfg.catch_max_pos_jump_norm)) * gap_ticks
                        if dn > max_jump:
                            p_use = self._last_vis_p_norm + dp * (max_jump / dn)
                    self._last_vis_p_norm = p_use.copy()
                    b_obs = self._fd.update(p_use, visible=True, dt=dt_vis)

                u_mm_act = float(p_use[0]) * BLADE_RADIUS_M * 1000.0
                w_mm_act = float(p_use[1]) * BLADE_RADIUS_M * 1000.0
                self._last_dist_mm = float(np.hypot(u_mm_act, w_mm_act))
                if not self._ball_in_blade_bounds(u_mm_act, w_mm_act, self._last_dist_mm, margin_mm=6.0):
                    self._out_of_bounds_consec += 1
                else:
                    self._out_of_bounds_consec = 0
            else:
                b_obs = self._last_ball_obs.copy()
        else:
            self._lost_consec += 1
            self._out_of_bounds_consec = 0
            b_obs = self._fd.update(np.zeros(2), visible=False) if vis_is_fresh else self._last_ball_obs.copy()
        self._last_ball_obs = b_obs

        is_juggle = str(self.cfg.rl_task_mode).lower() == "juggle"
        drop_reason: str | None = None
        outcome = "DROP"
        if is_juggle:
            if str(self.cfg.juggle_sensor_mode).lower() == "wrist_top_fusion" and s.top_visible:
                self._lost_consec = 0
            if s.ball_3d_pos_m is not None and np.all(np.isfinite(np.asarray(s.ball_3d_pos_m)[:3])):
                self._lost_consec = 0
            eff_lost_limit = max(int(self.cfg.juggle_flight_grace_frames), int(self.cfg.catch_lost_drop_frames))
            eff_oob_limit = 3
            eff_max_s = float(self.cfg.max_juggle_s)
        else:
            eff_lost_limit = (
                max(int(self.cfg.lost_drop_frames), int(self.cfg.catch_lost_drop_frames))
                if in_catch_window
                else int(self.cfg.lost_drop_frames)
            )
            eff_oob_limit = 3 if in_catch_window else 1
            eff_max_s = float(self.cfg.max_rl_s)

        if self._lost_consec >= eff_lost_limit:
            drop_reason = f"Ball dropped/lost ({self._lost_consec} frames)"
        elif eff_track_vis and self._out_of_bounds_consec >= eff_oob_limit:
            drop_reason = f"Ball left blade ({self._last_dist_mm:.1f} mm > {self.cfg.max_ball_dist_mm:.0f} mm)"
        elif self.cfg.auto_stop_at_10s and bal_s >= 10.0:
            drop_reason = "Reached 10.0 s PASS milestone (auto-stop enabled)"
            outcome = "PASS_10S"
        elif bal_s >= eff_max_s:
            drop_reason = f"Reached safety max duration ({eff_max_s:.0f} s)"
            outcome = "PASS_10S"

        if drop_reason is not None:
            self.enter_hold(q_hold_ref, grip_hold_ref, s.now_s, wall_s, reason=drop_reason, outcome_if_rl=outcome)
            run_ended = self._pending_run_end
            self._pending_run_end = None
            return StepOutput(
                mode=self.mode,
                torque_enabled=True,
                q_target_deg=self.q_hold_deg.copy(),
                grip_target_pct=self.grip_hold_pct,
                action_rl=action_rl,
                ball_obs_4d=b_obs,
                dist_est_mm=self._last_dist_mm,
                balance_s=bal_s,
                armed_wait_s=0.0,
                sag_cal_progress=1.0,
                arm_consec_count=0,
                lost_consec_count=self._lost_consec,
                passed_10s_live=bal_s >= 10.0,
                run_ended=run_ended,
                event_msg=self._last_event,
                arm_block_reason="",
            )

        return self._compute_rl_policy_step(
            s=s,
            b_obs=b_obs,
            bal_s=bal_s,
            armed_wait_s=0.0,
            q_hold_ref=q_hold_ref,
            grip_hold_ref=grip_hold_ref,
            wall_s=wall_s,
            run_started=run_started,
            arm_consec_count=0,
            vis_seq=eff_vis_seq,
        )

    def _compute_rl_policy_step(
        self,
        *,
        s: StepInput,
        b_obs: np.ndarray,
        bal_s: float,
        armed_wait_s: float,
        q_hold_ref: np.ndarray,
        grip_hold_ref: float,
        wall_s: float,
        run_started: int | None = None,
        arm_consec_count: int = 0,
        vis_seq: int | None = None,
    ) -> StepOutput:
        """Dispatch active balance/juggle controller (`smooth_2dof_kf`, `DeployContractV2`, or legacy 34-D PPO)."""
        track_conf_ok = (s.p_ball is None) or (float(s.p_ball) >= float(self.cfg.cnn_ball_thresh_track))
        ball_vis_ok = bool(s.ball_visible and s.blade_visible and track_conf_ok)
        ball_conf_val = 1.0 if s.p_ball is None else float(s.p_ball)

        qd_raw_rad_s = np.deg2rad(np.asarray(s.qd_meas_deg_s, dtype=np.float64)[:5])
        self._qd_ema_rad_s = ema_joint_vel(
            self._qd_ema_rad_s,
            qd_raw_rad_s,
            alpha=float(self.deploy_contract.qd_ema_alpha),
        )

        want_juggle = str(self.cfg.rl_task_mode).lower() == "juggle"
        contract_space = str(self.deploy_contract.control_space)
        use_residual_2dof = (not want_juggle) and (
            self.balance_controller_mode == "wrist_2dof_residual"
            or (self.balance_controller_mode == "ppo" and contract_space in ("wrist_2dof_residual", "wrist_2dof_direct"))
        )

        if (not want_juggle) and self.balance_controller_mode == "smooth_2dof_kf":
            q_smooth_deg, a, b_obs_kf = self.smooth_controller.step(
                q_meas_deg=s.q_meas_deg,
                ball_uv_norm=s.ball_uv_norm,
                ball_visible=ball_vis_ok,
                dt_s=float(s.dt_s),
                vis_seq=vis_seq,
                ball_conf=ball_conf_val,
                blade_scale_ratio=float(s.blade_scale_ratio),
            )
            q_next_deg = clip_arm_joints_deg(q_smooth_deg)
            a_hist_bal = a
            b_obs = b_obs_kf
            self._last_ball_obs = b_obs_kf
        elif use_residual_2dof:
            obs_20 = self.smooth_controller.build_obs_20(
                q_meas_deg=s.q_meas_deg,
                qd_ema_rad_s=self._qd_ema_rad_s,
                ball_visible=ball_vis_ok,
                blade_scale_ratio=float(s.blade_scale_ratio),
            )
            a_raw_2 = np.clip(np.asarray(self.policy_fn(obs_20), dtype=np.float64).ravel()[:2], -1.0, 1.0)
            if a_raw_2.size < 2:
                a_raw_2 = np.zeros(2, dtype=np.float64)
            lpf_a = float(self.deploy_contract.action_lpf_alpha)
            self._a_task_lpf[:2] = (1.0 - lpf_a) * self._a_task_lpf[:2] + lpf_a * a_raw_2
            a_lpf_2 = self._a_task_lpf[:2].copy()

            if contract_space == "wrist_2dof_direct":
                max_t_rad = math.radians(float(self.deploy_contract.wrist_tilt_max_deg))
                t_direct = a_lpf_2 * max_t_rad
                # Step EKF observer for parity while overriding tilt command with direct RL tilt
                _, _, b_obs_kf = self.smooth_controller.step(
                    q_meas_deg=s.q_meas_deg,
                    ball_uv_norm=s.ball_uv_norm,
                    ball_visible=ball_vis_ok,
                    dt_s=float(s.dt_s),
                    vis_seq=vis_seq,
                    ball_conf=ball_conf_val,
                    blade_scale_ratio=float(s.blade_scale_ratio),
                )
                q_raw = self.smooth_controller.mapper.map_command(
                    cmd=self.smooth_controller.mapper.q_ctrl0_rad  # replaced below
                    if False
                    else __import__("rl_v2.control_contract", fromlist=["BladeTaskCommand"]).BladeTaskCommand(
                        theta_u_rad=float(t_direct[0]),
                        theta_w_rad=float(t_direct[1]),
                        freeze_arm=True,
                    ),
                    q_meas_rad=np.deg2rad(s.q_meas_deg),
                )
                self.smooth_controller.last_task_cmd_uw_rad = t_direct.copy()
                self.smooth_controller.ekf._cmd_tilt_queue[-1] = t_direct.copy()
                q_next_deg = clip_arm_joints_deg(np.rad2deg(q_raw))
                q_next_deg[:3] = self._q_rl_anchor_deg[:3]
                a = np.array([0.0, 0.0, 0.0, float(a_lpf_2[1]), float(a_lpf_2[0])], dtype=np.float64)
            else:
                res_gain = float(np.clip(self.cfg.residual_gain, 0.0, 1.0))
                res_max_rad = math.radians(float(self.deploy_contract.residual_max_deg))
                res_tilt_uw = res_gain * res_max_rad * a_lpf_2
                q_smooth_deg, a_eq, b_obs_kf = self.smooth_controller.step(
                    q_meas_deg=s.q_meas_deg,
                    ball_uv_norm=s.ball_uv_norm,
                    ball_visible=ball_vis_ok,
                    dt_s=float(s.dt_s),
                    vis_seq=vis_seq,
                    ball_conf=ball_conf_val,
                    blade_scale_ratio=float(s.blade_scale_ratio),
                    residual_tilt_uw_rad=res_tilt_uw,
                )
                q_next_deg = clip_arm_joints_deg(q_smooth_deg)
                a = a_eq
            a_hist_bal = a
            b_obs = b_obs_kf
            self._last_ball_obs = b_obs_kf
        elif want_juggle and (
            isinstance(self.juggle_supervisor, UnifiedOperationalJuggleController)
            or (
                self.juggle_supervisor is None
                and (
                    self.unified_juggle_controller is not None
                    or str(self.cfg.juggle_controller_mode).lower() == "smooth_task_juggle"
                )
            )
        ):
            if isinstance(self.juggle_supervisor, UnifiedOperationalJuggleController):
                uj = self.juggle_supervisor
            else:
                if self.unified_juggle_controller is None:
                    self.unified_juggle_controller = UnifiedOperationalJuggleController(harness_cfg=self.cfg)
                    self.unified_juggle_controller.reset(
                        q_ctrl0_deg=self._q_rl_anchor_deg,
                        q_meas0_deg=self.q_home_deg,
                        start_phase="armed",
                    )
                    self.smooth_controller.calibrate_external_mapper(
                        self.unified_juggle_controller.mapper,
                        self.q_home_deg,
                        self._q_rl_anchor_deg,
                    )
                uj = self.unified_juggle_controller

            # Keep EKF observer synchronized for horizontal ball state
            _, _, b_obs_kf = self.smooth_controller.step(
                q_meas_deg=s.q_meas_deg,
                ball_uv_norm=s.ball_uv_norm,
                ball_visible=ball_vis_ok,
                dt_s=float(s.dt_s),
                vis_seq=vis_seq,
                ball_conf=ball_conf_val,
                blade_scale_ratio=float(s.blade_scale_ratio),
            )
            u_m = float(self.smooth_controller.last_ball_p_rel_m[0])
            w_m = float(self.smooth_controller.last_ball_p_rel_m[1])
            vu_mps = float(self.smooth_controller.last_ball_v_mps[0])
            vw_mps = float(self.smooth_controller.last_ball_v_mps[1])
            z_gap_m: float | None = None
            vz_mps: float | None = None
            if s.ball_3d_pos_m is not None and np.all(np.isfinite(np.asarray(s.ball_3d_pos_m)[:3])):
                p3 = np.asarray(s.ball_3d_pos_m, dtype=np.float64)[:3]
                u_m, w_m, z_gap_m = float(p3[0]), float(p3[1]), max(0.0, float(p3[2]))
                if s.ball_3d_vel_mps is not None and np.all(np.isfinite(np.asarray(s.ball_3d_vel_mps)[:3])):
                    v3 = np.asarray(s.ball_3d_vel_mps, dtype=np.float64)[:3]
                    vu_mps, vw_mps, vz_mps = float(v3[0]), float(v3[1]), float(v3[2])

            res_4d: np.ndarray | None = None
            if contract_space == "task_juggle_4d_residual":
                obs_20 = self.smooth_controller.build_obs_20(
                    q_meas_deg=s.q_meas_deg,
                    qd_ema_rad_s=self._qd_ema_rad_s,
                    ball_visible=ball_vis_ok,
                    blade_scale_ratio=float(s.blade_scale_ratio),
                )
                r_raw = np.clip(np.asarray(self.policy_fn(obs_20), dtype=np.float64).ravel()[:4], -1.0, 1.0)
                if r_raw.size == 4:
                    lpf_a = float(self.deploy_contract.action_lpf_alpha)
                    self._a_task_lpf = (1.0 - lpf_a) * self._a_task_lpf + lpf_a * r_raw
                    res_4d = self._a_task_lpf.copy() * float(np.clip(self.cfg.residual_gain, 0.0, 1.0))

            uj_res = uj.step_joints(
                dt_s=float(s.dt_s),
                q_meas_deg=s.q_meas_deg,
                qd_meas_deg_s=np.rad2deg(self._qd_ema_rad_s),
                ball_visible=ball_vis_ok,
                u_m=u_m,
                w_m=w_m,
                vu_mps=vu_mps,
                vw_mps=vw_mps,
                ball_z_gap_m=z_gap_m,
                ball_vz_mps=vz_mps,
                residual_4d=res_4d,
            )
            q_next_deg = clip_arm_joints_deg(uj_res.q_target_deg)
            dq_rad = np.deg2rad(q_next_deg) - self.q_rl_target_rad
            a = np.clip(dq_rad / max(1e-4, float(self.cfg.action_scale_rad)), -1.0, 1.0)
            a_hist_bal = a
            b_obs = b_obs_kf
            self._last_ball_obs = b_obs_kf
        else:
            is_legacy_juggle = want_juggle and self.juggle_supervisor is not None
            q_off_rad = np.deg2rad(s.q_meas_deg - self.q_home_deg) / 0.2
            qd_rad = (
                self._qd_ema_rad_s
                if float(self.deploy_contract.qd_ema_alpha) < 0.999
                else np.deg2rad(s.qd_meas_deg_s)
            ) * 0.1
            obs_34 = np.concatenate([b_obs, q_off_rad, qd_rad, self._hist.ravel()]).astype(np.float32)

            if is_legacy_juggle:
                j_res = self.juggle_supervisor.compute_action(
                    obs_34=obs_34,
                    b_obs_4d=b_obs,
                    ball_visible=ball_vis_ok,
                    dist_mm=float(self._last_dist_mm),
                    dt_s=float(s.dt_s),
                    q_meas_deg=s.q_meas_deg,
                    qd_meas_deg_s=s.qd_meas_deg_s,
                    q_home_deg=self.q_home_deg,
                    q_target_deg=np.rad2deg(self.q_rl_target_rad),
                    top_uv_norm=s.top_uv_norm,
                    top_h_cm=float(s.top_h_cm),
                    top_visible=bool(s.top_visible),
                )
                a = np.clip(np.asarray(j_res.action_5, dtype=np.float64), -1.0, 1.0)
                a_hist_bal = (
                    np.clip(np.asarray(j_res.bal_action_5, dtype=np.float64), -1.0, 1.0)
                    if j_res.bal_action_5 is not None
                    else a
                )
                act_scale = float(j_res.action_scale_rad)
            else:
                a = np.clip(np.asarray(self.policy_fn(obs_34), dtype=np.float64), -1.0, 1.0)
                a_hist_bal = a
                act_scale = float(self.cfg.action_scale_rad)
            q_next_rad = self.q_rl_target_rad + a * act_scale
            q_next_deg = clip_arm_joints_deg(np.rad2deg(q_next_rad))

        dev_deg = np.abs(q_next_deg - self._q_rl_anchor_deg)
        dev_limits = np.array(
            [
                float(self.cfg.max_pan_dev_deg),
                float(self.cfg.max_dev_deg),
                float(self.cfg.max_dev_deg),
                float(self.cfg.max_dev_deg),
                float(self.cfg.max_dev_deg),
            ],
            dtype=np.float64,
        )
        ratios = dev_deg / np.maximum(1e-6, dev_limits)
        worst_j = int(np.argmax(ratios))
        if float(dev_deg[worst_j]) > float(dev_limits[worst_j]):
            reason = (
                f"Joint deviation {ARM_JOINT_LABELS_ZH[worst_j]} "
                f"{dev_deg[worst_j]:.1f} deg > {dev_limits[worst_j]:.0f} deg"
            )
            self.enter_hold(q_hold_ref, grip_hold_ref, s.now_s, wall_s, reason=reason, outcome_if_rl="DEV_LIMIT")
            run_ended = self._pending_run_end
            self._pending_run_end = None
            return StepOutput(
                mode=self.mode,
                torque_enabled=True,
                q_target_deg=self.q_hold_deg.copy(),
                grip_target_pct=self.grip_hold_pct,
                action_rl=np.zeros(5, dtype=np.float64),
                ball_obs_4d=b_obs,
                dist_est_mm=self._last_dist_mm,
                balance_s=bal_s,
                armed_wait_s=armed_wait_s,
                sag_cal_progress=1.0,
                arm_consec_count=0,
                lost_consec_count=self._lost_consec,
                passed_10s_live=bal_s >= 10.0,
                run_started=run_started,
                run_ended=run_ended,
                event_msg=self._last_event,
                arm_block_reason="",
            )

        self.q_rl_target_rad = np.deg2rad(q_next_deg)
        self._hist = np.roll(self._hist, 1, axis=0)
        self._hist[0] = a_hist_bal

        return StepOutput(
            mode=self.mode,
            torque_enabled=True,
            q_target_deg=q_next_deg,
            grip_target_pct=self.grip_hold_pct,
            action_rl=a,
            ball_obs_4d=b_obs,
            dist_est_mm=self._last_dist_mm,
            balance_s=bal_s,
            armed_wait_s=armed_wait_s,
            sag_cal_progress=1.0,
            arm_consec_count=arm_consec_count,
            lost_consec_count=self._lost_consec,
            passed_10s_live=bal_s >= 10.0,
            run_started=run_started,
            event_msg=self._last_event,
            arm_block_reason="",
        )
