"""Pure deterministic finite-state machine for interactive Teleop -> HOLD -> RL -> HOLD testing.

Zero hardware or GUI imports: 100% unit-testable.
Guarantees:
  - RL NEVER auto-restarts after a ball drop or stop; operator must explicitly invoke `start_rl()`.
  - Any ball drop, over-deviation, thermal stop, or E-Stop transitions immediately to `HOLD`
    freezing at the current safe joint positions (never dropping torque mid-air).
  - Disabling torque (`IDLE`) from an elevated pose requires explicit `hand_supported=True`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

import numpy as np

from rl_v2.env_cn2 import BLADE_RADIUS_M, FdVelV2, point_on_cn2_blade_mm
from rl_v2.harness.config import ARM_JOINT_LIMITS_DEG, HarnessConfig

ARM_JOINT_LABELS_ZH: tuple[str, ...] = (
    "肩转 (shoulder_pan)",
    "肩抬 (shoulder_lift)",
    "肘屈 (elbow_flex)",
    "腕俯 (wrist_flex)",
    "腕转 (wrist_roll)",
)
_ARM_LO_DEG = np.array([lo for lo, _ in ARM_JOINT_LIMITS_DEG], dtype=np.float64)
_ARM_HI_DEG = np.array([hi for _, hi in ARM_JOINT_LIMITS_DEG], dtype=np.float64)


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


class BalanceHarnessFSM:
    """Deterministic supervisor implementing Teleop -> Hold -> RL Armed -> RL Active -> Hold."""

    def __init__(
        self,
        cfg: HarnessConfig,
        policy_fn: Callable[[np.ndarray], np.ndarray],
        act_hist: int = 4,
        juggle_supervisor: Any | None = None,
    ) -> None:
        self.cfg = cfg
        self.policy_fn = policy_fn
        self.act_hist = int(act_hist)
        self.juggle_supervisor = juggle_supervisor

        self.mode: HarnessMode = HarnessMode.IDLE
        self.torque_enabled: bool = False
        self.q_hold_deg = np.zeros(5, dtype=np.float64)
        self.grip_hold_pct: float = 15.0
        self._teleop_catchup_deg = np.zeros(5, dtype=np.float64)
        self._teleop_catchup_active: bool = False

        # RL runtime buffers
        self.q_home_deg = np.zeros(5, dtype=np.float64)
        self.q_sag_bias_deg = np.zeros(5, dtype=np.float64)
        self._q_rl_anchor_deg = np.zeros(5, dtype=np.float64)
        self.q_rl_target_rad = np.zeros(5, dtype=np.float64)
        self._sag_samples: list[np.ndarray] = []
        self._armed_t0: float = 0.0
        self._active_t0: float = 0.0
        self._active_wall0: float = 0.0
        self._arm_consec: int = 0
        self._arm_recent_w: list[float] = []
        self._lost_consec: int = 0
        self._out_of_bounds_consec: int = 0
        self._last_vis_p_norm: np.ndarray | None = None
        self._fd = FdVelV2(blade_radius=BLADE_RADIUS_M)
        self._hist = np.zeros((self.act_hist, 5), dtype=np.float64)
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
        self.q_hold_deg = np.asarray(q_cur_deg, dtype=np.float64).copy()
        self.grip_hold_pct = float(grip_cur_pct)
        self._teleop_catchup_deg = self.q_hold_deg.copy()
        if leader_deg is not None:
            _, max_diff, _, _ = compute_leader_alignment(q_cur_deg, leader_deg, max_align_deg=5.0)
            self._teleop_catchup_active = bool(max_diff is not None and max_diff > 5.0)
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
        self.q_hold_deg = np.asarray(q_cur_deg, dtype=np.float64).copy()
        self.grip_hold_pct = float(grip_cur_pct)
        self._arm_consec = 0
        self._lost_consec = 0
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
        self._sag_samples = []
        self._armed_t0 = float(now_s)
        self._arm_consec = 0
        self._arm_recent_w.clear()
        self._lost_consec = 0
        self._fd.reset()
        self._hist[:] = 0.0
        self._last_ball_obs[:] = 0.0
        if self.juggle_supervisor is not None:
            self.juggle_supervisor.reset()
        self._last_event = f"RL ARMED: calibrating static sag ({self.cfg.sag_cal_s:.1f}s), then place white ball..."
        return True, self._last_event

    def rearm_rl_fast(self, q_cur_deg: np.ndarray, now_s: float) -> tuple[bool, str]:
        """Re-enter RL_ARMED after a clean empty-blade cooldown, reusing calibrated gravity-sag feed-forward."""
        if self.mode != HarnessMode.HOLD:
            return False, f"Re-arm requires HOLD mode (currently {self.mode.value})."
        self.mode = HarnessMode.RL_ARMED
        self.torque_enabled = True
        self.q_hold_deg = np.asarray(q_cur_deg, dtype=np.float64).copy()
        self.q_home_deg = self.q_hold_deg.copy()
        # Back-date _armed_t0 past sag_cal_s so sag_cal_progress == 1.0 immediately (sag bias already calibrated!)
        self._armed_t0 = float(now_s) - max(0.0, float(self.cfg.sag_cal_s)) - 0.05
        self._arm_consec = 0
        self._arm_recent_w.clear()
        self._lost_consec = 0
        self._fd.reset()
        self._hist[:] = 0.0
        self._last_ball_obs[:] = 0.0
        if self.juggle_supervisor is not None:
            self.juggle_supervisor.reset()
        self._last_event = "RL 已自动恢复待球：在拍面放上白球即刻开始平衡！"
        return True, self._last_event

    def request_torque_off(self, hand_supported: bool = False) -> tuple[bool, str]:
        if self.torque_enabled and not hand_supported:
            return False, "Safety block: hold paddle firmly with your hand and confirm hand_supported=True first!"
        self.mode = HarnessMode.IDLE
        self.torque_enabled = False
        self._arm_consec = 0
        self._lost_consec = 0
        self._last_event = "Torque OFF (IDLE)."
        return True, self._last_event

    # ---- Internal Run Lifecycle ----

    def _begin_rl_active(self, s: StepInput, wall_s: float) -> int:
        self._run_counter += 1
        self._cur_run_id = self._run_counter
        self.mode = HarnessMode.RL_ACTIVE
        self._active_t0 = s.now_s
        self._active_wall0 = wall_s
        self._lost_consec = 0
        self._out_of_bounds_consec = 0
        # Seed FdVelV2 at the lower-envelope w seen during arming so a vertical bounce apex
        # (+20..+35 mm monocular parallax spike) never injects a fake downward velocity burst!
        p_seed = np.asarray(s.ball_uv_norm, dtype=np.float64).copy()
        if self._arm_recent_w:
            p_seed[1] = min(float(p_seed[1]), min(self._arm_recent_w))
        self._arm_recent_w.clear()
        self._last_vis_p_norm = p_seed.copy()
        self._hist[:] = 0.0
        self._fd.reset()
        if self.juggle_supervisor is not None:
            self.juggle_supervisor.reset()
        # Seed FdVelV2 with first valid detection so initial velocity = 0
        self._last_ball_obs = self._fd.update(p_seed, visible=True)
        self._last_dist_mm = float(np.hypot(p_seed[0], p_seed[1]) * BLADE_RADIUS_M * 1000.0)
        # Initialize RL target at current pose + measured static gravity-sag feed-forward (clamped to all 5 stops!)
        if self._sag_samples:
            self.q_sag_bias_deg = np.clip(np.mean(self._sag_samples, axis=0), -10.0, 10.0)
        self.q_home_deg = s.q_meas_deg.copy()
        q_init_deg = clip_arm_joints_deg(self.q_home_deg + self.q_sag_bias_deg)
        self._q_rl_anchor_deg = q_init_deg.copy()
        self.q_rl_target_rad = np.deg2rad(q_init_deg)
        self._run_frames = 0
        self._run_min_v = float(np.min(s.voltage_v))
        self._run_peak_ma = float(np.max(np.abs(s.current_ma)))
        self._run_peak_elbow_load = float(abs(s.load_pct[2]))
        self._run_max_temp = float(np.max(s.temp_c))
        self._last_event = f"Run #{self._cur_run_id} RL_ACTIVE (sag bias max {np.max(np.abs(self.q_sag_bias_deg)):.1f} deg)."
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
        """True iff (u_mm, w_mm) lies inside the true CN-2 red-rubber contour (plus lower shoulders).

        Respects explicit tight `max_ball_dist_mm < 80.0` overrides while letting default >= 80 mm
        follow the exact CN-2 polygon contour (including near-handle rounded shoulders up to r~91 mm).
        """
        if self.cfg.max_ball_dist_mm < 80.0 and dist_mm > self.cfg.max_ball_dist_mm:
            return False
        return point_on_cn2_blade_mm(u_mm, w_mm, margin_mm=margin_mm) or dist_mm <= min(self.cfg.max_ball_dist_mm, 74.0)

    # ---- 30 Hz Deterministic Tick ----

    def step(self, s: StepInput, wall_s: float) -> StepOutput:
        run_started: int | None = None
        run_ended: RunSummary | None = self._pending_run_end
        self._pending_run_end = None
        action_rl = np.zeros(5, dtype=np.float64)

        # Helper to lock HOLD without gravity-sag dip or losing gripper clamping bite!
        q_hold_ref = np.asarray(s.q_cmd_prev_deg, dtype=np.float64)
        grip_prev = float(s.grip_cmd_prev_pct) if s.grip_cmd_prev_pct is not None else float(self.grip_hold_pct)
        grip_hold_ref = min(float(s.grip_meas_pct), grip_prev)

        # Global thermal / hard brownout watchdog while torque is enabled
        max_temp = float(np.max(s.temp_c))
        min_volt = float(np.min(s.voltage_v))
        if self.mode in (HarnessMode.RL_ARMED, HarnessMode.RL_ACTIVE):
            if max_temp >= self.cfg.temp_stop_c:
                reason = f"Thermal stop: {max_temp:.1f} C >= {self.cfg.temp_stop_c:.1f} C"
                self.enter_hold(q_hold_ref, grip_hold_ref, s.now_s, wall_s, reason=reason, outcome_if_rl="SAFETY_STOP")
                run_ended = self._pending_run_end
                self._pending_run_end = None
            elif min_volt > 0.5 and min_volt < self.cfg.volt_stop_v:
                reason = f"5V brownout stop: {min_volt:.2f} V < {self.cfg.volt_stop_v:.2f} V"
                self.enter_hold(q_hold_ref, grip_hold_ref, s.now_s, wall_s, reason=reason, outcome_if_rl="SAFETY_STOP")
                run_ended = self._pending_run_end
                self._pending_run_end = None

        if self.mode == HarnessMode.IDLE:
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
            )

        if self.mode == HarnessMode.TELEOP:
            if s.leader_deg is not None:
                l_tgt = np.asarray(s.leader_deg, dtype=np.float64).copy()
                # STS3215 Position Mode [0..4095] cannot wrap across +-180 deg; clamp strictly inside seam.
                l_tgt[4] = float(np.clip(l_tgt[4], -175.0, 175.0))
                if self._teleop_catchup_active:
                    deltas = l_tgt - self._teleop_catchup_deg
                    peak = float(np.max(np.abs(deltas)))
                    max_step = max(0.2, float(self.cfg.teleop_soft_catchup_deg_per_tick))
                    if peak <= max(2.5, max_step):
                        self._teleop_catchup_deg = l_tgt.copy()
                        self._teleop_catchup_active = False
                        q_tgt = l_tgt.copy()
                    else:
                        self._teleop_catchup_deg = self._teleop_catchup_deg + deltas * (max_step / peak)
                        q_tgt = self._teleop_catchup_deg.copy()
                else:
                    q_tgt = l_tgt.copy()
            else:
                q_tgt = self.q_hold_deg.copy()
            g_tgt = float(s.leader_grip_pct) if s.leader_grip_pct is not None else self.grip_hold_pct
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
            )

        if self.mode == HarnessMode.HOLD:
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
            )

        if self.mode == HarnessMode.RL_ARMED:
            armed_elapsed = max(0.0, s.now_s - self._armed_t0)
            sag_prog = min(1.0, armed_elapsed / max(1e-3, self.cfg.sag_cal_s))
            if sag_prog < 1.0:
                self._sag_samples.append(s.q_cmd_prev_deg - s.q_meas_deg)
                self._arm_consec = 0
                self._arm_recent_w.clear()
                dist_mm = 0.0
            else:
                # Calibrated! Bounce-tolerant leaky trigger: isolated 1-frame glare decays 1->0,
                # while a real bouncing ball stays armed across brief 1-frame apex occlusions!
                u_mm = float(s.ball_uv_norm[0]) * BLADE_RADIUS_M * 1000.0 if s.ball_visible else 999.0
                w_mm = float(s.ball_uv_norm[1]) * BLADE_RADIUS_M * 1000.0 if s.ball_visible else 999.0
                dist_mm = float(np.hypot(u_mm, w_mm)) if s.ball_visible else 999.0
                if s.ball_visible and s.blade_visible and self._ball_in_blade_bounds(u_mm, w_mm, dist_mm, margin_mm=6.0):
                    self._arm_consec += 1
                    self._arm_recent_w.append(float(s.ball_uv_norm[1]))
                    if len(self._arm_recent_w) > 4:
                        self._arm_recent_w = self._arm_recent_w[-4:]
                else:
                    self._arm_consec = max(0, self._arm_consec - 1)
                    if self._arm_consec == 0:
                        self._arm_recent_w.clear()
                if self._arm_consec >= self.cfg.arm_consec_frames:
                    run_started = self._begin_rl_active(s, wall_s)
                    self._run_frames = 1
                    # Compute & emit the first policy action immediately at f000 (removes 33 ms dead tick!)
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
                    )
            return StepOutput(
                mode=self.mode,
                torque_enabled=True,
                q_target_deg=self.q_hold_deg.copy(),
                grip_target_pct=self.grip_hold_pct,
                action_rl=action_rl,
                ball_obs_4d=np.r_[s.ball_uv_norm, 0.0, 0.0] if s.ball_visible else np.zeros(4),
                dist_est_mm=dist_mm if s.ball_visible else 0.0,
                balance_s=0.0,
                armed_wait_s=armed_elapsed,
                sag_cal_progress=sag_prog,
                arm_consec_count=self._arm_consec,
                lost_consec_count=0,
                passed_10s_live=False,
                event_msg=self._last_event,
            )

        # ---- RL_ACTIVE (30 Hz Closed-Loop Balancing) ----
        self._run_frames += 1
        bal_s = max(0.0, s.now_s - self._active_t0)
        if min_volt > 0.5:
            self._run_min_v = min(self._run_min_v, min_volt)
        self._run_peak_ma = max(self._run_peak_ma, float(np.max(np.abs(s.current_ma))))
        self._run_peak_elbow_load = max(self._run_peak_elbow_load, float(abs(s.load_pct[2])))
        self._run_max_temp = max(self._run_max_temp, max_temp)

        in_catch_window = bal_s < float(self.cfg.catch_window_s)
        if s.ball_visible and s.blade_visible:
            self._lost_consec = 0
            p_use = np.asarray(s.ball_uv_norm, dtype=np.float64).copy()
            # During initial vertical-drop bounce catch window, clamp impossible single-frame monocular parallax jumps
            if in_catch_window and self._last_vis_p_norm is not None:
                dp = p_use - self._last_vis_p_norm
                dn = float(np.linalg.norm(dp))
                max_jump = max(0.05, float(self.cfg.catch_max_pos_jump_norm))
                if dn > max_jump:
                    p_use = self._last_vis_p_norm + dp * (max_jump / dn)
            self._last_vis_p_norm = p_use.copy()
            b_obs = self._fd.update(p_use, visible=True)
            u_mm_act = float(p_use[0]) * BLADE_RADIUS_M * 1000.0
            w_mm_act = float(p_use[1]) * BLADE_RADIUS_M * 1000.0
            self._last_dist_mm = float(np.hypot(u_mm_act, w_mm_act))
            if not self._ball_in_blade_bounds(u_mm_act, w_mm_act, self._last_dist_mm, margin_mm=6.0):
                self._out_of_bounds_consec += 1
            else:
                self._out_of_bounds_consec = 0
        else:
            self._lost_consec += 1
            self._out_of_bounds_consec = 0
            b_obs = self._fd.update(np.zeros(2), visible=False)
        self._last_ball_obs = b_obs

        # Check drop / boundary / milestone triggers -> IMMEDIATELY freeze in HOLD (no auto-restart!)
        is_juggle = str(self.cfg.rl_task_mode).lower() == "juggle"
        drop_reason: str | None = None
        outcome = "DROP"
        if is_juggle:
            # In Juggling mode, wrist camera goes blind above h >= 3.5 cm (~180-320 ms flight);
            # grant 22-frame (0.73 s) blind-flight grace (and keep alive when optional Top camera tracks the ball!).
            if str(self.cfg.juggle_sensor_mode).lower() == "wrist_top_fusion" and s.top_visible:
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
        elif s.ball_visible and self._out_of_bounds_consec >= eff_oob_limit:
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
    ) -> StepOutput:
        """Run 34-D PPO inference, clamp ALL 5 arm joints to calibrated stops, and enforce per-joint deviation bounds."""
        # Build exact 34-D observation matching rl_v2/env_cn2.py controller_obs():
        # [ball(4), (q - q_home)/0.2 (5), qd * 0.1 (5), act_hist(20)]
        q_off_rad = np.deg2rad(s.q_meas_deg - self.q_home_deg) / 0.2
        qd_rad = np.deg2rad(s.qd_meas_deg_s) * 0.1
        obs_34 = np.concatenate([b_obs, q_off_rad, qd_rad, self._hist.ravel()]).astype(np.float32)

        if str(self.cfg.rl_task_mode).lower() == "juggle" and self.juggle_supervisor is not None:
            j_res = self.juggle_supervisor.compute_action(
                obs_34=obs_34,
                b_obs_4d=b_obs,
                ball_visible=bool(s.ball_visible and s.blade_visible),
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
        # Clip ALL 5 arm joints BEFORE storing q_rl_target_rad so hard-stop contact NEVER causes integrator windup!
        q_next_deg = clip_arm_joints_deg(np.rad2deg(q_next_rad))

        # Per-joint deviation guardrail around clamped anchor: shoulder_pan allows wider horizontal recovery (60 deg),
        # while gravity-bearing / wrist joints remain strictly capped by max_dev_deg (35 deg).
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
        )
