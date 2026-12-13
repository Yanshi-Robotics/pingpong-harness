"""Alice-Harness System 0 3-waypoint anti-scrape Return-to-Rest planner (30 Hz non-blocking).

Adapted directly from `alice-sorting-factory/vla-runtime/vla_runtime/system0_retract.py`:
  - Torque stays enabled continuously (0 ms drop); every tick moves at most `max_step_deg_per_tick` (1.2 deg = 36 deg/s).
  - Synchronized proportional joint interpolation so all joints arrive together without scraping the desk.
  - Waypoint 0 (SIM only, when holding paddle): smoothly lower to cradle release pose and open jaws cleanly.
  - Waypoint 1 (`s1_lift`): freeze `shoulder_pan`, lift shoulder/elbow to safe clearance & tuck `wrist_flex` UP (+25 deg).
  - Waypoint 2 (`s2_center_pan` -> `s3_hover_rest`): center pan and fold over REST with wrist still tucked UP,
    then enforce the closed-loop shoulder/elbow settle barrier (<=4 deg / <=6 deg) before lowering the wrist.
  - Waypoint 3 (`s4_touchdown`): gently lower `wrist_flex` from +25 deg to REST (+74.0 deg).
  - Preemptible in <35 ms (single 30 Hz tick) by `estop` at any moment.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from rl_v2.harness.config import SIM_REST_GRIP_PCT, SIM_REST_Q_DEG

# Smooth cradle drop-off joint pose for SIM when releasing the 118 g paddle back onto the desk cradle
SIM_CRADLE_PLACE_Q_DEG: tuple[float, float, float, float, float] = (0.0, -34.0, 56.0, 48.0, -85.0)
# Calibrated level Ready pose from configs/cn2_paddle_default.json (SIM XML nominal: grasp_pitch=24.17 deg)
CALIBRATED_READY_Q_DEG: tuple[float, float, float, float, float] = (0.0, -64.47, 16.0, 72.63, -85.89)
# Gravity-sag-compensated SIM Ready ctrl target so 118 g paddle settles to <0.6 deg dead-level in MuJoCo HOLD
SIM_SAG_COMP_READY_Q_DEG: tuple[float, float, float, float, float] = (0.0, -65.43, 13.15, 70.83, -85.88)
# High-margin REAL default Ready pose: sl+ef=-30 deg, sum=+34 deg (centered for real 25-45 deg manual grasp),
# wrist_flex=+64 deg (21 deg margin below +85 deg soft stop!), wrist_roll=-78 deg (matches +9.45 deg physical offset).
REAL_HIGH_MARGIN_READY_Q_DEG: tuple[float, float, float, float, float] = (0.0, -68.0, 38.0, 64.0, -78.0)


@dataclass(frozen=True)
class RetractConfig:
    rest_q_deg: tuple[float, float, float, float, float] = SIM_REST_Q_DEG
    rest_grip_pct: float = SIM_REST_GRIP_PCT
    clearance_lift_deg: float = -35.0
    clearance_elbow_deg: float = 25.0
    tucked_wrist_flex_deg: float = 25.0
    folded_shoulder_lift_threshold_deg: float = -50.0
    max_step_deg_per_tick: float = 1.2  # 36 deg/s @ 30 Hz
    goal_tol_deg: float = 1.5
    near_rest_arm_tol_deg: float = 5.0
    shoulder_settle_tol_deg: float = 4.0
    shoulder_abort_tol_deg: float = 6.0
    elbow_settle_tol_deg: float = 6.0
    settle_max_ticks: int = 30
    release_open_grip_pct: float = 70.0
    release_hold_ticks: int = 10


def _prop_step(cur_6: np.ndarray, goal_6: np.ndarray, max_step: float) -> tuple[np.ndarray, float]:
    deltas = goal_6 - cur_6
    peak = float(np.max(np.abs(deltas)))
    if peak <= 1e-9:
        return cur_6.copy(), 0.0
    lim = max(1e-6, float(max_step))
    scale = min(1.0, lim / peak)
    return cur_6 + deltas * scale, min(peak, lim)


@dataclass
class RetractTickResult:
    q_target_deg: np.ndarray
    grip_target_pct: float
    done: bool = False
    reached_rest: bool = False
    aborted: bool = False
    release_sim_paddle_now: bool = False
    phase: str = ""
    progress: float = 0.0
    reason: str = ""


class System0RetractPlanner:
    """Stateful 30 Hz step-by-step System 0 Return-to-Rest controller."""

    def __init__(self, cfg: RetractConfig | None = None) -> None:
        self.cfg = cfg or RetractConfig()
        self.active: bool = False
        self._stages: list[tuple[str, np.ndarray, int, bool]] = []  # (phase, goal_6, hold_ticks, is_shoulder_barrier)
        self._stage_idx: int = 0
        self._q_cmd_6: np.ndarray = np.zeros(6, dtype=np.float64)
        self._hold_rem: int = 0
        self._settle_ticks: int = 0
        self._in_settle: bool = False
        self._max_step_seen: float = 0.0
        self._phases_executed: list[str] = []
        self._last_msg: str = ""

    def start(
        self,
        q_cur_deg: np.ndarray,
        grip_cur_pct: float,
        *,
        is_sim_holding_paddle: bool = False,
        open_gripper_first: bool = False,
        keep_gripper_closed: bool = False,
    ) -> dict[str, Any]:
        """Build the 3-waypoint anti-scrape trajectory from current measured joint state."""
        cfg = self.cfg
        rest_5 = np.asarray(cfg.rest_q_deg, dtype=np.float64)
        final_grip = float(grip_cur_pct) if keep_gripper_closed else float(cfg.rest_grip_pct)
        rest_6 = np.r_[rest_5, final_grip]
        cur_6 = np.r_[np.asarray(q_cur_deg, dtype=np.float64)[:5], float(grip_cur_pct)]
        self._q_cmd_6 = cur_6.copy()
        self._stages = []
        self._stage_idx = 0
        self._hold_rem = 0
        self._settle_ticks = 0
        self._in_settle = False
        self._max_step_seen = 0.0
        self._phases_executed = []

        tucked_wrist = min(float(rest_5[3]), float(cfg.tucked_wrist_flex_deg))
        away = float(np.max(np.abs(cur_6[:5] - rest_5))) > cfg.near_rest_arm_tol_deg
        is_forward = float(cur_6[1]) > cfg.folded_shoulder_lift_threshold_deg
        keep_open = False

        # Waypoint 0 (Optional): SIM holding paddle -> lower neatly to desk cradle & open jaws
        if is_sim_holding_paddle and (not keep_gripper_closed):
            cradle_5 = np.asarray(SIM_CRADLE_PLACE_Q_DEG, dtype=np.float64)
            self._stages.append(("s0_place_paddle", np.r_[cradle_5, float(cur_6[5])], 0, False))
            self._stages.append(
                ("s0_release_paddle", np.r_[cradle_5, float(cfg.release_open_grip_pct)], cfg.release_hold_ticks, False)
            )
            keep_open = True
            is_forward = True
            away = True
            pan_frozen = float(cradle_5[0])
        else:
            pan_frozen = float(cur_6[0])
            if (not keep_gripper_closed) and open_gripper_first and float(cur_6[5]) < float(cfg.release_open_grip_pct) - 5.0:
                self._stages.append(
                    ("s0_open_gripper", np.r_[cur_6[:5], float(cfg.release_open_grip_pct)], cfg.release_hold_ticks, False)
                )
                keep_open = True

        if away:
            lift_grip = float(grip_cur_pct) if keep_gripper_closed else (float(cfg.release_open_grip_pct) if keep_open else float(cfg.rest_grip_pct))
            if is_forward:
                wp1 = np.array(
                    [pan_frozen, cfg.clearance_lift_deg, cfg.clearance_elbow_deg, tucked_wrist, rest_5[4], lift_grip],
                    dtype=np.float64,
                )
            else:
                wp1 = np.array(
                    [
                        pan_frozen,
                        rest_5[1],
                        min(float(cur_6[2]), float(rest_5[2])),
                        min(float(cur_6[3]), tucked_wrist),
                        rest_5[4],
                        lift_grip,
                    ],
                    dtype=np.float64,
                )
            self._stages.append(("s1_lift", wp1, 0, False))

            if abs(pan_frozen - float(rest_5[0])) > cfg.goal_tol_deg:
                wp_pan = wp1.copy()
                wp_pan[0] = float(rest_5[0])
                self._stages.append(("s2_center_pan", wp_pan, 0, False))

            # Waypoint 2: hover over REST with wrist tucked UP (+25 deg) + closed-loop shoulder/elbow settle barrier
            wp2_hover = rest_6.copy()
            wp2_hover[3] = tucked_wrist
            self._stages.append(("s3_hover_rest", wp2_hover, 0, True))

        # Waypoint 3: soft vertical wrist touchdown to REST
        self._stages.append(("s4_touchdown", rest_6.copy(), 4, False))

        self.active = True
        self._last_msg = "正在执行防刮桌 3 航点平滑回 REST（可随时按紧急停止中止）..."
        return self.status_dict()

    def cancel(self, reason: str = "已中止回 REST 并原地定住") -> None:
        self.active = False
        self._stages = []
        self._last_msg = reason

    def step(self, q_meas_deg: np.ndarray, grip_meas_pct: float) -> RetractTickResult:
        if not self.active or self._stage_idx >= len(self._stages):
            self.active = False
            return RetractTickResult(
                q_target_deg=np.asarray(q_meas_deg, dtype=np.float64)[:5].copy(),
                grip_target_pct=float(grip_meas_pct),
                done=True,
                reached_rest=True,
                phase="done",
                progress=1.0,
                reason="retracted_to_rest",
            )

        cfg = self.cfg
        phase, goal_6, hold_ticks, is_shoulder_barrier = self._stages[self._stage_idx]
        if not self._phases_executed or self._phases_executed[-1] != phase:
            self._phases_executed.append(phase)

        n_stages = max(1, len(self._stages))
        prog = min(0.99, (self._stage_idx + 0.5) / n_stages)

        # 1. If waiting in closed-loop shoulder/elbow convergence barrier at s3_hover_rest
        if self._in_settle:
            self._settle_ticks += 1
            sh_ok = float(q_meas_deg[1]) <= float(cfg.rest_q_deg[1]) + cfg.shoulder_settle_tol_deg
            el_ok = abs(float(q_meas_deg[2]) - float(cfg.rest_q_deg[2])) <= cfg.elbow_settle_tol_deg
            if sh_ok and el_ok:
                self._in_settle = False
                self._stage_idx += 1
                self._last_msg = "肩肘已收敛到位，正在柔和下放腕部至 REST..."
            elif self._settle_ticks >= cfg.settle_max_ticks:
                self._in_settle = False
                if float(q_meas_deg[1]) > float(cfg.rest_q_deg[1]) + cfg.shoulder_abort_tol_deg:
                    # Physical shoulder lag too large -> abort safely to HOLD instead of scraping!
                    self.active = False
                    self._last_msg = "肩部物理滞后超限，已触发防刮桌保护并原地定住！"
                    return RetractTickResult(
                        q_target_deg=np.asarray(q_meas_deg, dtype=np.float64)[:5].copy(),
                        grip_target_pct=float(grip_meas_pct),
                        done=True,
                        reached_rest=False,
                        aborted=True,
                        phase=phase,
                        progress=prog,
                        reason="shoulder_lag_hold",
                    )
                self._stage_idx += 1
            return RetractTickResult(
                q_target_deg=goal_6[:5].copy(),
                grip_target_pct=float(goal_6[5]),
                done=False,
                phase=phase,
                progress=prog,
                reason="settling_shoulder",
            )

        # 2. If holding at a release/touchdown waypoint
        if self._hold_rem > 0:
            self._hold_rem -= 1
            release_now = phase == "s0_release_paddle" and self._hold_rem == max(0, hold_ticks - 2)
            if self._hold_rem == 0:
                if is_shoulder_barrier:
                    self._in_settle = True
                    self._settle_ticks = 0
                else:
                    self._stage_idx += 1
            done_all = self._stage_idx >= len(self._stages)
            if done_all:
                self.active = False
                self._last_msg = "已平滑安全回到 REST 位姿！"
            return RetractTickResult(
                q_target_deg=self._q_cmd_6[:5].copy(),
                grip_target_pct=float(self._q_cmd_6[5]),
                done=done_all,
                reached_rest=done_all,
                release_sim_paddle_now=release_now,
                phase=phase,
                progress=1.0 if done_all else prog,
                reason="retracted_to_rest" if done_all else phase,
            )

        # 3. Synchronized proportional step toward current waypoint
        nxt_6, step_mag = _prop_step(self._q_cmd_6, goal_6, cfg.max_step_deg_per_tick)
        self._max_step_seen = max(self._max_step_seen, step_mag)
        self._q_cmd_6 = nxt_6

        phase_labels = {
            "s0_place_paddle": "平滑放回球拍至桌面支架...",
            "s0_release_paddle": "张开夹爪平稳释放球拍...",
            "s0_open_gripper": "平稳张开夹爪...",
            "s1_lift": "航点 1/3：锁肩转上抬并上收手腕防刮桌...",
            "s2_center_pan": "航点 2/3：回中肩部旋转...",
            "s3_hover_rest": "航点 2/3：折叠至 REST 上方并检测肩肘收敛...",
            "s4_touchdown": "航点 3/3：柔和下放腕部至 REST 位姿...",
        }
        self._last_msg = phase_labels.get(phase, f"正在平滑回 REST ({phase})...")

        arrived = float(np.max(np.abs(self._q_cmd_6 - goal_6))) <= cfg.goal_tol_deg
        release_now = False
        if arrived:
            if hold_ticks > 0:
                self._hold_rem = hold_ticks
                release_now = phase == "s0_release_paddle"
            elif is_shoulder_barrier:
                self._in_settle = True
                self._settle_ticks = 0
            else:
                self._stage_idx += 1

        done_all = self._stage_idx >= len(self._stages)
        if done_all:
            self.active = False
            self._last_msg = "已平滑安全回到 REST 位姿！"

        return RetractTickResult(
            q_target_deg=self._q_cmd_6[:5].copy(),
            grip_target_pct=float(self._q_cmd_6[5]),
            done=done_all,
            reached_rest=done_all,
            release_sim_paddle_now=release_now,
            phase=phase,
            progress=1.0 if done_all else prog,
            reason="retracted_to_rest" if done_all else phase,
        )

    def status_dict(self) -> dict[str, Any]:
        n = max(1, len(self._stages))
        prog = 0.0 if not self.active else min(0.99, (self._stage_idx + 0.5) / n)
        phase = self._stages[self._stage_idx][0] if (self.active and self._stage_idx < len(self._stages)) else ""
        return {
            "active": self.active,
            "phase": phase,
            "progress": round(prog, 2),
            "msg": self._last_msg,
            "phases_executed": list(self._phases_executed),
            "max_step_deg": round(self._max_step_seen, 3),
        }


@dataclass(frozen=True)
class LiftToReadyConfig:
    ready_q_deg: tuple[float, float, float, float, float] = CALIBRATED_READY_Q_DEG
    clearance_lift_deg: float = -48.0
    clearance_elbow_deg: float = 30.0
    tucked_wrist_flex_deg: float = 35.0
    max_step_deg_per_tick: float = 0.8  # 24 deg/s @ 30 Hz (gentle anti-scrape lift)
    goal_tol_deg: float = 0.25  # Step smoothly within <= 0.25 deg before settling (zero final jump!)
    settle_tol_deg: float = 5.0
    lock_hold_ticks: int = 5
    settle_max_ticks: int = 25


@dataclass
class LiftTickResult:
    q_target_deg: np.ndarray
    grip_target_pct: float
    done: bool = False
    reached_ready: bool = False
    aborted: bool = False
    phase: str = ""
    progress: float = 0.0
    reason: str = ""


class System0LiftToReadyPlanner:
    """Inverse 4-stage anti-scrape Lock & Lift to Ready planner (30 Hz non-blocking, E-Stop preemptible).

    Stages:
      1. `l0_lock_hold`: Hold exact measured encoder angle for 5 ticks (0 deg jump after torque-on).
      2. `l1_tuck_and_lift`: Freeze shoulder_pan & gripper, tuck wrist_flex UP and lift shoulder/elbow clear of desk.
      3. `l2_move_ready`: Proportional synchronized interpolation (<= 24 deg/s) to calibrated `q_ready_v2`.
      4. `l3_settle`: Closed-loop convergence check (<= 5 deg) before entering RL Mode.
    """

    def __init__(self, cfg: LiftToReadyConfig | None = None) -> None:
        self.cfg = cfg or LiftToReadyConfig()
        self.active: bool = False
        self._stages: list[tuple[str, np.ndarray, int, bool]] = []
        self._stage_idx: int = 0
        self._q_cmd_6: np.ndarray = np.zeros(6, dtype=np.float64)
        self._hold_rem: int = 0
        self._settle_ticks: int = 0
        self._in_settle: bool = False
        self._max_step_seen: float = 0.0
        self._phases_executed: list[str] = []
        self._last_msg: str = ""

    def start(
        self,
        q_cur_deg: np.ndarray,
        grip_cur_pct: float,
        *,
        ready_q_deg: np.ndarray | tuple[float, ...] | None = None,
    ) -> dict[str, Any]:
        cfg = self.cfg
        target_5 = np.asarray(ready_q_deg if ready_q_deg is not None else cfg.ready_q_deg, dtype=np.float64)[:5]
        cur_5 = np.asarray(q_cur_deg, dtype=np.float64)[:5]
        grip_frozen = float(grip_cur_pct)
        cur_6 = np.r_[cur_5, grip_frozen]
        ready_6 = np.r_[target_5, grip_frozen]

        self._q_cmd_6 = cur_6.copy()
        self._stages = []
        self._stage_idx = 0
        self._hold_rem = 0
        self._settle_ticks = 0
        self._in_settle = False
        self._max_step_seen = 0.0
        self._phases_executed = []

        # Stage 0: Zero-jump hold at exact measured pose
        self._stages.append(("l0_lock_hold", cur_6.copy(), cfg.lock_hold_ticks, False))

        # Stage 1: Anti-scrape clearance tuck+lift if arm is folded low near desk or far from ready
        dist_to_ready = float(np.max(np.abs(cur_5 - target_5)))
        if dist_to_ready > 18.0:
            tuck_wrist = min(float(cur_5[3]), float(cfg.tucked_wrist_flex_deg))
            lift_sh = max(float(cur_5[1]), float(cfg.clearance_lift_deg)) if float(cur_5[1]) < -55.0 else float(cur_5[1])
            lift_el = min(float(cur_5[2]), float(cfg.clearance_elbow_deg)) if float(cur_5[2]) > 40.0 else float(cur_5[2])
            wp_lift = np.array(
                [float(cur_5[0]), lift_sh, lift_el, tuck_wrist, float(cur_5[4]), grip_frozen],
                dtype=np.float64,
            )
            if float(np.max(np.abs(wp_lift[:5] - cur_5))) > cfg.goal_tol_deg:
                self._stages.append(("l1_tuck_and_lift", wp_lift, 0, False))

        # Stage 2 + 3: Move smoothly to calibrated Ready pose & settle
        self._stages.append(("l2_move_ready", ready_6, 0, True))
        self.active = True
        self._last_msg = "已零跳变上电锁稳，正在防刮桌平滑抬升至 Ready 位姿..."
        return self.status_dict()

    def cancel(self, reason: str = "已中止抬升并原地定住") -> None:
        self.active = False
        self._stages = []
        self._last_msg = reason

    def step(self, q_meas_deg: np.ndarray, grip_meas_pct: float) -> LiftTickResult:
        if not self.active or self._stage_idx >= len(self._stages):
            self.active = False
            return LiftTickResult(
                q_target_deg=np.asarray(q_meas_deg, dtype=np.float64)[:5].copy(),
                grip_target_pct=float(grip_meas_pct),
                done=True,
                reached_ready=True,
                phase="done",
                progress=1.0,
                reason="reached_ready",
            )

        cfg = self.cfg
        phase, goal_6, hold_ticks, is_settle_barrier = self._stages[self._stage_idx]
        if not self._phases_executed or self._phases_executed[-1] != phase:
            self._phases_executed.append(phase)

        n_stages = max(1, len(self._stages))
        prog = min(0.99, (self._stage_idx + 0.5) / n_stages)

        if self._in_settle:
            self._settle_ticks += 1
            err = float(np.max(np.abs(np.asarray(q_meas_deg, dtype=np.float64)[:5] - goal_6[:5])))
            if err <= cfg.settle_tol_deg or self._settle_ticks >= cfg.settle_max_ticks:
                self._in_settle = False
                self._stage_idx += 1
                if self._stage_idx >= len(self._stages):
                    self.active = False
                    self._last_msg = "已平滑抬升并锁定至水平 Ready 位姿！"
                    return LiftTickResult(
                        q_target_deg=goal_6[:5].copy(),
                        grip_target_pct=float(goal_6[5]),
                        done=True,
                        reached_ready=True,
                        phase="done",
                        progress=1.0,
                        reason="reached_ready",
                    )
            return LiftTickResult(
                q_target_deg=goal_6[:5].copy(),
                grip_target_pct=float(goal_6[5]),
                done=False,
                phase="l3_settle",
                progress=0.95,
                reason="settling_ready",
            )

        if self._hold_rem > 0:
            self._hold_rem -= 1
            if self._hold_rem == 0:
                if is_settle_barrier:
                    self._in_settle = True
                    self._settle_ticks = 0
                else:
                    self._stage_idx += 1
            done_all = self._stage_idx >= len(self._stages)
            if done_all:
                self.active = False
                self._last_msg = "已平滑抬升并锁定至水平 Ready 位姿！"
            return LiftTickResult(
                q_target_deg=self._q_cmd_6[:5].copy(),
                grip_target_pct=float(self._q_cmd_6[5]),
                done=done_all,
                reached_ready=done_all,
                phase=phase,
                progress=1.0 if done_all else prog,
                reason="reached_ready" if done_all else phase,
            )

        nxt_6, step_mag = _prop_step(self._q_cmd_6, goal_6, cfg.max_step_deg_per_tick)
        self._max_step_seen = max(self._max_step_seen, step_mag)
        self._q_cmd_6 = nxt_6

        phase_labels = {
            "l0_lock_hold": "步骤 1/3：原地零跳变上电锁稳...",
            "l1_tuck_and_lift": "步骤 2/3：收腕上抬脱离桌面防刮擦...",
            "l2_move_ready": "步骤 3/3：平滑抬升至标准水平 Ready 位姿...",
        }
        self._last_msg = phase_labels.get(phase, f"正在抬升至 Ready ({phase})...")

        arrived = float(np.max(np.abs(self._q_cmd_6[:5] - goal_6[:5]))) <= cfg.goal_tol_deg
        if arrived:
            if hold_ticks > 0:
                self._hold_rem = hold_ticks
            elif is_settle_barrier:
                self._in_settle = True
                self._settle_ticks = 0
            else:
                self._stage_idx += 1

        done_all = self._stage_idx >= len(self._stages)
        if done_all:
            self.active = False
            self._last_msg = "已平滑抬升并锁定至水平 Ready 位姿！"

        return LiftTickResult(
            q_target_deg=self._q_cmd_6[:5].copy(),
            grip_target_pct=float(self._q_cmd_6[5]),
            done=done_all,
            reached_ready=done_all,
            phase=phase,
            progress=1.0 if done_all else prog,
            reason="reached_ready" if done_all else phase,
        )

    def status_dict(self) -> dict[str, Any]:
        n = max(1, len(self._stages))
        prog = 0.0 if not self.active else min(0.99, (self._stage_idx + 0.5) / n)
        phase = self._stages[self._stage_idx][0] if (self.active and self._stage_idx < len(self._stages)) else ""
        if self._in_settle:
            phase = "l3_settle"
            prog = 0.95
        return {
            "active": self.active,
            "phase": phase,
            "progress": round(prog, 2),
            "msg": self._last_msg,
            "phases_executed": list(self._phases_executed),
            "max_step_deg": round(self._max_step_seen, 3),
        }
