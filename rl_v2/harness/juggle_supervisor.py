"""Hierarchical 'Balance-First -> Tap/Juggle' coordinator for SO-101 5V single-wrist-camera juggling.

Core principle:
  1. Never try to juggle blindly from arbitrary initial ball states!
  2. First let the proven V3 Quiet-5V Balance controller (`obs_34`) center and damp the ball
     (`dist <= 16 mm`, `v_horiz <= 0.055 m/s` for `0.45 s`) -> collapsing 6-DoF uncertainty to a
     deterministic zero-velocity centered state (`LOCK_CENTER`).
  3. Hand off to the dedicated Juggle V1 controller (`obs_38`) which carries blind-flight memory
     (`last_seen_uv`, `last_seen_vuv`, `vis_flag`, `t_blind_norm`, `tap_phase_sin_cos`) so wrist-cam
     FOV exit above `h >= 3.5 cm` is handled smoothly by proprioception + phase timing.
  4. Support two selectable rhythms:
     - `steady_pop` (default, highest reliability): Balance -> Pop -> Blind Flight -> V3 Balance Catch & Re-Center -> Repeat.
     - `rhythm_juggle` (continuous tapping): Balance -> Continuous rhythmic taps; if any recaptured
       landing drifts `>= 36 mm` from center, instantly fall back to V3 Balance rescue (`RESCUE_BALANCE`)
       until re-centered, then resume tapping!
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable

import numpy as np

from rl_v2.env_cn2 import BLADE_RADIUS_M
from rl_v2.harness.config import HarnessConfig

JUGGLE_OBS_DIM = 38
JUGGLE_DUALCAM_OBS_DIM = 41
JUGGLE_ACT_HIST = 3
JUGGLE_ACTION_SCALE_RAD = 0.08  # Uncontested 5-joint vertical pop + 2D centering authority (Teacher->DAgger distilled!)


@dataclass
class JuggleStepAction:
    action_5: np.ndarray
    action_scale_rad: float
    phase: str  # "lock_center" | "juggle_tap" | "blind_flight" | "rescue_balance"
    tap_count: int
    last_est_apex_cm: float
    peak_est_apex_cm: float
    bal_action_5: np.ndarray | None = None


class BalanceFirstJuggleSupervisor:
    """Single-wrist-camera hierarchical coordinator bridging Balance V3 (34-D) and Juggle V1 (38-D)."""

    def __init__(
        self,
        cfg: HarnessConfig,
        balance_policy_fn: Callable[[np.ndarray], np.ndarray],
        juggle_policy_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        *,
        juggle_obs_dim: int = JUGGLE_OBS_DIM,
        juggle_reset_fn: Callable[[], None] | None = None,
    ) -> None:
        self.cfg = cfg
        self.balance_policy_fn = balance_policy_fn
        self.juggle_policy_fn = juggle_policy_fn
        self.juggle_obs_dim = int(juggle_obs_dim)
        self.juggle_reset_fn = juggle_reset_fn

        self.phase: str = "lock_center"
        self._lock_hold_s: float = 0.0
        self._last_seen_uv: np.ndarray = np.zeros(2, dtype=np.float64)
        self._last_seen_vuv: np.ndarray = np.zeros(2, dtype=np.float64)
        self._prev_top_uv: np.ndarray | None = None
        self._top_bridge_active: bool = False
        self._t_blind_s: float = 0.0
        self._blind_frames: int = 0
        self._vis_consec: int = 0
        self._steady_waiting_settle: bool = False
        self._tap_tick: int = 0
        self._in_flight: bool = False
        self._tap_count: int = 0
        self._last_est_apex_cm: float = 0.0
        self._peak_est_apex_cm: float = 0.0
        self._juggle_hist: np.ndarray = np.zeros((JUGGLE_ACT_HIST, 5), dtype=np.float64)

    def set_juggle_policy(
        self,
        juggle_policy_fn: Callable[[np.ndarray], np.ndarray] | None,
        *,
        obs_dim: int = JUGGLE_OBS_DIM,
        reset_fn: Callable[[], None] | None = None,
    ) -> None:
        self.juggle_policy_fn = juggle_policy_fn
        self.juggle_obs_dim = int(obs_dim)
        self.juggle_reset_fn = reset_fn
        self.reset()

    def _reset_juggle_hidden(self) -> None:
        if self.juggle_reset_fn is not None:
            try:
                self.juggle_reset_fn()
            except Exception:
                pass

    def reset(self) -> None:
        self.phase = "lock_center"
        self._lock_hold_s = 0.0
        self._last_seen_uv[:] = 0.0
        self._last_seen_vuv[:] = 0.0
        self._prev_top_uv = None
        self._top_bridge_active = False
        self._t_blind_s = 0.0
        self._blind_frames = 0
        self._vis_consec = 0
        self._steady_waiting_settle = False
        self._tap_tick = 0
        self._in_flight = False
        self._tap_count = 0
        self._last_est_apex_cm = 0.0
        self._peak_est_apex_cm = 0.0
        self._juggle_hist[:] = 0.0
        self._reset_juggle_hidden()

    def status_dict(self) -> dict[str, Any]:
        labels = {
            "lock_center": "先平衡定中",
            "juggle_tap": "起拍轻颠",
            "blind_flight": "盲飞接应",
            "rescue_balance": "偏心救球回中",
        }
        return {
            "phase": self.phase,
            "phase_zh": labels.get(self.phase, self.phase),
            "rhythm": self.cfg.juggle_rhythm,
            "lock_progress": round(
                min(1.0, self._lock_hold_s / max(0.05, float(self.cfg.juggle_lock_hold_s))),
                2,
            ),
            "tap_count": int(self._tap_count),
            "last_est_apex_cm": round(float(self._last_est_apex_cm), 1),
            "peak_est_apex_cm": round(float(self._peak_est_apex_cm), 1),
            "t_blind_ms": round(float(self._t_blind_s * 1000.0), 0),
            "sensor_mode": str(self.cfg.juggle_sensor_mode),
            "top_bridge_active": bool(self._top_bridge_active),
            "juggle_obs_dim": int(self.juggle_obs_dim),
        }

    def build_juggle_obs_38(
        self,
        *,
        q_meas_deg: np.ndarray,
        qd_meas_deg_s: np.ndarray,
        q_home_deg: np.ndarray,
        q_target_deg: np.ndarray,
        visible: bool,
    ) -> np.ndarray:
        """Exact 38-D observation matching `rl_v2/env_cn2_juggle.py`."""
        q_off_rad = np.deg2rad(q_meas_deg - q_home_deg) / 0.25
        qd_rad = np.deg2rad(qd_meas_deg_s) * 0.10
        q_err_rad = np.deg2rad(q_target_deg - q_home_deg) / 0.25
        # 3.3 Hz nominal rhythm phase clock (period ~0.30 s matching ~8-11 cm bounce)
        ang = 2.0 * math.pi * (self._tap_tick / 9.0)
        vis_f = 1.0 if visible else 0.0
        t_blind_norm = min(1.5, self._t_blind_s / 0.50)
        obs = np.concatenate(
            [
                self._last_seen_uv,  # 2
                self._last_seen_vuv,  # 2
                np.array([vis_f, t_blind_norm, math.sin(ang), math.cos(ang)], dtype=np.float64),  # 4
                q_off_rad,  # 5
                qd_rad,  # 5
                q_err_rad,  # 5
                self._juggle_hist.ravel(),  # 15
            ]
        ).astype(np.float32)
        return obs

    def build_juggle_obs_41(
        self,
        *,
        q_meas_deg: np.ndarray,
        qd_meas_deg_s: np.ndarray,
        q_home_deg: np.ndarray,
        q_target_deg: np.ndarray,
        visible: bool,
        top_uv_norm: np.ndarray | None,
        top_h_cm: float,
        top_visible: bool,
    ) -> np.ndarray:
        """Exact 41-D Dual-Cam observation matching `CN2JuggleEnv.controller_obs_41()`."""
        obs38 = self.build_juggle_obs_38(
            q_meas_deg=q_meas_deg,
            qd_meas_deg_s=qd_meas_deg_s,
            q_home_deg=q_home_deg,
            q_target_deg=q_target_deg,
            visible=visible,
        )
        if top_visible and top_uv_norm is not None:
            t_uv = np.clip(np.asarray(top_uv_norm, dtype=np.float32)[:2], -1.35, 1.35)
            t_h = float(np.clip(float(top_h_cm) / 15.0, 0.0, 1.8))
            top_vec = np.array([t_uv[0], t_uv[1], t_h], dtype=np.float32)
        else:
            top_vec = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        return np.concatenate([obs38, top_vec]).astype(np.float32)

    def compute_action(
        self,
        *,
        obs_34: np.ndarray,
        b_obs_4d: np.ndarray,
        ball_visible: bool,
        dist_mm: float,
        dt_s: float,
        q_meas_deg: np.ndarray,
        qd_meas_deg_s: np.ndarray,
        q_home_deg: np.ndarray,
        q_target_deg: np.ndarray,
        top_uv_norm: np.ndarray | None = None,
        top_h_cm: float = 0.0,
        top_visible: bool = False,
    ) -> JuggleStepAction:
        # Update blind-flight memory
        v_horiz_mps = float(math.hypot(float(b_obs_4d[2]), float(b_obs_4d[3])) * 0.5)  # FdVelV2 vel scaled by /0.5
        if ball_visible:
            self._vis_consec += 1
            # Recapture check after blind flight (>= 2 frames ~ 67 ms out of wrist FOV)
            if self._in_flight and self._blind_frames >= 2:
                self._tap_count += 1
                # Ballistic estimate: h_above_fov = 0.5 * g * (t_blind / 2)^2, plus ~3.5 cm wrist FOV cutoff
                t_air = max(0.06, self._t_blind_s)
                est_cm = min(22.0, 3.5 + 0.5 * 9.81 * ((0.5 * t_air) ** 2) * 100.0)
                self._last_est_apex_cm = est_cm
                self._peak_est_apex_cm = max(self._peak_est_apex_cm, est_cm)
                self._in_flight = False
                rhythm = str(self.cfg.juggle_rhythm).lower()
                if rhythm == "steady_pop":
                    # Never hand an actively bouncing ball (2.05*h vertical parallax) straight to V3 Balance!
                    # Let Juggle V1 cushion the landing until settled on the rubber, then return to lock_center.
                    self._steady_waiting_settle = True
                    self.phase = "juggle_tap"
                else:
                    # Continuous rhythm_juggle: stay in juggle_tap through bounce cycles; only trigger
                    # rescue_balance if lateral |u| (zero vertical parallax) is near the hard edge (>= 52 mm)
                    # or after continuous on-rubber visibility confirms sustained drift.
                    u_abs_mm = abs(float(b_obs_4d[0])) * BLADE_RADIUS_M * 1000.0
                    if u_abs_mm >= 52.0:
                        self.phase = "rescue_balance"
                        self._lock_hold_s = 0.0
                        self._juggle_hist[:] = 0.0
                    else:
                        self.phase = "juggle_tap"
            elif self._steady_waiting_settle:
                # Ball has stayed inside wrist FOV continuously (settled out of high-parallax bounce) -> re-lock!
                if (self._vis_consec >= 10 and v_horiz_mps <= 0.35) or self._vis_consec >= 16:
                    self._steady_waiting_settle = False
                    self.phase = "lock_center"
                    self._lock_hold_s = 0.0
                    self._juggle_hist[:] = 0.0
            elif (
                self.phase == "juggle_tap"
                and str(self.cfg.juggle_rhythm).lower() == "rhythm_juggle"
                and self._vis_consec >= 12
                and dist_mm >= float(self.cfg.juggle_rescue_dist_mm)
            ):
                # Ball has been continuously on the rubber (>= 0.40 s, zero bounce parallax) and drifted to edge -> rescue!
                self.phase = "rescue_balance"
                self._lock_hold_s = 0.0
                self._juggle_hist[:] = 0.0
            self._last_seen_uv = np.asarray(b_obs_4d[:2], dtype=np.float64).copy()
            self._last_seen_vuv = np.asarray(b_obs_4d[2:4], dtype=np.float64).copy()
            self._prev_top_uv = (
                np.asarray(top_uv_norm, dtype=np.float64)[:2].copy()
                if (top_visible and top_uv_norm is not None)
                else None
            )
            self._top_bridge_active = False
            self._t_blind_s = 0.0
            self._blind_frames = 0
        else:
            self._vis_consec = 0
            self._steady_waiting_settle = False
            self._t_blind_s += max(1e-3, float(dt_s))
            self._blind_frames += 1
            # Optional overhead Top-camera blind-flight bridge: when wrist cam goes blind above ~3.5 cm,
            # feed calibrated Top-cam (u, w) + finite-diff velocity so airborne drift never goes stale!
            use_top = (
                str(self.cfg.juggle_sensor_mode).lower() == "wrist_top_fusion"
                and bool(top_visible)
                and top_uv_norm is not None
            )
            if use_top:
                t_uv = np.clip(np.asarray(top_uv_norm, dtype=np.float64)[:2], -1.35, 1.35)
                if self._prev_top_uv is not None:
                    v_mps = ((t_uv - self._prev_top_uv) * BLADE_RADIUS_M) / max(1e-3, float(dt_s))
                    self._last_seen_vuv = np.clip(v_mps / 0.5, -2.5, 2.5)
                self._last_seen_uv = t_uv
                self._prev_top_uv = t_uv.copy()
                self._top_bridge_active = True
            else:
                self._prev_top_uv = None
                self._top_bridge_active = False
            if self.phase == "juggle_tap" and self._blind_frames >= 2:
                self._in_flight = True
                self.phase = "blind_flight"

        # If juggle policy is missing, fall back safely to pure V3 Balance
        if self.juggle_policy_fn is None:
            a_bal = np.clip(np.asarray(self.balance_policy_fn(obs_34), dtype=np.float64), -1.0, 1.0)
            return JuggleStepAction(
                action_5=a_bal,
                action_scale_rad=float(self.cfg.action_scale_rad),
                phase="lock_center",
                tap_count=self._tap_count,
                last_est_apex_cm=self._last_est_apex_cm,
                peak_est_apex_cm=self._peak_est_apex_cm,
                bal_action_5=a_bal,
            )

        # Phase 1: LOCK_CENTER / RESCUE_BALANCE -> run proven V3 Quiet-5V Balance until ball is dead-calm at center!
        if self.phase in ("lock_center", "rescue_balance"):
            centered = (
                ball_visible
                and dist_mm <= float(self.cfg.juggle_lock_dist_mm)
                and v_horiz_mps <= float(self.cfg.juggle_lock_vel_mps)
            )
            if centered:
                self._lock_hold_s += max(1e-3, float(dt_s))
            else:
                self._lock_hold_s = max(0.0, self._lock_hold_s - 2.0 * max(1e-3, float(dt_s)))

            if self._lock_hold_s >= float(self.cfg.juggle_lock_hold_s):
                self.phase = "juggle_tap"
                self._tap_tick = 0
                self._in_flight = False
                self._steady_waiting_settle = False
                self._juggle_hist[:] = 0.0
                self._reset_juggle_hidden()
            else:
                a_bal = np.clip(np.asarray(self.balance_policy_fn(obs_34), dtype=np.float64), -1.0, 1.0)
                return JuggleStepAction(
                    action_5=a_bal,
                    action_scale_rad=float(self.cfg.action_scale_rad),
                    phase=self.phase,
                    tap_count=self._tap_count,
                    last_est_apex_cm=self._last_est_apex_cm,
                    peak_est_apex_cm=self._peak_est_apex_cm,
                    bal_action_5=a_bal,
                )

        # Phase 2: JUGGLE_TAP / BLIND_FLIGHT -> Dedicated Juggle controller (38-D single-cam or 41-D dual-cam)!
        if self.juggle_obs_dim == JUGGLE_DUALCAM_OBS_DIM:
            obs_j = self.build_juggle_obs_41(
                q_meas_deg=q_meas_deg,
                qd_meas_deg_s=qd_meas_deg_s,
                q_home_deg=q_home_deg,
                q_target_deg=q_target_deg,
                visible=ball_visible,
                top_uv_norm=top_uv_norm,
                top_h_cm=top_h_cm,
                top_visible=top_visible,
            )
        else:
            obs_j = self.build_juggle_obs_38(
                q_meas_deg=q_meas_deg,
                qd_meas_deg_s=qd_meas_deg_s,
                q_home_deg=q_home_deg,
                q_target_deg=q_target_deg,
                visible=ball_visible,
            )
        a_jug = np.clip(np.asarray(self.juggle_policy_fn(obs_j), dtype=np.float64), -1.0, 1.0)
        self._juggle_hist = np.roll(self._juggle_hist, 1, axis=0)
        self._juggle_hist[0] = a_jug
        self._tap_tick += 1

        # Safety guard: if ball stayed continuously on the rubber without lifting and drifted near edge, rescue!
        if (
            self.phase == "juggle_tap"
            and ball_visible
            and self._vis_consec >= 12
            and self._tap_tick > 54
            and dist_mm >= float(self.cfg.juggle_rescue_dist_mm)
        ):
            self.phase = "rescue_balance"
            self._lock_hold_s = 0.0

        return JuggleStepAction(
            action_5=a_jug,
            action_scale_rad=JUGGLE_ACTION_SCALE_RAD,
            phase=self.phase,
            tap_count=self._tap_count,
            last_est_apex_cm=self._last_est_apex_cm,
            peak_est_apex_cm=self._peak_est_apex_cm,
            bal_action_5=np.zeros(5, dtype=np.float64),
        )
